"""Low-latency policy inference for one observation at a time.

The game waits for every decision, so inference latency directly limits training speed.
On CUDA, a single forward pass is replayed as a CUDA graph on its own stream: about 3x
faster than eager PyTorch (~0.9 ms vs ~2.8 ms on an RTX 3080 Ti), and the game keeps
running while the learner trains on another stream.
"""

from __future__ import annotations

import numpy as np
import torch

from . import protocol as P
from .model import GDPolicy, build_model


class Actor:
    def __init__(self, config: dict, device: torch.device, seed: int | None = None, trace: bool = False):
        """trace: on the CPU, run a frozen TorchScript trace (~1.5x faster for the transformer at
        batch 1, identical outputs) re-made at every load_from (~0.2 s): for rarely reloaded
        networks such as the sight-reader explorer, not for a policy reloaded every update."""
        self.device = device
        self.trace = trace and device.type == "cpu"
        self.traced = None
        self.pd = int(config.get("player_dim", P.PLAYER_FEATURES))
        self.obs = self.pd + P.MAX_OBJECTS * P.OBJ_FEATURES
        self.model = build_model(config).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.rng = np.random.default_rng(seed)
        # Set-based models give the same output on just the filled object rows (checked to 1e-7):
        # on the CPU that is ~1.4x faster at the typical 36 objects. Not the MLP (fixed slots).
        self.trim = config.get("arch", "transformer") == "transformer"
        self.graph = None
        if device.type == "cuda":
            self._build_graph()

    # ---- weights --------------------------------------------------------------------
    def load_from(self, learner: GDPolicy) -> None:
        """Copies the learner's weights in place (the captured graph stays valid)."""
        if self.graph is not None:
            with torch.cuda.stream(self.stream), torch.no_grad():
                for dst, src in zip(self.model.parameters(), learner.parameters()):
                    dst.copy_(src, non_blocking=True)
                for dst, src in zip(self.model.buffers(), learner.buffers()):
                    dst.copy_(src, non_blocking=True)
            self.stream.synchronize()
        else:
            self.model.load_state_dict(learner.state_dict())
            if self.trace:
                self._make_trace()

    def _make_trace(self) -> None:
        import warnings
        try:
            with warnings.catch_warnings(), torch.inference_mode():
                warnings.simplefilter("ignore")
                n = 40 if self.trim else P.MAX_OBJECTS
                args = (torch.zeros(1, self.pd), torch.zeros(1, n, P.OBJ_FEATURES), torch.tensor([n]))
                tr = torch.jit.trace(self.model, args, check_trace=False)
                tr = torch.jit.optimize_for_inference(torch.jit.freeze(tr))
                for _ in range(3):  # TorchScript's profiling runs: keep them off the acting loop
                    tr(*args)
            self.traced = tr
        except Exception as e:  # eager still works
            print(f"[actor] trace failed, staying eager: {e}", flush=True)
            self.traced = None

    # ---- inference ------------------------------------------------------------------
    def _build_graph(self) -> None:
        dev = self.device
        self.stream = torch.cuda.Stream(dev)
        pd, obs = self.pd, self.obs
        self.pin_in = torch.zeros(obs + 1, pin_memory=True)
        self.pin_out = torch.zeros(3, pin_memory=True)
        self.dev_in = torch.zeros(obs + 1, device=dev)

        def forward():
            flat = self.dev_in
            player = flat[:pd].view(1, -1)
            objects = flat[pd:obs].view(1, P.MAX_OBJECTS, P.OBJ_FEATURES)
            n = flat[obs:].long()
            logits, value = self.model(player, objects, n)
            return torch.cat([torch.softmax(logits, -1)[0], value])

        with torch.cuda.stream(self.stream), torch.inference_mode():
            for _ in range(3):  # warm up kernels/allocator before capture
                forward()
        self.stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.stream), torch.inference_mode():
            self.dev_out = forward()

    @torch.inference_mode()
    def probs_value(self, player: np.ndarray, objects: np.ndarray, num_objects: int) -> tuple[float, float]:
        if self.graph is None:
            if self.trim:
                objects = objects[:max(1, int(num_objects))]
            net = self.traced if self.traced is not None else self.model
            logits, value = net(torch.from_numpy(player)[None].to(self.device),
                                       torch.from_numpy(objects)[None].to(self.device),
                                       torch.tensor([num_objects], device=self.device))
            p_hold = float(torch.softmax(logits, -1)[0, 1])
            return p_hold, float(value[0])
        buf = self.pin_in.numpy()
        buf[:self.pd] = player
        buf[self.pd:self.obs] = objects.reshape(-1)
        buf[self.obs] = num_objects
        with torch.cuda.stream(self.stream):
            self.dev_in.copy_(self.pin_in, non_blocking=True)
            self.graph.replay()
            self.pin_out.copy_(self.dev_out, non_blocking=True)
        self.stream.synchronize()
        out = self.pin_out.numpy()
        return float(out[1]), float(out[2])

    def act(self, player: np.ndarray, objects: np.ndarray, num_objects: int,
            greedy: bool = False) -> tuple[int, float, float]:
        """Returns (action, log-probability of that action, value estimate)."""
        p_hold, value = self.probs_value(player, objects, num_objects)
        p_hold = min(max(p_hold, 1e-6), 1 - 1e-6)
        action = int(p_hold > 0.5) if greedy else int(self.rng.random() < p_hold)
        logp = float(np.log(p_hold if action else 1.0 - p_hold))
        return action, logp, value
