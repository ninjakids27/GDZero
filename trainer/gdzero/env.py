"""TCP server that the Geode mod (or the fake game) connects to.

The game drives the loop: it sends an observation, then blocks until we reply with an
action. Call `recv()` to get the next observation and `send()` to answer it.
"""

from __future__ import annotations

import socket
import struct
from dataclasses import dataclass

import numpy as np

from . import protocol as P


@dataclass
class LevelInfo:
    level_id: int
    name: str
    frame_skip: int
    practice: bool
    platformer: bool

    @property
    def key(self) -> str:
        return f"{self.name or 'unnamed'} ({self.level_id})"


@dataclass
class Step:
    episode: int
    tick: int
    percent: float
    x: float
    dead: bool
    won: bool
    practice: bool
    checkpoints: int     # practice checkpoints currently placed in the game
    player: np.ndarray   # [PLAYER_FEATURES] float32
    objects: np.ndarray  # [MAX_OBJECTS, OBJ_FEATURES] float32
    num_objects: int
    level: LevelInfo | None
    new_level: bool      # a HELLO arrived since the previous step (level entered / reconnected)
    # Terminal steps of attempts with clones: (x, percent, won, inputs since the branch point)
    clones: list[tuple[float, float, bool, np.ndarray]] | None = None

    @property
    def terminal(self) -> bool:
        return self.dead or self.won


class Disconnected(Exception):
    pass


class ShutdownRequested(Exception):
    """The game asked the trainer to stop (the in-game Stop button)."""


class GameServer:
    def __init__(self, host: str = "127.0.0.1", port: int = 27940):
        self.host, self.port = host, port
        self._listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._listener.bind((host, port))
        self._listener.listen(1)
        self._conn: socket.socket | None = None
        self.level: LevelInfo | None = None
        self._new_level = False
        self._clones: list | None = None

    # ---- connection -----------------------------------------------------------------
    def wait_for_game(self) -> None:
        print(f"[gdzero] waiting for Geometry Dash on {self.host}:{self.port} "
              "(open a level with the mod enabled)...", flush=True)
        conn, addr = self._listener.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._conn = conn
        self.level = None
        print(f"[gdzero] game connected from {addr[0]}:{addr[1]}", flush=True)

    def close(self) -> None:
        if self._conn:
            self._conn.close()
            self._conn = None
        self._listener.close()

    def _recv_exact(self, n: int) -> bytes:
        buf = bytearray(n)
        view = memoryview(buf)
        got = 0
        while got < n:
            try:
                k = self._conn.recv_into(view[got:], n - got)
            except (ConnectionError, OSError) as e:
                raise Disconnected(str(e)) from e
            if k == 0:
                raise Disconnected("game closed the connection")
            got += k
        return bytes(buf)

    # ---- messages -------------------------------------------------------------------
    def recv(self) -> Step:
        """Blocks until the next observation. HELLO messages are absorbed."""
        if self._conn is None:
            raise Disconnected("not connected")
        while True:
            msg_type, length = P.HEADER.unpack(self._recv_exact(P.HEADER.size))
            payload = self._recv_exact(length)
            if msg_type == P.MSG_HELLO:
                self._handle_hello(payload)
            elif msg_type == P.MSG_CLONE_RESULTS:
                self._clones = self._parse_clones(payload)
            elif msg_type == P.MSG_STEP:
                step = self._parse_step(payload)
                step.clones, self._clones = self._clones, None
                return step
            elif msg_type == P.MSG_SHUTDOWN:
                raise ShutdownRequested()
            else:
                raise Disconnected(f"unknown message type {msg_type}")

    def send(self, hold: bool, command: int = P.CMD_NONE, arg: int = 0, status: bytes | None = None,
             replay: bytes | None = None, branch: bytes | None = None) -> None:
        """Replies to the last observation; `status` (from `status()`) is sent just before it.
        `replay`: inputs (one byte each) for the decisions after this one; the game plays them
        itself and sends the next observation only when they run out (or the attempt ends)."""
        msg = P.HEADER.pack(P.MSG_ACTION, P.ACTION.size) + P.ACTION.pack(int(hold), command, arg)
        if replay:
            msg = P.HEADER.pack(P.MSG_REPLAY, len(replay)) + replay + msg
        if branch:
            msg = P.HEADER.pack(P.MSG_BRANCH, len(branch)) + branch + msg
        if status is not None:
            msg = P.HEADER.pack(P.MSG_STATUS, P.STATUS.size) + status + msg
        try:
            self._conn.sendall(msg)
        except (ConnectionError, OSError) as e:
            raise Disconnected(str(e)) from e

    @staticmethod
    def status(phase: int, level_best: float, frontier: float, takeover: float, model_best: float,
               attempts: int, levels_beaten: int, levels_total: int, line: str) -> bytes:
        return P.STATUS.pack(phase, level_best, frontier, takeover, model_best, attempts,
                             levels_beaten, levels_total, line.encode("utf-8")[:95])

    @staticmethod
    def _parse_clones(payload: bytes) -> list:
        (n,) = struct.unpack_from("<I", payload)
        off, out = 4, []
        for _ in range(min(n, P.MAX_CLONES)):
            x, pct, won, k = P.CLONE_RESULT.unpack_from(payload, off)
            off += P.CLONE_RESULT.size
            out.append((x, pct, bool(won), np.frombuffer(payload, np.uint8, k, off).copy()))
            off += k
        return out

    @staticmethod
    def branch(clones: int, seed: int, hold_mean: list[float], wait_mean: list[float], seconds: float) -> bytes:
        return P.BRANCH.pack(clones, 0, seed & 0xFFFFFFFF, *hold_mean, *wait_mean, seconds)

    def _handle_hello(self, payload: bytes) -> None:
        (version, level_id, frame_skip, max_objs, obj_feats, player_feats,
         practice, platformer, name) = P.HELLO.unpack(payload)
        if version != P.VERSION:
            raise RuntimeError(f"mod protocol v{version}, trainer expects v{P.VERSION}: rebuild one of them")
        if (max_objs, obj_feats, player_feats) != (P.MAX_OBJECTS, P.OBJ_FEATURES, P.PLAYER_FEATURES):
            raise RuntimeError("observation sizes differ between mod and trainer: rebuild one of them")
        self.level = LevelInfo(level_id, name.split(b"\0", 1)[0].decode("utf-8", "replace"),
                               frame_skip, bool(practice), bool(platformer))
        self._new_level = True
        print(f"[gdzero] level: {self.level.key}, {frame_skip} ticks/decision"
              + (" [PLATFORMER: not supported, jump-only control]" if platformer else ""), flush=True)

    def _parse_step(self, payload: bytes) -> Step:
        if len(payload) != P.STEP_PAYLOAD_SIZE:
            raise Disconnected(f"bad step size {len(payload)}")
        episode, tick, percent, x, dead, won, practice, checkpoints, n = P.STEP_HEADER.unpack_from(payload)
        floats = np.frombuffer(payload, dtype="<f4", offset=P.STEP_HEADER.size)
        player = floats[:P.PLAYER_FEATURES].copy()
        objects = floats[P.PLAYER_FEATURES:].reshape(P.MAX_OBJECTS, P.OBJ_FEATURES).copy()
        new_level, self._new_level = self._new_level, False
        return Step(episode, tick, percent, x, bool(dead), bool(won), bool(practice), checkpoints,
                    player, objects, n, self.level, new_level)
