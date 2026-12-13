"""A tiny stand-in for Geometry Dash that speaks the mod's protocol.

It's a cube-only runner with spikes and blocks, used to check that the trainer works
end-to-end (connection, rewards, practice checkpoints, learning) without GD running.
It is NOT a GD simulator; don't expect a model trained here to play the real game.
"""

from __future__ import annotations

import argparse
import random
import socket
import time
from dataclasses import dataclass, field

import numpy as np

from . import protocol as P

TPS = 240
SPEED = 311.58          # units / second (GD normal speed)
GRAVITY = -2900.0       # units / second^2
JUMP_VEL = 620.0        # units / second
GROUND = 105.0          # player center y when standing on the floor
HALF = 15.0             # player half-size


@dataclass
class Obj:
    x: float
    y: float
    w: float
    h: float
    cat: int


@dataclass
class State:
    x: float = 0.0
    y: float = GROUND
    vy: float = 0.0
    on_ground: bool = True


@dataclass
class Level:
    seed: int
    length: float
    objects: list[Obj] = field(default_factory=list)


def make_level(seed: int, length: float = 6000.0) -> Level:
    rng = random.Random(seed)
    lvl = Level(seed, length)
    x = 500.0
    while x < length - 300:
        kind = rng.choice(["spike", "spike2", "spike3", "block", "block_spike", "stairs"])
        if kind.startswith("spike"):
            count = {"spike": 1, "spike2": 2, "spike3": 3}[kind]
            for i in range(count):
                lvl.objects.append(Obj(x + 30 * i, GROUND - 6, 9, 16, P.CAT["hazard"]))
            x += 30 * count
        elif kind == "block":
            lvl.objects.append(Obj(x, GROUND, 30, 30, P.CAT["solid"]))
            x += 30
        elif kind == "block_spike":
            lvl.objects.append(Obj(x, GROUND, 30, 30, P.CAT["solid"]))
            lvl.objects.append(Obj(x + 30, GROUND - 6, 9, 16, P.CAT["hazard"]))
            x += 60
        else:  # stairs: two blocks, the second one higher
            lvl.objects.append(Obj(x, GROUND, 30, 30, P.CAT["solid"]))
            lvl.objects.append(Obj(x + 90, GROUND, 30, 30, P.CAT["solid"]))
            lvl.objects.append(Obj(x + 90, GROUND + 30, 30, 30, P.CAT["solid"]))
            x += 120
        x += rng.uniform(160, 420)
    lvl.objects.sort(key=lambda o: o.x)
    return lvl


def overlaps(ax, ay, aw, ah, bx, by, bw, bh) -> bool:
    return abs(ax - bx) * 2 < aw + bw and abs(ay - by) * 2 < ah + bh


def physics_tick(s: State, hold: bool, lvl: Level) -> bool:
    """Advances one tick. Returns True if the player died."""
    dt = 1.0 / TPS
    if hold and s.on_ground:
        s.vy = JUMP_VEL
        s.on_ground = False
    s.vy += GRAVITY * dt
    prev_bottom = s.y - HALF
    s.x += SPEED * dt
    s.y += s.vy * dt

    support = GROUND
    for o in lvl.objects:
        if o.x - o.w / 2 > s.x + 40:
            break
        if not overlaps(s.x, s.y, 30, 30, o.x, o.y, o.w, o.h):
            continue
        if o.cat == P.CAT["hazard"]:
            return True
        top = o.y + o.h / 2
        if s.vy <= 0 and prev_bottom >= top - 6:  # landed on top
            support = max(support, top + HALF)
        else:
            return True                           # hit the side

    if s.y <= support:
        s.y, s.vy, s.on_ground = support, 0.0, True
    else:
        # walked off a block?
        s.on_ground = False
    return False


def observe(s: State, lvl: Level, hold: bool) -> tuple[np.ndarray, np.ndarray, int]:
    player = np.zeros(P.PLAYER_FEATURES, np.float32)
    player[0] = s.y / 600
    player[1] = s.vy / 600
    player[2] = 1.0              # cube
    player[12] = 0.9
    player[13] = SPEED / 600
    player[14] = s.on_ground
    player[15] = hold

    rows = []
    for o in lvl.objects:
        dx, dy = o.x - s.x, o.y - s.y
        if dx < -P.WINDOW_BEHIND:
            continue
        if dx > P.WINDOW_AHEAD:
            break
        key = (-dx * 2 if dx < 0 else dx) + abs(dy) * 0.5
        rows.append((key, dx, dy, o))
    rows.sort(key=lambda r: r[0])
    rows = rows[:P.MAX_OBJECTS]

    objects = np.zeros((P.MAX_OBJECTS, P.OBJ_FEATURES), np.float32)
    for i, (_, dx, dy, o) in enumerate(rows):
        objects[i, :8] = [dx / P.WINDOW_AHEAD, dy / P.WINDOW_VERT, o.w / 120, o.h / 120,
                          0.0, 1.0, np.clip(dx / SPEED, -1, 3), 0.0]
        objects[i, P.OBJ_BASE_FEATURES + o.cat] = 1.0
    return player, objects, len(rows)


class FakeGame:
    def __init__(self, port: int, frame_skip: int, levels: int, attempts_per_level: int,
                 first_seed: int = 1, length: float = 6000.0):
        for attempt in range(60):  # the trainer may still be starting up
            try:
                self.sock = socket.create_connection(("127.0.0.1", port))
                break
            except ConnectionRefusedError:
                if attempt == 59:
                    raise
                time.sleep(1.0)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.frame_skip = frame_skip
        self.length = length  # level length in units (6000 = ~19 s; 1500 for quick smoke tests)
        self.level_seeds = list(range(first_seed, first_seed + levels))
        self.attempts_per_level = attempts_per_level
        self.level_index = 0
        self.episode = 0
        self.practice = False
        self.checkpoints: list[State] = []
        self.checkpoint_requested = False
        self.load_request: int | None = None  # CMD_LOAD_LEVEL: switch to the level with this seed
        self.last_status = None
        self.replay: list[int] = []
        # v8 search snapshot slots, like the mod: (state, tick) taken while a replay plays
        self.snaps: list[tuple[State, int]] = []
        self.snap_targets: list[int] = []
        self.snap_next = 0
        self.restore_slot: int | None = None
        self.replay_pos = 0
        self.last_arg = 0

    def _recv_exact(self, n: int) -> bytes:
        buf = b""
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("trainer closed the connection")
            buf += chunk
        return buf

    def hello(self, lvl: Level) -> None:
        payload = P.HELLO.pack(P.VERSION, lvl.seed, self.frame_skip, P.MAX_OBJECTS, P.OBJ_FEATURES,
                               P.PLAYER_FEATURES, int(self.practice), 0,
                               f"Fake Level {lvl.seed}".encode())
        self.sock.sendall(P.HEADER.pack(P.MSG_HELLO, len(payload)) + payload)

    def exchange(self, tick: int, s: State, lvl: Level, hold: bool, dead: bool, won: bool) -> tuple[bool, int]:
        player, objects, n = observe(s, lvl, hold)
        percent = min(100.0, 100.0 * s.x / lvl.length)
        header = P.STEP_HEADER.pack(self.episode, tick, percent, s.x, int(dead), int(won),
                                    int(self.practice), min(255, len(self.checkpoints)), n)
        payload = header + player.astype("<f4").tobytes() + objects.astype("<f4").tobytes()
        self.sock.sendall(P.HEADER.pack(P.MSG_STEP, len(payload)) + payload)
        while True:
            msg_type, length = P.HEADER.unpack(self._recv_exact(P.HEADER.size))
            payload = self._recv_exact(length)
            if msg_type == P.MSG_STATUS:
                self.last_status = P.STATUS.unpack(payload)
                continue
            if msg_type == P.MSG_BRANCH:  # clones: not simulated by the fake game
                continue
            if msg_type == P.MSG_REPLAY:  # like the mod: play these inputs without asking
                self.replay = list(payload)
                self.replay_pos = 0
                continue
            hold_flag, command, arg = P.ACTION.unpack(payload)
            self.last_arg = arg
            if command == P.CMD_LOAD_LEVEL:
                self.load_request = arg
            return bool(hold_flag), command

    def run(self) -> None:
        attempts = 0
        lvl = make_level(self.level_seeds[0], self.length)
        self.hello(lvl)
        while True:
            start = self.checkpoints[-1] if (self.practice and self.checkpoints) else State()
            tick0 = 0
            if self.restore_slot is not None and self.snaps:
                start, tick0 = self.snaps[self.restore_slot % len(self.snaps)]
            self.restore_slot = None
            self.snap_targets = []  # a request is for the attempt it came with
            s = State(start.x, start.y, start.vy, start.on_ground)
            hold, tick, reset = False, tick0, False
            dead = won = False
            self.checkpoint_requested = False
            while not (dead or won or reset):
                if tick % self.frame_skip == 0:
                    # Like the mod: a requested checkpoint is placed at the end of the frame,
                    # i.e. after the requesting decision's physics ticks have run.
                    if self.checkpoint_requested and self.practice:
                        self.checkpoints.append(State(s.x, s.y, s.vy, s.on_ground))
                    self.checkpoint_requested = False
                    if self.snap_next < len(self.snap_targets):
                        # Like the mod's postUpdate after the previous decision: first good moment
                        # (released, on the ground) at or after each target.
                        if self.replay_pos >= self.snap_targets[self.snap_next] and not hold and s.on_ground:
                            self.snaps.append((State(s.x, s.y, s.vy, s.on_ground), tick))
                            self.snap_next += 1
                        while (self.snap_next + 1 < len(self.snap_targets)
                               and self.replay_pos >= self.snap_targets[self.snap_next + 1]):
                            self.snap_next += 1
                        if not self.replay:
                            self.snap_targets = []
                    if self.replay:
                        hold = bool(self.replay.pop(0))
                        self.replay_pos += 1
                        tick += 1
                        dead = physics_tick(s, hold, lvl)
                        won = not dead and s.x >= lvl.length
                        continue
                    hold, cmd = self.exchange(tick, s, lvl, hold, False, False)
                    reset = self.apply(cmd, s)
                    if reset:
                        break
                tick += 1
                dead = physics_tick(s, hold, lvl)
                won = not dead and s.x >= lvl.length
            self.replay = []
            if dead or won:
                _, cmd = self.exchange(tick, s, lvl, hold, dead, won)
                self.apply(cmd, s, terminal=True)
            self.episode += 1
            attempts += 1
            if self.load_request is not None:  # like the mod: leave and open the requested level
                attempts, seed, self.load_request = 0, self.load_request, None
                self.checkpoints.clear()
                self.snaps = []
                lvl = make_level(seed, self.length)
                self.hello(lvl)
            elif attempts >= self.attempts_per_level:
                attempts = 0
                self.checkpoints.clear()
                self.snaps = []
                self.level_index = (self.level_index + 1) % len(self.level_seeds)
                lvl = make_level(self.level_seeds[self.level_index], self.length)
                self.hello(lvl)

    def apply(self, cmd: int, s: State, terminal: bool = False) -> bool:
        """Returns True if the episode should be reset now."""
        if cmd == P.CMD_RESET:
            return True
        arg = self.last_arg
        if cmd == P.CMD_SNAPSHOT and not terminal:
            self.snaps = []  # like the mod: the old slots go when new ones are asked for
            slots, window = max(1, min(32, arg >> 16)), arg & 0xFFFF
            end = len(self.replay)
            start = max(0, end - window)
            self.snap_targets = [start + (end - start) * i // slots for i in range(slots)]
            self.snap_next = 0
        elif cmd == P.CMD_RESTORE and terminal:
            self.restore_slot = arg
        if cmd == P.CMD_MARK_CHECKPOINT and self.practice and not terminal:
            self.checkpoint_requested = True
        elif cmd == P.CMD_REMOVE_CHECKPOINT and self.checkpoints:
            self.checkpoints.pop()
        elif cmd == P.CMD_CLEAR_CHECKPOINTS:
            self.checkpoints.clear()
        elif cmd in (P.CMD_PRACTICE_ON, P.CMD_PRACTICE_OFF):
            want = cmd == P.CMD_PRACTICE_ON
            if want != self.practice:
                self.practice = want
                self.checkpoints.clear()
                return True
        return False


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Fake GD client for testing the trainer")
    p.add_argument("--port", type=int, default=27940)
    p.add_argument("--frame-skip", type=int, default=2)
    p.add_argument("--levels", type=int, default=5, help="how many different random levels to cycle through")
    p.add_argument("--attempts-per-level", type=int, default=200)
    p.add_argument("--first-seed", type=int, default=1,
                   help="level seed to start from; use unseen seeds to test sightreading")
    p.add_argument("--length", type=float, default=6000.0,
                   help="level length in game units (1500 = ~5 s levels for quick smoke tests)")
    a = p.parse_args(argv)
    FakeGame(a.port, a.frame_skip, a.levels, a.attempts_per_level, a.first_seed, a.length).run()


if __name__ == "__main__":
    main()
