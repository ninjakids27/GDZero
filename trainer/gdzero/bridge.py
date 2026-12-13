"""Linux bridge: lets GD's pause-menu buttons (Practice / Normal / Watch AI / Watch best run)
start the trainer when GD runs under Proton.

    python -m gdzero bridge            the service (systemd user unit gdzero-bridge)

The mod starts the trainer as `cmd.exe /c "<python>" -u -m gdzero ...` inside Wine, where there
is no Linux Python. tools/linux/install-bridge.sh points the mod's "Python executable" setting at
tools/linux/gdzero-bridge.bat, which writes its arguments to <runs>/.bridge/<id>.req and then
heartbeats <id>.beat once a second until <id>.done appears. This service:

  1. takes each request (renames it to .taken, writes .ack), turns the Wine paths in it into
     Linux paths and starts `python -u -m gdzero <args>` (train or play only) with the log in
     <runs>/<run>.log, like tools/autopilot.sh;
  2. stops that trainer (SIGTERM, then SIGKILL) when the heartbeat stops: the mod ended the .bat
     (Stop, or GD closed), as the Windows job object would have killed the trainer;
  3. when the trainer exits, writes <id>.code (exit code) and <id>.done (what the .bat prints:
     the log's last lines if it failed).
"""

from __future__ import annotations

import argparse
import fcntl
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

TRAINER_DIR = Path(__file__).resolve().parents[1]
HEARTBEAT_TIMEOUT = 15.0   # s without a heartbeat -> the .bat is gone
STOP_GRACE = 15.0          # s between SIGTERM and SIGKILL. A normal Stop never gets here: the mod
                           # first sends the shutdown message, the trainer saves and exits by itself.
COMMANDS = {"train", "play"}


def split_windows_args(line: str) -> list[str]:
    """Splits a cmd.exe argument line: whitespace separates, double quotes group, no escapes
    (the mod's arguments are run names [A-Za-z0-9_-], numbers, flags and quoted paths)."""
    out, cur, quoted, has = [], [], False, False
    for ch in line.strip():
        if ch == '"':
            quoted, has = not quoted, True
        elif ch.isspace() and not quoted:
            if has:
                out.append("".join(cur))
            cur, has = [], False
        else:
            cur.append(ch)
            has = True
    if has:
        out.append("".join(cur))
    return out


def wine_to_linux(path: str) -> str:
    r"""Z:\home\me\x -> /home/me/x (Wine's Z: is /). Other drives can't be mapped: ''."""
    p = path.replace("\\", "/")
    if len(p) >= 2 and p[1] == ":":
        if p[0].upper() != "Z":
            return ""
        p = p[2:] or "/"
    return p if p.startswith("/") else ""


def parse_request(line: str, runs_default: Path) -> tuple[list[str], str, Path]:
    """-> (gdzero arguments, run name, runs dir). Raises ValueError for anything unexpected."""
    argv = split_windows_args(line)
    if argv[:3] != ["-u", "-m", "gdzero"] or len(argv) < 4 or argv[3] not in COMMANDS:
        raise ValueError(f"not a trainer command: {line.strip()!r}")
    args = argv[3:]
    run, runs = "default", runs_default
    out: list[str] = []
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--runs-dir" and i + 1 < len(args):
            linux = wine_to_linux(args[i + 1])
            runs = Path(linux) if linux else runs_default
            out += ["--runs-dir", str(runs)]
            i += 2
            continue
        if a == "--run" and i + 1 < len(args):
            run = args[i + 1]
            if not run or any(not (c.isalnum() or c in "-_") for c in run):
                raise ValueError(f"bad run name {run!r}")
        out.append(a)
        i += 1
    return out, run, runs


class Job:
    def __init__(self, rid: str, proc: subprocess.Popen, log: Path):
        self.rid, self.proc, self.log = rid, proc, log
        self.started = time.time()
        self.stop_sent: float | None = None
        self.finished: float | None = None


def log_tail(log: Path, n: int = 15) -> str:
    try:
        return "\n".join(log.read_text(errors="replace").splitlines()[-n:])
    except OSError:
        return ""


def write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(text)
    os.replace(tmp, path)


def say(msg: str) -> None:
    print(f"[bridge] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def start(rid: str, line: str, q: Path, runs_default: Path, python: str) -> Job | None:
    try:
        args, run, runs = parse_request(line, runs_default)
    except ValueError as e:
        say(f"request {rid} refused: {e}")
        write(q / f"{rid}.done", f"GDZero bridge: refused ({e})\r\n")
        write(q / f"{rid}.code", "2")
        return None
    runs.mkdir(parents=True, exist_ok=True)
    log = runs / f"{run}.log"
    if log.exists():  # keep the previous log, as autopilot does
        log.rename(runs / f"{run}.{time.strftime('%Y%m%d-%H%M%S')}.log")
    cmd = [python, "-u", "-m", "gdzero", *args]
    say(f"request {rid}: {' '.join(cmd[3:])} (log {log})")
    out = open(log, "w")
    proc = subprocess.Popen(cmd, cwd=TRAINER_DIR, stdout=out, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, start_new_session=True)
    out.close()
    write(q / f"{rid}.ack", f"{proc.pid}")
    return Job(rid, proc, log)


def serve(q: Path, runs_default: Path, python: str, poll: float = 0.5) -> None:
    q.mkdir(parents=True, exist_ok=True)
    lock = open(q / "bridge.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        say(f"another bridge already serves {q}; exiting")
        return
    say(f"serving {q} (python {python})")
    jobs: dict[str, Job] = {}
    stopping = False

    def on_term(*_):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)

    while not stopping:
        now = time.time()
        for req in sorted(q.glob("*.req")):
            rid = req.stem
            taken = req.with_suffix(".taken")
            try:
                req.rename(taken)
                line = taken.read_text(errors="replace")
            except OSError:
                continue
            job = start(rid, line, q, runs_default, python)
            if job is not None:
                jobs[rid] = job
        for rid, job in list(jobs.items()):
            code = job.proc.poll()
            if code is not None and job.finished is None:
                job.finished = now
                msg = "trainer stopped.\r\n" if code == 0 or job.stop_sent else (
                    f"The trainer exited with code {code}. Last lines of {job.log}:\r\n\r\n"
                    + log_tail(job.log).replace("\n", "\r\n") + "\r\n")
                write(q / f"{rid}.done", msg)
                write(q / f"{rid}.code", "0" if job.stop_sent else str(code))
                say(f"request {rid}: trainer exited ({code})")
            if job.finished is None:
                beat = q / f"{rid}.beat"
                try:
                    age = now - beat.stat().st_mtime
                except OSError:  # the .bat writes it before its request: gone = the .bat is gone
                    age = now - job.started
                if job.stop_sent is None and age > HEARTBEAT_TIMEOUT:
                    say(f"request {rid}: GD side gone (no heartbeat for {age:.0f} s): stopping the trainer")
                    job.stop_sent = now
                    os.killpg(job.proc.pid, signal.SIGTERM)
                elif job.stop_sent is not None and now - job.stop_sent > STOP_GRACE:
                    say(f"request {rid}: trainer didn't stop: killing it")
                    os.killpg(job.proc.pid, signal.SIGKILL)
                    job.stop_sent = now
            elif now - job.finished > 60:  # the .bat has long read .done: clean up
                for suf in (".taken", ".ack", ".beat", ".done", ".code"):
                    (q / f"{rid}{suf}").unlink(missing_ok=True)
                del jobs[rid]
        # leftovers of requests from before a restart of this service
        for f in q.glob("*.beat"):
            if f.stem not in jobs and now - f.stat().st_mtime > 300:
                for suf in (".taken", ".ack", ".beat", ".done", ".code", ".req"):
                    (q / f"{f.stem}{suf}").unlink(missing_ok=True)
        time.sleep(poll)

    for job in jobs.values():  # the service is stopping: take the trainers along
        if job.proc.poll() is None:
            os.killpg(job.proc.pid, signal.SIGTERM)
    say("stopped")


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser(prog="gdzero bridge", description=__doc__.split("\n")[0])
    p.add_argument("--runs-dir", default=str(TRAINER_DIR / "runs"),
                   help="where the .bat's requests are (<runs>/.bridge) and the default runs dir")
    p.add_argument("--python", default=sys.executable, help="Python that runs the trainer")
    a = p.parse_args(argv)
    runs = Path(a.runs_dir)
    serve(runs / ".bridge", runs, a.python)


if __name__ == "__main__":
    main(sys.argv[1:])
