"""Is the internet up? (Dec 17: the laptop woke from sleep before its network did; the harvest marked 3,082 levels
tried in 2 s and the rescue 3 levels "unavailable" in 1 s, because a failed download looked like a bad level.)

network_up() checks now (DNS lookup of GD's server; can block for seconds when DNS hangs: not on GD's thread).
NetMonitor().ok is a cached answer, refreshed by a daemon thread: safe to read on the trainer's main loop.
"""

from __future__ import annotations

import socket
import threading
import time

HOST = "www.boomlings.com"


def network_up(host: str = HOST) -> bool:
    try:
        socket.getaddrinfo(host, 80)
        return True
    except OSError:
        return False


class NetMonitor:
    def __init__(self, every: float = 15.0):
        self.ok = True
        self.checked = 0.0
        t = threading.Thread(target=self._run, args=(every,), daemon=True, name="netcheck")
        t.start()

    def _run(self, every: float) -> None:
        while True:
            self.ok = network_up()
            self.checked = time.time()
            time.sleep(every if self.ok else 5.0)
