"""Level catalogs from GD's own server, labelled with what the project has done with each level.

    python -m gdzero catalog fetch        both lists (resumable; one request at a time, ~4-5 h)
    python -m gdzero catalog label        (re)write the labels from the runs (fast, run any time)
    python -m gdzero catalog --status

Writes levels/catalog/:
  rated.json    every star-rated level that is not a platformer, two-player or Auto level (~56k)
  popular_unrated.json   the 10,000 most-liked unrated levels (no platformer / two-player)
Each level: id, name, creator id, difficulty (tier name), stars, length, likes, downloads,
featured/epic, version, and labels: `status` = harvested (an exact run exists: `demo` names the file) /
failed (tried, no run) / heldout (exam level) / reserved (goal level) / untried, plus `tried_by`.

How the lists are fetched (Dec 15):
  rated: newest-rated order (type 4) pages through all of them (the server serves every page);
  unrated: the server stops at result 5,000 in most-liked order, so each length (tiny..XL) is asked
  separately (5 x top 5,000), merged and cut to the top 10,000 by likes. The fetch checks the cut is
  exact (every length's 5,000th level has fewer likes than the 10,000th overall) and says so if not.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

from .levels import SECRET, URL

TRAINER = Path(__file__).resolve().parents[1]
OUT = TRAINER / "levels" / "catalog"
LENGTHS = ["tiny", "short", "medium", "long", "XL", "platformer"]
DEMON = {3: "easy demon", 4: "medium demon", 0: "hard demon", 5: "insane demon", 6: "extreme demon"}
DIFF = {0: "N/A", 10: "easy", 20: "normal", 30: "hard", 40: "harder", 50: "insane"}
DELAY = [2.5]  # seconds between requests; grows 50% on every 429 (Dec 15: two lists at 2 s each got
               # "429 Too Many Requests"; the harvest downloads its levels from the same server)


def parse(body: str) -> tuple[list[dict], int]:
    """Levels on a result page and the result count (total) the server reports."""
    sections = body.split("#")
    total = 0
    if len(sections) > 3:
        try:
            total = int(sections[3].split(":")[0])
        except ValueError:
            pass
    out = []
    for chunk in sections[0].split("|"):
        parts = chunk.split(":")
        if len(parts) < 2:
            continue
        kv = dict(zip(parts[::2], parts[1::2]))
        try:
            demon, auto = kv.get("17") == "1", kv.get("25") == "1"
            num = int(kv.get("9", 0) or 0)
            diff = ("auto" if auto else DEMON.get(int(kv.get("43", 0) or 0), "hard demon") if demon
                    else DIFF.get(num, "N/A"))
            out.append(dict(
                id=int(kv["1"]), name=kv.get("2", ""), creator_id=int(kv.get("6", 0) or 0), difficulty=diff,
                stars=int(kv.get("18", 0) or 0), length=LENGTHS[min(int(kv.get("15", 0) or 0), 5)],
                likes=int(kv.get("14", 0) or 0), downloads=int(kv.get("10", 0) or 0),
                featured=int(kv.get("19", 0) or 0) > 0, epic=int(kv.get("42", 0) or 0),
                version=int(kv.get("5", 0) or 0), game_version=int(kv.get("13", 0) or 0),
                two_player=kv.get("31") == "1", auto=auto, requested_stars=int(kv.get("39", 0) or 0)))
        except (KeyError, ValueError):
            pass
    return out, total


def request(filters: dict, page: int, typ: str) -> tuple[list[dict], int]:
    data = {"secret": SECRET, "type": typ, "str": "", "page": str(page), "gameVersion": "22",
            "binaryVersion": "42", **filters}
    req = urllib.request.Request(URL, data=urllib.parse.urlencode(data).encode(), headers={"User-Agent": ""})
    for wait in (0, 10, 60, 300):  # back off on errors; never retry fast
        time.sleep(wait)
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                body = r.read().decode("utf-8", "replace")
            if body.strip() == "-1":
                return [], 0
            return parse(body)
        except Exception as e:
            if "429" in str(e):
                DELAY[0] = min(30.0, DELAY[0] * 1.5)
            print(f"  page {page}: {e}; retrying in {max(10, wait * 6)} s (delay now {DELAY[0]:.1f} s)", flush=True)
    raise RuntimeError(f"page {page}: server keeps failing")


class Pages:
    """One paged query, cached page by page in a .jsonl file so a stopped fetch resumes."""

    def __init__(self, name: str, filters: dict, typ: str, max_page: int | None = None):
        self.name, self.filters, self.typ, self.max_page = name, filters, typ, max_page
        self.cache = OUT / ".pages" / f"{name}.jsonl"

    def done(self) -> dict[int, list]:
        pages = {}
        if self.cache.exists():
            for line in self.cache.read_text().splitlines():
                try:
                    row = json.loads(line)
                    pages[row["page"]] = row
                except ValueError:
                    pass
        return pages

    def fetch(self, log) -> list[dict]:
        self.cache.parent.mkdir(parents=True, exist_ok=True)
        pages = self.done()
        total = max((r.get("total", 0) for r in pages.values()), default=0)
        page = 0
        while True:
            n_pages = (total + 9) // 10 if total else None
            if self.max_page is not None:
                n_pages = min(n_pages or self.max_page, self.max_page)
            if n_pages is not None and page >= n_pages:
                break
            if page not in pages:
                levels, t = request(self.filters, page, self.typ)
                total = t or total
                row = dict(page=page, total=total, levels=levels)
                with open(self.cache, "a") as f:
                    f.write(json.dumps(row) + "\n")
                pages[page] = row
                if page % 50 == 0:
                    log(f"{self.name}: page {page + 1}/{n_pages or '?'}")
                time.sleep(DELAY[0])
                if not levels and page > 0:
                    break  # past the end
            else:
                total = pages[page].get("total", total) or total
            page += 1
        return [l for p in sorted(pages) for l in pages[p]["levels"]]


def fetch_rated(log) -> None:
    levels = Pages("rated", {"star": "1", "len": "0,1,2,3,4"}, "4").fetch(log)
    keep = {l["id"]: l for l in levels if not l["two_player"] and not l["auto"] and l["stars"] > 0
            and l["length"] != "platformer"}
    write(OUT / "rated.json", sorted(keep.values(), key=lambda l: -l["likes"]),
          note="every star-rated level except platformer, two-player and Auto levels; most liked first")
    log(f"rated: {len(keep)} levels")


def fetch_popular(log, n: int = 10000) -> None:
    per_len, cut_check = {}, {}
    for i, length in enumerate(LENGTHS[:5]):
        levels = Pages(f"unrated-{length}", {"noStar": "1", "len": str(i)}, "2", max_page=500).fetch(log)
        per_len[length] = [l for l in levels if not l["two_player"] and l["stars"] == 0]
        cut_check[length] = min((l["likes"] for l in levels), default=0) if len(levels) >= 4990 else -1
    merged = {l["id"]: l for ls in per_len.values() for l in ls}
    top = sorted(merged.values(), key=lambda l: -l["likes"])[:n]
    cutoff = top[-1]["likes"] if top else 0
    short = [k for k, v in cut_check.items() if v >= cutoff]
    note = (f"the {len(top)} most-liked unrated levels (no platformer / two-player), from GD's most-liked "
            f"search per length; likes >= {cutoff}")
    if short:
        note += (f". NOT exact for lengths {', '.join(short)}: the server's 5,000-result limit was reached "
                 f"above the cutoff, so a few levels of those lengths may be missing")
    write(OUT / "popular_unrated.json", top, note=note)
    log(f"popular unrated: {len(top)} levels, likes >= {cutoff}{' (cut not exact: ' + ','.join(short) + ')' if short else ''}")


def write(path: Path, levels: list[dict], note: str) -> None:
    """One level per line (readable diffs), labels added."""
    label(levels)
    path.parent.mkdir(parents=True, exist_ok=True)
    head = json.dumps(dict(fetched=time.strftime("%Y-%m-%d"), note=note, count=len(levels)))[:-1]
    body = ",\n".join(json.dumps(l, ensure_ascii=False) for l in levels)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(head + ', "levels": [\n' + body + "\n]}\n")
    tmp.replace(path)


# ---- labels -------------------------------------------------------------------------------------
def project_state() -> dict[int, dict]:
    """What the project did with each level id: demos, tried-and-failed rows, held-out, reserved."""
    runs = TRAINER / "runs"
    state: dict[int, dict] = {}

    def mark(lid: int, **kw):
        state.setdefault(lid, {}).update(kw)

    for f in glob.glob(str(runs / "*" / "campaign.json")):
        run = Path(f).parent.name
        try:
            rows = json.loads(Path(f).read_text()).get("levels", [])
        except (OSError, ValueError):
            continue
        for r in rows if isinstance(rows, list) else rows.values():
            if isinstance(r, dict) and "id" in r and r.get("status") in ("failed", "harvested", "beaten", "exact"):
                mark(int(r["id"]), **{f"tried_{run}": r["status"]})
    for f in glob.glob(str(runs / "*" / "harvest.csv")):
        run = Path(f).parent.name
        for r in csv.DictReader(open(f)):
            mark(int(r["id"]), **{f"tried_{run}": "harvested" if r.get("imported") == "1" else "failed"})
    for f in glob.glob(str(runs / "*" / "demos" / "*.npz")):
        m = re.search(r"_(\d+)\.npz$", f)
        if m:
            mark(int(m.group(1)), demo=str(Path(f).relative_to(runs)))
    for name, tag in (("heldout.json", "heldout"), ("reserved.json", "reserved")):
        try:
            for l in json.loads((TRAINER / "levels" / name).read_text())["levels"]:
                mark(int(l["id"]), special=tag)
        except (OSError, ValueError, KeyError):
            pass
    return state


def label(levels: list[dict], state: dict[int, dict] | None = None) -> None:
    state = project_state() if state is None else state
    for l in levels:
        s = state.get(l["id"], {})
        tried = sorted(k[6:] for k in s if k.startswith("tried_"))
        l["status"] = (s["special"] if "special" in s else "harvested" if "demo" in s
                       else "failed" if tried else "untried")
        l["demo"] = s.get("demo", "")
        l["tried_by"] = tried


def relabel(log) -> None:
    state = project_state()
    for name in ("rated.json", "popular_unrated.json"):
        path = OUT / name
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        label(data["levels"], state)
        write(path, data["levels"], data.get("note", ""))
        counts: dict[str, int] = {}
        for l in data["levels"]:
            counts[l["status"]] = counts.get(l["status"], 0) + 1
        log(f"{name}: {len(data['levels'])} levels, " + ", ".join(f"{v} {k}" for k, v in sorted(counts.items())))


def status() -> None:
    for name in ("rated", "unrated-tiny", "unrated-short", "unrated-medium", "unrated-long", "unrated-XL"):
        p = Pages(name, {}, "")
        pages = p.done()
        total = max((r.get("total", 0) for r in pages.values()), default=0)
        want = min((total + 9) // 10, 500) if name.startswith("unrated") else (total + 9) // 10
        print(f"{name:16s} {len(pages):5d} / {want or '?'} pages")
    for name in ("rated.json", "popular_unrated.json"):
        print(f"{name}: {'written' if (OUT / name).exists() else 'not yet'}")


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser(prog="gdzero catalog", description=__doc__.split("\n")[0])
    p.add_argument("cmd", nargs="?", default="label", choices=["fetch", "label"])
    p.add_argument("--status", action="store_true")
    a = p.parse_args(argv)
    log = lambda m: print(f"[catalog {time.strftime('%H:%M')}] {m}", flush=True)
    if a.status:
        status()
        return
    if a.cmd == "label":
        relabel(log)
        return
    # One list after the other: one request at a time to GD's server.
    fetch_popular(log)
    fetch_rated(log)
    log("done")
