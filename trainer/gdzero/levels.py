"""Rated online levels, by difficulty tier, for the ladder campaign.

python -m gdzero levels [--pages 8] [--max-page 60] [--out levels/rated.json]
python -m gdzero levels --tiers easy-demon --pages 20 --max-page 150   (more of one tier,
                                                     merged into the existing list)

Asks GD's own level server (the search the game uses, most-liked order) for star-rated
levels of each difficulty, from random result pages so the sample isn't only the famous
levels. Platformer levels (length 5), two-player levels and Auto levels are left out
(the agent plays one player only). One request per second.

Tiers, easiest first: easy, normal, hard, harder, insane, easy demon, medium demon,
hard demon, insane demon, extreme demon.
"""

from __future__ import annotations

import argparse
import json
import random
import time
import urllib.parse
import urllib.request
from pathlib import Path

URL = "http://www.boomlings.com/database/getGJLevels21.php"
SECRET = "Wmfd2893gb7"  # the public constant every GD client sends

# tier name -> search filters
TIERS: list[tuple[str, dict]] = [
    ("easy", {"diff": "1"}),
    ("normal", {"diff": "2"}),
    ("hard", {"diff": "3"}),
    ("harder", {"diff": "4"}),
    ("insane", {"diff": "5"}),
    ("easy demon", {"diff": "-2", "demonFilter": "1"}),
    ("medium demon", {"diff": "-2", "demonFilter": "2"}),
    ("hard demon", {"diff": "-2", "demonFilter": "3"}),
    ("insane demon", {"diff": "-2", "demonFilter": "4"}),
    ("extreme demon", {"diff": "-2", "demonFilter": "5"}),
]
TIER_NAMES = [t for t, _ in TIERS]
LENGTHS = ["tiny", "short", "medium", "long", "XL", "platformer"]


def _parse(body: str) -> list[dict]:
    levels = []
    for chunk in body.split("#")[0].split("|"):
        parts = chunk.split(":")
        if len(parts) < 2:
            continue
        kv = dict(zip(parts[::2], parts[1::2]))
        try:
            levels.append(dict(
                id=int(kv["1"]), name=kv.get("2", ""), stars=int(kv.get("18", 0) or 0),
                length=int(kv.get("15", 0) or 0), version=int(kv.get("13", 0) or 0),
                auto=kv.get("25", "") == "1", demon=kv.get("17", "") == "1",
                two_player=kv.get("31", "") == "1",
                downloads=int(kv.get("10", 0) or 0), likes=int(kv.get("14", 0) or 0),
                epic=int(kv.get("42", 0) or 0), featured=int(kv.get("19", 0) or 0) > 0))
        except (KeyError, ValueError):
            pass
    return levels


def search(filters: dict, page: int) -> list[dict]:
    data = {"secret": SECRET, "type": "2", "str": "", "star": "1", "len": "0,1,2,3,4",
            "page": str(page), "gameVersion": "22", "binaryVersion": "42", **filters}
    req = urllib.request.Request(URL, data=urllib.parse.urlencode(data).encode(),
                                 headers={"User-Agent": ""})  # the server rejects browser agents
    with urllib.request.urlopen(req, timeout=20) as r:
        body = r.read().decode("utf-8", "replace")
    if body.strip() in ("-1", ""):
        return []
    return _parse(body)


DOWNLOAD_URL = "http://www.boomlings.com/database/downloadGJLevel22.php"


def download(level_id: int) -> str:
    """The level's raw (uncompressed) level string, from GD's own server (what the game itself
    downloads). Used for tools that build the level from a file, e.g. gdsolver's `levelfile=`."""
    import base64
    import zlib
    data = {"secret": SECRET, "levelID": str(level_id), "gameVersion": "22", "binaryVersion": "42"}
    req = urllib.request.Request(DOWNLOAD_URL, data=urllib.parse.urlencode(data).encode(),
                                 headers={"User-Agent": ""})
    with urllib.request.urlopen(req, timeout=30) as r:
        body = r.read().decode("utf-8", "replace")
    if body.strip() in ("-1", ""):
        raise ValueError(f"level {level_id}: the server has no such level")
    parts = body.split("#")[0].split(":")
    kv = dict(zip(parts[::2], parts[1::2]))
    blob = kv.get("4", "")
    if not blob:
        raise ValueError(f"level {level_id}: no level data in the reply")
    if blob.startswith("kS") or blob.startswith("k"):  # some very old levels are stored uncompressed
        return blob
    raw = base64.urlsafe_b64decode(blob + "=" * (-len(blob) % 4))
    return zlib.decompress(raw, 15 + 32).decode("utf-8", "replace")


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser(prog="gdzero levels")
    p.add_argument("--pages", type=int, default=8, help="result pages per tier (10 levels each)")
    p.add_argument("--max-page", type=int, default=60, help="sample pages from 0..max-page")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tiers", default="",
                   help='only these tiers, comma-separated (e.g. "easy-demon"); merged into --out')
    p.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "levels" / "rated.json"))
    a = p.parse_args(argv)
    rng = random.Random(a.seed)
    only = {t.replace("-", " ").replace("_", " ").strip().lower() for t in a.tiers.split(",") if t.strip()}
    if only - set(TIER_NAMES):
        raise SystemExit(f"unknown tier(s): {', '.join(sorted(only - set(TIER_NAMES)))}")
    out: dict[str, list[dict]] = {}
    path = Path(a.out)
    if only and path.exists():
        out = json.loads(path.read_text())["levels"]
    for tier, filters in TIERS:
        if only and tier not in only:
            continue
        seen: dict[int, dict] = {l["id"]: l for l in out.get(tier, [])}
        pages = [0] + rng.sample(range(1, a.max_page + 1), a.pages - 1)
        for pg in pages:
            try:
                got = search(filters, pg)
            except Exception as e:
                print(f"  {tier} page {pg}: {e}")
                got = []
            for lv in got:
                if lv["length"] < 5 and not lv["auto"] and not lv["two_player"] and lv["stars"] > 0:
                    lv["tier"] = tier
                    seen[lv["id"]] = lv
            time.sleep(1.0)
        out[tier] = sorted(seen.values(), key=lambda l: -l["likes"])
        print(f"{tier:14s} {len(out[tier]):3d} levels  (e.g. " +
              ", ".join(l["name"] for l in out[tier][:4]) + ")", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"fetched": time.strftime("%Y-%m-%d"), "tiers": TIER_NAMES, "levels": out}, indent=1))
    tmp.replace(path)
    print(f"saved {sum(map(len, out.values()))} levels to {path}")


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
