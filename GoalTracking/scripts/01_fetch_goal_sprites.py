"""
01_fetch_goal_sprites.py — pull NHL EDGE goal-tracking replays ("sprites").

For every non-shootout goal since 2023-24 (the first season the NHL serves
these), fetch the frame-by-frame x/y of all players + the puck from the
undocumented endpoint behind NHL.com's goal visualizer:

    https://wsr.nhle.com/sprites/<season>/<gameId>/ev<eventId>.json

Each sprite is ~140 frames at 10 fps (~14 s) around the goal. Coordinates are
in inches from the rink corner: x 0..2400 (200 ft), y 0..1020 (85 ft).
Object id "1" is the puck.

Output (resumable cache, gitignored): GoalTracking/raw/<season>/<gameId>.json.gz
    {"game_id", "season", "game_type", "home": {...}, "away": {...},
     "goals": [<PBP goal play dict>...],
     "sprites": {"<eventId>": {"status": 200, "ts0": int,
                               "frames": [[frame, obj_id, player_id, team_id, x, y], ...]}
                 | {"status": 403}}}

Only FINAL games are written, so re-running picks up new live-season games.
PBP comes from the Zones/raw/pbp cache when it is final, else the NHL API.

Usage:
    python GoalTracking/scripts/01_fetch_goal_sprites.py              # all seasons
    python GoalTracking/scripts/01_fetch_goal_sprites.py --seasons 20262027
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "GoalTracking" / "raw"
PBP_CACHE = ROOT / "Zones" / "raw" / "pbp"
GAME_IDS = ROOT / "Data" / "game_ids.csv"

FIRST_SEASON = 20232024
SPRITE_URL = "https://wsr.nhle.com/sprites/{season}/{gid}/ev{ev}.json"
PBP_URL = "https://api-web.nhle.com/v1/gamecenter/{gid}/play-by-play"
HEADERS = {"User-Agent": "Mozilla/5.0 (research script)", "Referer": "https://www.nhl.com/"}
FINAL_STATES = {"OFF", "FINAL"}

_session = requests.Session()
_session.headers.update(HEADERS)


def _get(url: str, tries: int = 5) -> requests.Response | None:
    for i in range(tries):
        try:
            r = _session.get(url, timeout=20)
        except requests.RequestException:
            time.sleep(1.5 * (i + 1))
            continue
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(2 ** i + random.random())
            continue
        return r
    return None


def _load_pbp(gid: int) -> dict | None:
    p = PBP_CACHE / f"{gid}.json"
    if p.exists():
        try:
            d = json.loads(p.read_text())
            if d.get("gameState") in FINAL_STATES:
                return d
        except (json.JSONDecodeError, OSError):
            pass
    r = _get(PBP_URL.format(gid=gid))
    if r is None or r.status_code != 200:
        return None
    d = r.json()
    return d if d.get("gameState") in FINAL_STATES else None


def _compact(frames: list[dict]) -> tuple[int, list[list]]:
    ts0 = frames[0]["timeStamp"]
    out = []
    for f in frames:
        fi = f["timeStamp"] - ts0
        for k, v in f.get("onIce", {}).items():
            if v.get("x") is None or v.get("y") is None:
                continue                      # a player occasionally drops out of tracking
            out.append([fi, int(k), v.get("playerId") or None, v.get("teamId") or None,
                        round(float(v["x"]), 1), round(float(v["y"]), 1)])
    return ts0, out


def fetch_game(gid: int, season: int, game_type: str) -> tuple[int, str]:
    out = RAW / str(season) / f"{gid}.json.gz"
    if out.exists():
        return gid, "cached"
    pbp = _load_pbp(gid)
    if pbp is None:
        return gid, "not_final"
    goals = [p for p in pbp.get("plays", [])
             if p.get("typeDescKey") == "goal"
             and p.get("periodDescriptor", {}).get("periodType") != "SO"]
    sprites = {}
    for g in goals:
        ev = g["eventId"]
        r = _get(SPRITE_URL.format(season=season, gid=gid, ev=ev))
        if r is None:
            return gid, "error"          # don't write a partial game; retry next run
        if r.status_code == 200:
            try:
                ts0, fr = _compact(r.json())
                sprites[str(ev)] = {"status": 200, "ts0": ts0, "frames": fr}
            except (ValueError, KeyError, IndexError, TypeError):
                sprites[str(ev)] = {"status": -1}
        else:
            sprites[str(ev)] = {"status": r.status_code}
        time.sleep(0.05)
    team = lambda t: {k: t.get(k) for k in ("id", "abbrev")}
    roster = [{"playerId": r.get("playerId"), "teamId": r.get("teamId"),
               "pos": r.get("positionCode"), "num": r.get("sweaterNumber"),
               "name": f'{(r.get("firstName") or {}).get("default", "")} '
                       f'{(r.get("lastName") or {}).get("default", "")}'.strip()}
              for r in pbp.get("rosterSpots", [])]
    rec = {"game_id": gid, "season": season, "game_type": game_type,
           "home": team(pbp["homeTeam"]), "away": team(pbp["awayTeam"]),
           "roster": roster, "goals": goals, "sprites": sprites}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as fh:
        json.dump(rec, fh, separators=(",", ":"))
    tmp.rename(out)
    ok = sum(1 for s in sprites.values() if s["status"] == 200)
    return gid, f"ok {ok}/{len(goals)}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", nargs="*", type=int)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="debug: only N games")
    ap.add_argument("--repair", action="store_true", help="after fetching, re-try failed sprites")
    a = ap.parse_args()

    g = pd.read_csv(GAME_IDS)
    g = g[(g.season >= FIRST_SEASON) & g.game_type.isin(["regular", "playoff"])]
    if a.seasons:
        g = g[g.season.isin(a.seasons)]
    todo = [(int(r.game_id), int(r.season), r.game_type) for r in g.itertuples()
            if not (RAW / str(r.season) / f"{r.game_id}.json.gz").exists()]
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(todo)} games to fetch", flush=True)

    counts: dict[str, int] = {}
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(fetch_game, *t) for t in todo]
        for i, f in enumerate(as_completed(futs), 1):
            gid, status = f.result()
            key = status.split()[0]
            counts[key] = counts.get(key, 0) + 1
            if i % 50 == 0 or i == len(todo):
                rate = i / max(time.time() - t0, 1e-9)
                print(f"[{i}/{len(todo)}] {rate:.1f} games/s  {counts}", flush=True)
    print("done", counts)
    if a.repair:
        repair(a.seasons)


def repair(seasons: list[int] | None) -> None:
    """Re-fetch sprites cached with status -1 (parse failure) or a transient error."""
    fixed = tried = 0
    for fp in sorted(p for p in RAW.rglob("*.json.gz") if p.name.split(".")[0].isdigit()):
        if seasons and int(fp.parent.name) not in seasons:
            continue
        rec = json.load(gzip.open(fp))
        bad = [ev for ev, s in rec["sprites"].items() if s.get("status") in (-1, 429, 500, 502, 503)]
        if not bad:
            continue
        for ev in bad:
            tried += 1
            r = _get(SPRITE_URL.format(season=rec["season"], gid=rec["game_id"], ev=ev))
            if r is not None and r.status_code == 200:
                try:
                    ts0, fr = _compact(r.json())
                    rec["sprites"][ev] = {"status": 200, "ts0": ts0, "frames": fr}
                    fixed += 1
                except (ValueError, KeyError, IndexError, TypeError):
                    pass
        tmp = fp.with_suffix(".tmp")
        with gzip.open(tmp, "wt") as fh:
            json.dump(rec, fh, separators=(",", ":"))
        tmp.rename(fp)
    print(f"repair: fixed {fixed}/{tried}")


if __name__ == "__main__":
    sys.exit(main())
