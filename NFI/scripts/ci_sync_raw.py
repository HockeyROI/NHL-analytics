"""Bring the raw game caches up to date so the FULL pipeline can run on CI.

The heavy families (xG, NFI, Zone, Quality Games, Goalies) read three raw
sources that are gitignored and too big to commit:
  - Zones/raw/pbp/{game_id}.json and Zones/raw/shifts/{game_id}.json
  - Data/nhl_shot_events.csv            (shot events, all seasons)
  - NFI/Geometry_post/Data/shift_data.csv  (shifts, all seasons)
On CI they live in the Actions cache (see .github/workflows/update.yml). This
script fills whatever is missing for every game played through yesterday:
fetches PBP + shift charts, repairs live-season games whose shift chart the
NHL API left empty from the HTML game reports, and appends the games missing
from the two CSVs. With an empty cache it bootstraps everything (slow, once);
afterwards each run only touches the new games.

It also adds new players (rookies) from the live season's roster spots to
NFI/output/player_positions.csv (03_onice drops players missing from it) and
refreshes the live season's rows in NFI/output/standings_pool5.csv.

Works the same locally (HOCKEYROI_ROOT defaults to the Mac checkout).
"""
import csv
import datetime as dt
import json
import os
import sys
import time
from zoneinfo import ZoneInfo

import pandas as pd
import requests

ROOT = os.environ.get("HOCKEYROI_ROOT", "/Users/ashgarg/Documents/HockeyROI")
sys.path.insert(0, os.path.join(ROOT, "NFI", "Geometry_post", "NF_PY"))
sys.path.insert(0, os.path.join(ROOT, "Zones", "scripts"))
import build_shift_data as bsh          # noqa: E402
import build_shot_db as bsd             # noqa: E402
import repair_shifts_from_html as rp    # noqa: E402

PBP_DIR = os.path.join(ROOT, "Zones", "raw", "pbp")
SHIFT_DIR = os.path.join(ROOT, "Zones", "raw", "shifts")
GAME_IDS = os.path.join(ROOT, "Data", "game_ids.csv")
SHOTS_CSV = os.path.join(ROOT, "Data", "nhl_shot_events.csv")
SHIFTS_CSV = os.path.join(ROOT, "NFI", "Geometry_post", "Data", "shift_data.csv")
POS_CSV = os.path.join(ROOT, "NFI", "output", "player_positions.csv")
STANDINGS_CSV = os.path.join(ROOT, "NFI", "output", "standings_pool5.csv")
MIN_SHIFTS = 100      # below this a shift chart is treated as empty
SLEEP = 0.05
UA = {"User-Agent": "Mozilla/5.0 (HockeyROI data pipeline)"}

# the repair module resolves its cache relative to Zones/scripts/raw (a local
# symlink); point it at the real cache so it works on a fresh checkout too
rp.PBP_DIR, rp.SHIFTS_DIR = PBP_DIR, SHIFT_DIR


def load_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def n_shifts(sj):
    return len(sj.get("data", [])) if isinstance(sj, dict) else 0


def existing_ids(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return None
    return set(pd.read_csv(path, usecols=["game_id"]).game_id.unique())


def main() -> int:
    os.makedirs(PBP_DIR, exist_ok=True)
    os.makedirs(SHIFT_DIR, exist_ok=True)
    yesterday = (dt.datetime.now(ZoneInfo("America/New_York")).date()
                 - dt.timedelta(days=1)).isoformat()
    games = pd.read_csv(GAME_IDS)
    live = int(games.season.max())
    games = games[games.game_date <= yesterday].sort_values("game_id")
    shot_ids, shift_ids = existing_ids(SHOTS_CSV), existing_ids(SHIFTS_CSV)
    print(f"[sync] {len(games):,} games through {yesterday}; live season {live}; "
          f"shot CSV {'missing' if shot_ids is None else f'{len(shot_ids):,} games'}, "
          f"shift CSV {'missing' if shift_ids is None else f'{len(shift_ids):,} games'}")
    shot_ids, shift_ids = shot_ids or set(), shift_ids or set()

    sess = requests.Session()
    sess.headers.update(UA)
    new_ev, new_sh = [], []
    fetched = repaired = not_final = no_shifts = 0
    for i, row in enumerate(games.itertuples(index=False)):
        gid = int(row.game_id)
        p_pbp = os.path.join(PBP_DIR, f"{gid}.json")
        p_sh = os.path.join(SHIFT_DIR, f"{gid}.json")
        pbp = load_json(p_pbp)
        if not pbp or pbp.get("gameState") not in ("OFF", "FINAL"):
            pbp, _ok = bsd.fetch(f"{bsd.BASE_URL}/gamecenter/{gid}/play-by-play")
            time.sleep(SLEEP)
            if pbp:
                with open(p_pbp, "w") as f:
                    json.dump(pbp, f)
                fetched += 1
        if not pbp or pbp.get("gameState") not in ("OFF", "FINAL"):
            not_final += 1
            continue
        if gid not in shot_ids:
            new_ev.extend(bsd.extract_events(row._asdict(), pbp))

        sj = load_json(p_sh)
        if n_shifts(sj) < MIN_SHIFTS and not (sj and sj.get("_api_empty")):
            data = bsh.fetch_shifts(gid, sess)
            time.sleep(SLEEP)
            if data is not None and len(data) >= MIN_SHIFTS:
                sj = {"data": data, "total": len(data)}
            elif int(row.season) == live:
                # the NHL API leaves some shift charts empty; rebuild from the
                # HTML TV/TH reports (live season only — completed seasons'
                # derived outputs are frozen and never rebuilt)
                status, _ = rp.repair_one(str(gid))
                time.sleep(SLEEP)
                if status == "ok":
                    sj = load_json(p_sh)
                    repaired += 1
            if n_shifts(sj) >= MIN_SHIFTS:
                with open(p_sh, "w") as f:
                    json.dump(sj, f)
            elif int(row.season) != live:
                # remember a completed-season game is genuinely empty at the
                # API so later runs don't refetch it every day
                with open(p_sh, "w") as f:
                    json.dump({"data": [], "total": 0, "_api_empty": True}, f)
        if gid not in shift_ids:
            if n_shifts(sj) >= MIN_SHIFTS:
                new_sh.extend(bsh.parse_shifts(gid, sj["data"]))
            else:
                no_shifts += 1
        if (i + 1) % 1000 == 0:
            print(f"[sync]   {i + 1:,}/{len(games):,} games checked")

    for path, cols, rows in ((SHOTS_CSV, bsd.SHOT_COLS, new_ev),
                             (SHIFTS_CSV, bsh.SHIFT_COLS, new_sh)):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        header = not os.path.exists(path) or os.path.getsize(path) == 0
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            if header:
                w.writeheader()
            w.writerows(rows)
    print(f"[sync] fetched {fetched:,} PBP, repaired {repaired} shift charts from "
          f"HTML; appended {len(new_ev):,} shot events "
          f"({len({e['game_id'] for e in new_ev}):,} games) and {len(new_sh):,} "
          f"shifts; {not_final} not final, {no_shifts} still without shifts")

    add_new_players(games[games.season == live].game_id)
    refresh_standings(live, sess)
    return 0


def add_new_players(live_gids):
    pp = pd.read_csv(POS_CSV)
    have = set(pp.player_id)
    new = {}
    for gid in live_gids:
        d = load_json(os.path.join(PBP_DIR, f"{gid}.json")) or {}
        for r in d.get("rosterSpots", []):
            pid = r["playerId"]
            if pid in have or pid in new:
                continue
            pc = r.get("positionCode")
            new[pid] = {"player_id": pid,
                        "player_name": f'{r["firstName"]["default"]} {r["lastName"]["default"]}',
                        "position": pc,
                        "pos_group": "G" if pc == "G" else "D" if pc == "D" else "F",
                        "pos_source": "pbp_rosterSpots_2022plus"}
    if new:
        with open(POS_CSV, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=list(pp.columns)).writerows(new.values())
    print(f"[sync] {len(new)} new players added to player_positions.csv")


def refresh_standings(live, sess):
    r = sess.get("https://api-web.nhle.com/v1/standings/now", timeout=20)
    r.raise_for_status()
    rows = [{"season": live, "team": t["teamAbbrev"]["default"],
             "gp": t["gamesPlayed"], "points": t["points"],
             "points_pct": round(t["pointPctg"], 4), "wins": t["wins"],
             "reg_wins": t.get("regulationWins", t["wins"]),
             "goal_diff": t["goalDifferential"]}
            for t in r.json().get("standings", [])]
    if len(rows) < 32:
        print(f"[sync] standings: only {len(rows)} teams returned, left unchanged")
        return
    s = pd.read_csv(STANDINGS_CSV)
    s = pd.concat([s[s.season != live], pd.DataFrame(rows)], ignore_index=True)
    s.to_csv(STANDINGS_CSV, index=False)
    print(f"[sync] standings refreshed for {live} ({len(rows)} teams)")


if __name__ == "__main__":
    sys.exit(main())
