"""compute_zone_start_per_season.py
------------------------------------
5v5 zone starts per player-season, on NHL.com's definition.

Every 5v5 faceoff (situationCode 1551) counts for every skater on the ice when
the puck drops, whether or not it began their shift:

  OZ Start% = OZ faceoffs / (OZ + DZ faceoffs)     50 = even
  DZ Start% = 100 - OZ Start%
  NZ FO%    = NZ faceoffs / all faceoffs           (context; not in NHL's stat)

This reproduces the OZ% column of NHL.com's skater "Percentages" report: 50
players checked for 2025-26, all within 0.1 points. Until 2026-12 the file held
only faceoffs that began a shift, as a share of all three zones, where an even
split was about 33% and could not be compared with other sites.

No minimum-sample floor: every player-season with a faceoff gets a row. Season
totals count REGULAR-SEASON games only; the per-game file also covers playoffs.

Reads:  Zones/raw/pbp/{gid}.json, Zones/raw/shifts/{gid}.json, Data/game_ids.csv
Writes: Zones/output/zone_start_per_season.csv, Zones/output/zone_start_per_game.csv
"""
from __future__ import annotations
import csv, json, os, time
from collections import defaultdict

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
ZONES_DIR   = os.path.dirname(SCRIPTS_DIR)          # .../HockeyROI/Zones
PROJECT     = os.path.dirname(ZONES_DIR)            # .../HockeyROI
SHIFTS_DIR  = os.path.join(ZONES_DIR, "raw", "shifts")
PBP_DIR     = os.path.join(ZONES_DIR, "raw", "pbp")
GAME_IDS    = os.path.join(PROJECT, "Data", "game_ids.csv")
OUT_DIR     = os.path.join(ZONES_DIR, "output")

SEASONS_POOL       = {"20222023", "20232024", "20242025", "20252026", "20262027"}
SITCODE_5V5        = "1551"
BLUE_LINE_X        = 25


def hms(s): mm, ss = s.split(":"); return int(mm) * 60 + int(ss)
def abs_t(period, t): return (period - 1) * 1200 + t


def skater_shifts(shift_json, pbp):
    """[(start, end, player_id, side)] in absolute game seconds, goalies removed."""
    side_of = {pbp["homeTeam"]["id"]: "H", pbp["awayTeam"]["id"]: "A"}
    goalies = {p["playerId"] for p in pbp.get("rosterSpots", []) if p["positionCode"] == "G"}
    out = []
    for s in shift_json["data"]:
        if s.get("typeCode") != 517 or not s.get("duration"): continue
        side = side_of.get(s["teamId"])
        if side is None or s["playerId"] in goalies: continue
        start = abs_t(s["period"], hms(s["startTime"]))
        end   = abs_t(s["period"], hms(s["endTime"]))
        if end > start:
            out.append((start, end, s["playerId"], side))
    return out


def faceoffs_5v5(pbp):
    """[(abs time, zone from the home team's view: O / D / N)]."""
    out = []
    for p in pbp.get("plays", []):
        if p.get("typeDescKey") != "faceoff" or p.get("situationCode") != SITCODE_5V5: continue
        x = (p.get("details") or {}).get("xCoord")
        h_def = p.get("homeTeamDefendingSide")
        if x is None or h_def is None or "timeInPeriod" not in p: continue
        x_h = -x if h_def == "right" else x
        zone = "O" if x_h > BLUE_LINE_X else "D" if x_h < -BLUE_LINE_X else "N"
        out.append((abs_t(p["periodDescriptor"]["number"], hms(p["timeInPeriod"])), zone))
    return out


FLIP = {"O": "D", "D": "O", "N": "N"}


def shares(o, d, n):
    """OZ Start%, DZ Start%, NZ FO% (None where undefined)."""
    return (o / (o + d) * 100 if o + d else None,
            d / (o + d) * 100 if o + d else None,
            n / (o + d + n) * 100 if o + d + n else None)


def rnd(v, k):
    return None if v is None else round(v, k)


def main():
    with open(GAME_IDS) as f:
        all_games = [r for r in csv.DictReader(f) if r["season"] in SEASONS_POOL]
    print(f"[zone-per-season] {len(all_games)} games in scope")

    player_meta = {}
    season_n = defaultdict(lambda: {"gp": 0, "team": "", "O": 0, "D": 0, "N": 0})   # (season, pid)
    game_n = defaultdict(lambda: {"O": 0, "D": 0, "N": 0})                          # (season, pid, gid)

    t0 = time.time()
    n_processed = n_missing = 0
    for gi, g in enumerate(all_games, 1):
        gid, season = g["game_id"], g["season"]
        spath = os.path.join(SHIFTS_DIR, f"{gid}.json")
        ppath = os.path.join(PBP_DIR, f"{gid}.json")
        if not (os.path.exists(spath) and os.path.exists(ppath)):
            n_missing += 1
            continue
        try:
            pbp = json.load(open(ppath))
            sj  = json.load(open(spath))
        except Exception as e:
            print(f"  skip {gid}: {e}"); continue
        for p in pbp.get("rosterSpots", []):
            player_meta.setdefault(p["playerId"], {
                "name": f"{p['firstName']['default']} {p['lastName']['default']}",
                "position": p["positionCode"],
            })
        shifts = skater_shifts(sj, pbp)
        if not shifts: continue
        abbrev = {"H": pbp["homeTeam"]["abbrev"], "A": pbp["awayTeam"]["abbrev"]}

        # season totals: regular season only (game_id digits 5-6 == "02"), like
        # every other season stat
        is_regular = str(gid)[4:6] == "02"
        if is_regular:
            for pid, side in {(s[2], s[3]) for s in shifts}:
                c = season_n[(season, pid)]
                c["gp"] += 1
                c["team"] = abbrev[side]

        for t, zone_home in faceoffs_5v5(pbp):
            for pid, side in {(p, sd) for a, b, p, sd in shifts if a <= t < b}:
                z = zone_home if side == "H" else FLIP[zone_home]
                game_n[(season, pid, gid)][z] += 1
                if is_regular:
                    season_n[(season, pid)][z] += 1

        n_processed += 1
        if gi % 1000 == 0:
            print(f"  {gi}/{len(all_games)} games  ({time.time()-t0:.1f}s)")
    print(f"[zone-per-season] processed {n_processed} games, {n_missing} missing raw files")

    out_path = os.path.join(OUT_DIR, "zone_start_per_season.csv")
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["player_id", "player_name", "position", "team", "season", "games_played",
                    "oz_faceoffs", "dz_faceoffs", "nz_faceoffs",
                    "OZ Start%", "DZ Start%", "NZ FO%"])
        for (season, pid), c in season_n.items():
            m = player_meta.get(pid, {})
            w.writerow([pid, m.get("name", ""), m.get("position", ""), c["team"], season, c["gp"],
                        c["O"], c["D"], c["N"],
                        *(rnd(v, 2) for v in shares(c["O"], c["D"], c["N"]))])
    print(f"[zone-per-season] wrote {out_path} ({len(season_n)} player-season rows)")

    pg_path = os.path.join(OUT_DIR, "zone_start_per_game.csv")   # player game log
    with open(pg_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["season", "player_id", "game_id", "OZ Start%", "DZ Start%", "NZ FO%"])
        for (season, pid, gid), c in game_n.items():
            w.writerow([season, pid, gid, *(rnd(v, 1) for v in shares(c["O"], c["D"], c["N"]))])
    print(f"[zone-per-season] wrote {pg_path} ({len(game_n)} player-game rows)")


if __name__ == "__main__":
    main()
