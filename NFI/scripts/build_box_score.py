#!/usr/bin/env python3
"""Skater box-score season totals for the live season.

Until 2026-12-16 this pulled the NHL Stats REST reports
(api.nhle.com/stats/rest/en/skater/*). The NHL now answers every season query
there with HTTP 400 "Unsupported request (SEASON)", so the live season is built
from two sources that are still served:

  api-web club-stats (per club, summed for traded players)
      GP, G, A, Pts, shots, PIM, +/-, PPG, SHG, GWG, TOI/GP
  Data/box_pbp_by_game/{season}.parquet (play-by-play, build_box_pbp_per_game.py)
      hits, blocks, takeaways, giveaways, penalties taken / drawn, PP and SH
      assists, faceoffs, shootout

On the last good NHL pull (546 games) the play-by-play totals matched the NHL's
own to within 0.2% for every column used here (goals, takeaways, majors: exact).

Completed seasons are kept exactly as they are in the existing file.
misconductPenalties has no live source and is left blank (the app doesn't use it).

Fails (writing nothing) if any club can't be fetched, so a partial pull can
never replace good data.

Output: Data/box_score_skaters.csv
"""
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ.get("HOCKEYROI_ROOT", "/Users/ashgarg/Documents/HockeyROI"))
OUT = ROOT / "Data" / "box_score_skaters.csv"
GAME_IDS = ROOT / "Data" / "game_ids.csv"
PBP_DIR = ROOT / "Data" / "box_pbp_by_game"
API = "https://api-web.nhle.com/v1"
HDRS = {"User-Agent": "Mozilla/5.0 (HockeyROI box-score pull)"}
GAME_TYPES = {"regular": 2, "playoff": 3}


def get(url, tries=4):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HDRS),
                                        timeout=25) as r:
                return json.load(r)
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(1.5 * (i + 1))


def club_rows(clubs, season, gt_id):
    def one(club):
        d = get(f"{API}/club-stats/{club}/{season}/{gt_id}")
        return [{
            "player_id": int(s["playerId"]),
            "player_name": f"{s['firstName']['default']} {s['lastName']['default']}",
            "position": s.get("positionCode"), "team": club,
            "GP": s["gamesPlayed"], "goals": s["goals"], "assists": s["assists"],
            "points": s["points"], "shots": s["shots"],
            "ppGoals": s["powerPlayGoals"], "shGoals": s["shorthandedGoals"],
            "penaltyMinutes": s["penaltyMinutes"], "plusMinus": s["plusMinus"],
            "gameWinningGoals": s["gameWinningGoals"],
            "_toi": (s.get("avgTimeOnIcePerGame") or 0) * s["gamesPlayed"],
        } for s in d.get("skaters", [])]
    with ThreadPoolExecutor(6) as ex:
        return [r for rows in ex.map(one, clubs) for r in rows]


def shoots_map(clubs):
    out = {}
    with ThreadPoolExecutor(6) as ex:
        for d in ex.map(lambda c: get(f"{API}/roster/{c}/current"), clubs):
            for grp in ("forwards", "defensemen"):
                out.update({int(p["id"]): p.get("shootsCatches") for p in d.get(grp, [])})
    return out


def build(season, gt_name, clubs, prev, shoots):
    """One (season, game_type) table in the output file's columns."""
    rows = club_rows(clubs, season, GAME_TYPES[gt_name])
    if not rows:
        return pd.DataFrame()
    c = pd.DataFrame(rows)
    sums = ["GP", "goals", "assists", "points", "shots", "ppGoals", "shGoals",
            "penaltyMinutes", "plusMinus", "gameWinningGoals", "_toi"]
    d = c.groupby("player_id")[sums].sum()
    d[["player_name", "position"]] = c.groupby("player_id")[["player_name", "position"]].first()

    # "OLD,NEW" for traded players: keep the known order, append new clubs
    was = prev.set_index("player_id")["team"].to_dict() if len(prev) else {}

    def teams(pid, clubs_now):
        old = [t for t in str(was.get(pid, "")).split(",") if t in clubs_now]
        return ",".join(old + [t for t in clubs_now if t not in old])
    d["team"] = [teams(pid, list(g)) for pid, g in c.groupby("player_id")["team"]]
    old_sh = prev.set_index("player_id")["shoots"].to_dict() if len(prev) else {}
    d["shoots"] = [shoots.get(p) or old_sh.get(p) for p in d.index]

    b = pd.read_parquet(PBP_DIR / f"{season}.parquet")
    b = (b[b["game_type"] == gt_name].groupby("player_id").sum(numeric_only=True)
         .reindex(d.index).fillna(0))
    for col, src in {"hits": "Hits", "blockedShots": "Blocks", "takeaways": "TK",
                     "giveaways": "GV", "minorPenalties": "MinPen",
                     "majorPenalties": "MajPen", "penaltiesDrawn": "PenDrawn",
                     "faceoffs_won": "FOW", "faceoffs_lost": "FOL",
                     "shootoutGoals": "SOG_SO", "shootoutShots": "SOA"}.items():
        d[col] = b[src]
    d["ppPoints"] = d["ppGoals"] + b["PPA"]
    d["shPoints"] = d["shGoals"] + b["SHA"]
    d["evGoals"] = d["goals"] - d["ppGoals"] - d["shGoals"]
    d["evPoints"] = d["points"] - d["ppPoints"] - d["shPoints"]
    d["totalFaceoffs"] = d["faceoffs_won"] + d["faceoffs_lost"]
    d["toi_per_game_sec"] = (d["_toi"] / d["GP"].where(d["GP"] > 0)).round(4)
    for col, num, den in (("shootingPct", "goals", "shots"),
                          ("faceoffWinPct", "faceoffs_won", "totalFaceoffs"),
                          ("shootoutShootingPct", "shootoutGoals", "shootoutShots")):
        d[col] = (d[num] / d[den].where(d[den] > 0)).round(5)
    d["season"], d["game_type"] = int(season), gt_name
    return d.drop(columns="_toi").reset_index()


def main() -> int:
    games = pd.read_csv(GAME_IDS)
    live = int(games["season"].max())
    clubs = sorted(games.loc[games["season"] == live, "home_abbrev"].unique())
    old = pd.read_csv(OUT)
    old["season"] = old["season"].astype(int)
    prev_live = old[old["season"] == live]
    shoots = shoots_map(clubs)
    frames = [old[old["season"] != live]]
    for gt in GAME_TYPES:
        prev = prev_live[prev_live["game_type"] == gt]
        new = build(live, gt, clubs, prev, shoots)
        if new.empty and gt == "regular":
            print(f"no {live} skater rows returned; keeping the existing file")
            return 2
        if new.empty:
            continue
        if gt == "regular" and new["GP"].sum() < prev["GP"].sum():
            print(f"{live} games went backwards ({new['GP'].sum()} < {prev['GP'].sum()}); "
                  "keeping the existing file")
            return 2
        frames.append(new.reindex(columns=old.columns))
        print(f"{live} {gt}: {len(new)} skaters, {int(new['GP'].sum()):,} player-games, "
              f"{int(new['goals'].sum()):,} goals")
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(OUT, index=False)
    print(f"wrote {OUT}: {len(out):,} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
