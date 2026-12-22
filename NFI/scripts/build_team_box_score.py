#!/usr/bin/env python3
"""Team box score + special teams for the live season, summed from game sheets.

The NHL Stats REST team reports this used to pull now answer HTTP 400
"Unsupported request (SEASON)", so the live season is summed game by game from:

  api-web gamecenter/{id}/right-rail  the NHL's official team game stats:
      shots, PP goals / opportunities, hits, blocks, takeaways, giveaways, faceoffs
  Zones/raw/pbp/{id}.json             goals for/against (no shootout goals, like
      the NHL's team totals), empty-net and short-handed goals
  api-web standings                   W / L / OTL / points

Game sheets are cached in GoalTracking/raw/_team_game_stats/ (gitignored, and
inside a folder the daily job already carries between runs), so a run fetches
only new games. Completed seasons are kept exactly as they are in the file.
ppTimeOnIcePerGame has no live source and is left blank (not used by the app).

Output: Data/team_box_score.csv
"""
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from build_box_pbp_per_game import _strength
from build_box_score import API, GAME_IDS, ROOT, get

OUT = ROOT / "Data" / "team_box_score.csv"
PBP_DIR = ROOT / "Zones" / "raw" / "pbp"
CACHE = ROOT / "GoalTracking" / "raw" / "_team_game_stats"
GAME_TYPES = {"02": "regular", "03": "playoff"}
SIMPLE = {"sog": "shots", "hits": "hits", "blockedShots": "blockedShots",
          "takeaways": "takeaways", "giveaways": "giveaways"}


def game_sheet(gid):
    fp = CACHE / f"{gid}.json"
    if fp.exists():
        return json.loads(fp.read_text())
    stats = get(f"{API}/gamecenter/{gid}/right-rail").get("teamGameStats")
    if not stats:
        raise RuntimeError(f"no team game stats for {gid}")
    fp.write_text(json.dumps(stats))
    return stats


def game_rows(gid):
    """[(team, {stat: value}), ...] for one game; None if it isn't final."""
    fp = PBP_DIR / f"{gid}.json"
    if not fp.exists():
        return None
    pbp = json.loads(fp.read_text())
    if pbp.get("gameState") not in ("OFF", "FINAL"):
        return None
    side = {"away": defaultdict(int), "home": defaultdict(int)}
    for s in game_sheet(gid):
        for k, o in (("away", "home"), ("home", "away")):
            v, cat = s[f"{k}Value"], s["category"]
            if cat in SIMPLE:
                side[k][SIMPLE[cat]] += int(v)
                if cat == "sog":
                    side[o]["_sa"] += int(v)
            elif cat == "powerPlay":
                g, n = (int(x) for x in str(v).split("/"))
                side[k]["powerPlayGoalsFor"] += g
                side[k]["ppOpportunities"] += n
                side[o]["ppGoalsAgainst"] += g
                side[o]["timesShorthanded"] += n
            elif cat == "faceoffWins":
                w, n = (int(x) for x in str(v).split("/"))
                side[k]["_fow"] += w
                side[k]["_fo"] += n
    home_id = pbp["homeTeam"]["id"]
    for p in pbp.get("plays", []):
        if (p.get("typeDescKey") != "goal"
                or (p.get("periodDescriptor") or {}).get("periodType") == "SO"):
            continue
        own_home = p["details"]["eventOwnerTeamId"] == home_id
        k, o = ("home", "away") if own_home else ("away", "home")
        side[k]["goalsFor"] += 1
        side[o]["goalsAgainst"] += 1
        code = str(p.get("situationCode") or "").zfill(4)
        if code[0 if own_home else 3] == "0":          # opponent's goalie is out
            side[k]["emptyNetGoals"] += 1
        st = _strength(code, own_home)
        if st and st[0] < st[1]:
            side[k]["shGoalsFor"] += 1
            side[o]["shGoalsAgainst"] += 1
    for k in side:
        side[k]["gamesPlayed"] = 1
    return [(pbp[f"{k}Team"]["abbrev"], side[k]) for k in side]


def build(game_ids):
    """{game_type: per-team table} over the given games."""
    CACHE.mkdir(parents=True, exist_ok=True)
    acc = {gt: defaultdict(lambda: defaultdict(int)) for gt in GAME_TYPES.values()}
    with ThreadPoolExecutor(8) as ex:
        for gid, rows in zip(game_ids, ex.map(game_rows, game_ids)):
            for team, d in rows or []:
                t = acc[GAME_TYPES[str(gid)[4:6]]][team]
                for c, v in d.items():
                    t[c] += v
    out = {}
    for gt, teams in acc.items():
        if not teams:
            continue
        d = pd.DataFrame.from_dict(teams, orient="index").fillna(0).astype(int)
        d["powerPlayPct"] = (d.powerPlayGoalsFor / d.ppOpportunities).round(6)
        d["penaltyKillPct"] = (1 - d.ppGoalsAgainst / d.timesShorthanded).round(6)
        d["faceoffWinPct"] = (d._fow / d._fo).round(6)
        d["shotsForPerGame"] = (d.shots / d.gamesPlayed).round(5)
        d["shotsAgainstPerGame"] = (d._sa / d.gamesPlayed).round(5)
        d["ppNetGoals"] = d.powerPlayGoalsFor - d.shGoalsAgainst
        d["pkNetGoals"] = d.shGoalsFor - d.ppGoalsAgainst
        d["game_type"] = gt
        out[gt] = d.rename_axis("team").reset_index()
    return out


def main() -> int:
    games = pd.read_csv(GAME_IDS)
    live = int(games["season"].max())
    # game_ids.csv lists the full schedule; unplayed games have no final PBP
    gids = sorted(games.loc[games["season"] == live, "game_id"].astype(int))
    tabs = build([g for g in gids if str(g)[4:6] in GAME_TYPES])
    if "regular" not in tabs:
        print(f"no finished {live} games found; keeping the existing file")
        return 2
    st = {t["teamAbbrev"]["default"]: t for t in get(f"{API}/standings/now")["standings"]}
    reg = tabs["regular"]
    for c in ("points", "wins", "losses", "otLosses"):
        reg[c] = [st.get(t, {}).get(c) for t in reg["team"]]
    old = pd.read_csv(OUT)
    frames = [old[old["season"].astype(int) != live]]
    for d in tabs.values():
        d["season"] = live
        frames.append(d.sort_values("team").reindex(columns=old.columns))
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(OUT, index=False)
    print(f"wrote {OUT}: {live} regular season {len(reg)} teams, "
          f"{int(reg.gamesPlayed.sum() / 2)} games")
    return 0


if __name__ == "__main__":
    sys.exit(main())
