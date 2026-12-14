"""
04_export_frames.py — export EVERY tracked frame of every goal sequence:
all players + the puck, ~10 frames/second, for free exploration.

Reads  GoalTracking/raw/<season>/<gameId>.json.gz           (01_fetch_goal_sprites.py)
       Data/goal_tracking_by_season/goals_<season>.parquet  (02_goal_features.py: goal/shot frame)
Writes GoalTracking/frames/frames_<season>.parquet          one row per object per frame
       GoalTracking/frames/goals_index.parquet              one row per exported goal
       GoalTracking/frames/sample_50_goals.csv              Excel-friendly sample

Coordinates
  x_in, y_in   raw NHL values, inches from the rink corner (x 0..2400, y 0..1020)
  x_ft, y_ft   feet, centre ice = (0,0), as the arena sees it (x -100..100, y -42.5..42.5)
  x_att, y_att feet, flipped so the SCORING team attacks the net at x = +89 (goal line), y = 0
"""
from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "GoalTracking" / "raw"
FEAT = ROOT / "Data" / "goal_tracking_by_season"
OUT = ROOT / "GoalTracking" / "frames"
FPS = 10
POSS_R = 5.0

COLS = ["season", "game_id", "game_type", "event_id", "period", "time_in_period", "strength",
        "scoring_team", "defending_team", "frame", "t_sec", "t_rel_goal_sec",
        "is_goal_frame", "is_shot_frame", "is_puck", "player_id", "name", "team", "side",
        "position", "sweater", "x_in", "y_in", "x_ft", "y_ft", "x_att", "y_att",
        "dist_to_puck_ft", "nearest_to_puck", "possessor",
        "is_scorer", "is_a1", "is_a2", "is_goalie"]


def _read(fp: Path) -> dict | None:
    for i in range(5):                      # iCloud-optimized Documents: reads can time out
        try:
            with gzip.open(fp) as fh:
                return json.load(fh)
        except (TimeoutError, OSError, EOFError, json.JSONDecodeError):
            time.sleep(2 * (i + 1))
    return None


def game_frames(rec: dict, gmeta: pd.DataFrame) -> pd.DataFrame | None:
    roster = {r["playerId"]: r for r in rec.get("roster", [])}
    abbr = {rec["home"]["id"]: rec["home"]["abbrev"], rec["away"]["id"]: rec["away"]["abbrev"]}
    out = []
    for g in rec["goals"]:
        ev = g["eventId"]
        sp = rec["sprites"].get(str(ev), {})
        if sp.get("status") != 200 or ev not in gmeta.index:
            continue
        m = gmeta.loc[ev]
        det = g.get("details", {})
        fr = pd.DataFrame(sp["frames"], columns=["frame", "oid", "player_id", "team_id", "x_in", "y_in"])
        if fr.empty:
            continue
        fr["x_ft"] = fr.x_in / 12 - 100
        fr["y_ft"] = fr.y_in / 12 - 42.5
        # attack direction: sign that puts the puck at the attacking net on the goal frame
        pk = fr[fr.oid == 1].drop_duplicates("frame").set_index("frame")
        gf = int(m.goal_frame)
        if gf in pk.index:
            s = 1.0 if pk.at[gf, "x_ft"] >= 0 else -1.0
        else:
            s = 1.0 if pk.x_ft.iloc[(pk.index.to_series() - gf).abs().argmin()] >= 0 else -1.0
        fr["x_att"] = s * fr.x_ft
        fr["y_att"] = s * fr.y_ft

        fr["is_puck"] = fr.oid == 1
        px = fr.frame.map(pk.x_ft); py = fr.frame.map(pk.y_ft)
        fr["dist_to_puck_ft"] = np.where(fr.is_puck, 0.0, np.hypot(fr.x_ft - px, fr.y_ft - py))
        pl = ~fr.is_puck
        near = fr[pl].groupby("frame").dist_to_puck_ft.transform("min")
        fr["nearest_to_puck"] = False
        fr.loc[pl, "nearest_to_puck"] = fr.loc[pl, "dist_to_puck_ft"].values == near.values
        fr["possessor"] = fr.nearest_to_puck & (fr.dist_to_puck_ft <= POSS_R)

        pid = fr.player_id
        fr["name"] = pid.map(lambda p: roster.get(p, {}).get("name"))
        fr["position"] = pid.map(lambda p: roster.get(p, {}).get("pos"))
        fr["sweater"] = pid.map(lambda p: roster.get(p, {}).get("num"))
        fr["team"] = fr.team_id.map(abbr)
        att = det.get("eventOwnerTeamId")
        fr["side"] = np.where(fr.is_puck, "puck", np.where(fr.team_id == att, "att", "def"))
        fr["is_scorer"] = pid == det.get("scoringPlayerId")
        fr["is_a1"] = pid == det.get("assist1PlayerId")
        fr["is_a2"] = pid == det.get("assist2PlayerId")
        fr["is_goalie"] = fr.position == "G"

        fr["season"] = rec["season"]; fr["game_id"] = rec["game_id"]; fr["game_type"] = rec["game_type"]
        fr["event_id"] = ev
        fr["period"] = g["periodDescriptor"]["number"]; fr["time_in_period"] = g.get("timeInPeriod")
        fr["strength"] = m.strength; fr["scoring_team"] = m.team; fr["defending_team"] = m.opp
        fr["t_sec"] = fr.frame / FPS
        fr["t_rel_goal_sec"] = (fr.frame - gf) / FPS
        fr["is_goal_frame"] = fr.frame == gf
        fr["is_shot_frame"] = fr.frame == int(m.shot_frame)
        out.append(fr[COLS])
    return pd.concat(out, ignore_index=True) if out else None


def _arrow(df: pd.DataFrame) -> pa.Table:
    df = df.copy()
    for c in ("x_in", "y_in", "x_ft", "y_ft", "x_att", "y_att", "dist_to_puck_ft", "t_sec", "t_rel_goal_sec"):
        df[c] = df[c].astype("float32")
    for c in ("frame", "event_id", "period"):
        df[c] = df[c].astype("int16")
    df["player_id"] = df.player_id.astype("Int64")
    df["sweater"] = df.sweater.astype("Int16")
    return pa.Table.from_pandas(df, preserve_index=False)


def run_season(season: int, limit: int = 0) -> pd.DataFrame:
    gm = pd.read_parquet(FEAT / f"goals_{season}.parquet",
                         columns=["game_id", "event_id", "goal_frame", "shot_frame", "strength", "team",
                                  "opp", "scorer", "shot_type", "game_type", "period", "time_in_period"])
    by_game = {gid: d.set_index("event_id") for gid, d in gm.groupby("game_id")}
    # exact "<gameId>.json.gz" only: iCloud sync-conflict copies ("X 2.json.gz") would double-count
    files = sorted(p for p in (RAW / str(season)).glob("*.json.gz") if p.name.split(".")[0].isdigit())
    if limit:
        files = files[:limit]
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / f"frames_{season}.parquet"
    tmp = dest.with_suffix(".tmp")
    writer, rows, skipped, buf = None, 0, 0, []
    for i, fp in enumerate(files, 1):
        gid = int(fp.name.split(".")[0])
        if gid not in by_game:
            continue
        rec = _read(fp)
        if rec is None:
            skipped += 1; continue
        df = game_frames(rec, by_game[gid])
        if df is not None:
            buf.append(df)
        if len(buf) >= 100 or (i == len(files) and buf):
            t = _arrow(pd.concat(buf, ignore_index=True))
            if writer is None:
                writer = pq.ParquetWriter(tmp, t.schema, compression="zstd")
            writer.write_table(t.cast(writer.schema))
            rows += t.num_rows; buf = []
    if writer:
        writer.close(); tmp.rename(dest)
    print(f"{season}: {rows:,} rows from {len(files)} games (unreadable files: {skipped}) -> {dest.name}",
          flush=True)
    return gm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", nargs="*", type=int)
    ap.add_argument("--limit", type=int, default=0, help="debug: first N games per season")
    a = ap.parse_args()
    seasons = a.seasons or sorted(int(p.name.split("_")[1].split(".")[0])
                                  for p in FEAT.glob("goals_*.parquet") if " " not in p.name)
    idx = []
    for s in seasons:
        gm = run_season(s, a.limit)
        idx.append(gm.assign(season=s))
    if not a.limit:
        pd.concat(idx, ignore_index=True).to_parquet(OUT / "goals_index.parquet", index=False)
        # Excel-friendly sample: 50 goals from the latest season
        last = OUT / f"frames_{seasons[-1]}.parquet"
        f = pd.read_parquet(last)
        keys = f[["game_id", "event_id"]].drop_duplicates().head(50)
        f.merge(keys, on=["game_id", "event_id"]).to_csv(OUT / "sample_50_goals.csv", index=False)
        print("wrote goals_index.parquet + sample_50_goals.csv")


if __name__ == "__main__":
    main()
