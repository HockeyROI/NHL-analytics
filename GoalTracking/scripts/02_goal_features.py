"""
02_goal_features.py — turn cached goal-tracking sprites into per-goal and
per-pass features.

Reads  GoalTracking/raw/<season>/<gameId>.json.gz   (from 01_fetch_goal_sprites.py)
Writes Data/goal_tracking_by_season/goals_<season>.parquet   one row per goal
       Data/goal_tracking_by_season/passes_<season>.parquet  one row per pass in
                                                             the goal's possession chain

Coordinates are converted to feet, centred at centre ice, and flipped so the
scoring team always attacks the net at X = +89 (goal line), Y = 0.

Method (all thresholds are module constants below):
  * Goal frame   = first frame the puck crosses the goal line inside the posts.
  * Possession   = nearest player within POSS_R ft of the puck; runs of the same
                   possessor become "touches". A 1-frame touch only counts if the
                   puck changes direction/speed there (else it's a fly-by).
  * Shot         = scorer's last touch before the goal frame.
  * Chain        = walk touches backward from the shot. A defender touch shorter
                   than POSS_CHANGE_FR frames is a deflection (chain continues);
                   longer = turnover (chain stops). Clip start also stops it.
  * Passes       = consecutive chain touches by different teammates.
  * Tracked assists T1..Tn = distinct passers, newest first (T1/T2 should match
                   the official A1/A2; T3+ are the "deep" assists).
  * Rush         = scoring team carried/passed the puck over the offensive blue
                   line <= RUSH_SEC before the shot.
  * Traffic      = players (excl. shooter and goalie) within LANE_W ft of the
                   puck->net line, between the puck and the net, at release.
  * Pressure     = nearest defending skater to the shooter at release.
  * Space created= that distance at release minus at the shooter's reception.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "GoalTracking" / "raw"
SHOTS = ROOT / "Data" / "shot_events_by_season"
OUT = ROOT / "Data" / "goal_tracking_by_season"

FPS = 10
NET_X, POST_Y = 89.0, 3.0
BLUE_X = 25.0
POSS_R = 5.0              # ft, puck within this of a player = possession candidate
FLYBY_TURN_DEG = 25.0     # 1-frame touch needs this much direction change...
FLYBY_SPEED_CHG = 0.35    # ...or this relative speed change
POSS_CHANGE_FR = 8        # defender control >= 0.8 s = turnover (tuned vs official A1/A2)
TIP_R = 7.0               # ft, scorer this close to the puck near the goal = tip/deflection touch
TIP_FR = 8                # ...within the last 0.8 s before the goal frame
RUSH_SEC = 4.0
LANE_W = 3.0
PRESSURE_R = 6.0
ONE_TIMER_FR = 1          # shooter on the puck <= 0.1 s after a pass (tips excluded)
SLOT_X = 54.0             # cross-slot pass must cross Y=0 below the circle tops
GUARD_FR = 15             # "his man": defender nearest the scorer most often over the last 1.5 s
GUARD_MAX_FT = 15.0       # ...and on average within this distance (else nobody was on him)


# --------------------------------------------------------------------------- #
# Location value (goal probability by spot) — used to score pass "danger gain"
# --------------------------------------------------------------------------- #
def _loc_feats(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    dist = np.hypot(NET_X - x, y)
    ang = np.degrees(np.arctan2(np.abs(y), np.maximum(NET_X - x, 0.1)))
    behind = (x > NET_X).astype(float)
    return np.column_stack([dist, np.log1p(dist), ang, dist * ang / 100, behind])


def fit_location_model() -> LogisticRegression:
    frames = []
    for p in sorted(SHOTS.glob("20*.parquet")):
        if " " in p.name:
            continue
        d = pd.read_parquet(p, columns=["event_type", "x_coord_norm", "y_coord_norm",
                                        "is_goal", "goalie_id", "period_type"])
        d = d[d.event_type.isin(["shot-on-goal", "missed-shot", "goal"])
              & d.goalie_id.notna() & (d.period_type != "SO")
              & d.x_coord_norm.notna()]
        frames.append(d)
    d = pd.concat(frames)
    m = LogisticRegression(max_iter=2000)
    m.fit(_loc_feats(d.x_coord_norm, d.y_coord_norm), d.is_goal.astype(int))
    return m


# --------------------------------------------------------------------------- #
def _strength(sit: str, scoring_is_home: bool) -> str:
    if not sit or len(sit) != 4:
        return "unknown"
    ag, a_sk, h_sk, hg = (int(c) for c in sit)
    own_sk, opp_sk = (h_sk, a_sk) if scoring_is_home else (a_sk, h_sk)
    opp_g = ag if scoring_is_home else hg
    if opp_g == 0:
        return "EN"
    if own_sk == opp_sk:
        return f"{own_sk}v{opp_sk}" if own_sk != 5 else "5v5"
    return "PP" if own_sk > opp_sk else "SH"


def _seg_dist(px, py, ax, ay, bx, by):
    """Perpendicular distance from P to line A->B and projection t (0=A,1=B)."""
    vx, vy = bx - ax, by - ay
    L2 = vx * vx + vy * vy or 1e-9
    t = ((px - ax) * vx + (py - ay) * vy) / L2
    cx, cy = ax + t * vx, ay + t * vy
    return np.hypot(px - cx, py - cy), t


def _in_home_plate(x, y) -> bool:
    if x < SLOT_X or x > NET_X:
        return False
    if x <= 69:
        return abs(y) <= 22
    return abs(y) <= POST_Y + (NET_X - x) * (22 - POST_Y) / (NET_X - 69)


def analyse_goal(g: dict, sp: dict, rec: dict, pos_of: dict, name_of: dict, loc_model):
    det = g.get("details", {})
    scorer = det.get("scoringPlayerId")
    a1, a2 = det.get("assist1PlayerId"), det.get("assist2PlayerId")
    att_tid = det.get("eventOwnerTeamId")
    home_id = rec["home"]["id"]
    def_tid = rec["away"]["id"] if att_tid == home_id else home_id
    def_goalie = det.get("goalieInNetId")

    fr = pd.DataFrame(sp["frames"], columns=["f", "oid", "pid", "tid", "x", "y"])
    fr["X"] = fr.x / 12 - 100
    fr["Y"] = fr.y / 12 - 42.5
    puck = fr[fr.oid == 1].drop_duplicates("f").set_index("f").sort_index()
    pl = fr[(fr.oid != 1) & fr.pid.notna()].copy()
    if len(puck) < 20 or pl.empty:
        return None, []

    # ---- attack direction + goal frame --------------------------------------
    # Direction from PBP: the scoring team attacks the side the OTHER team defends.
    side = g.get("homeTeamDefendingSide")
    s_pbp = None
    if side in ("left", "right"):
        home_attacks_right = side == "left"
        att_right = home_attacks_right if att_tid == home_id else not home_attacks_right
        s_pbp = 1 if att_right else -1

    def _crossings(s):
        X, Y = s * puck.X, s * puck.Y
        prevX = X.shift()
        ok = (X >= NET_X - 0.5) & (X <= NET_X + 4) & (Y.abs() <= POST_Y + 1) & (prevX < NET_X)
        return list(puck.index[ok])

    best = None
    for s in ([s_pbp] if s_pbp else []) + [1, -1]:
        c = _crossings(s)
        if c:
            best = (s, int(c[0]), "cross" if s == s_pbp or s_pbp is None else "cross_flipped")
            break
    if best is None:
        s = s_pbp or 1
        win = puck[puck.index <= puck.index.min() + 110]
        dd = np.hypot(NET_X - s * win.X, s * win.Y)
        best = (s, int(dd.idxmin()), "nearest")
    s, gframe, gmethod = best
    puck = puck.assign(X=s * puck.X, Y=s * puck.Y)
    pl["X"], pl["Y"] = s * pl.X, s * pl.Y
    pl["pid"] = pl.pid.astype("int64")
    pl["pos"] = pl.pid.map(pos_of)

    # ---- per-frame possession ----------------------------------------------
    pv = puck[["X", "Y"]]
    vel = pv.diff() * FPS
    speed = np.hypot(vel.X, vel.Y)
    heading = np.degrees(np.arctan2(vel.Y, vel.X))
    frames = [f for f in puck.index if f <= gframe]
    pl_by_f = {f: d for f, d in pl[pl.f <= gframe].groupby("f")}
    poss = []
    for f in frames:
        d = pl_by_f.get(f)
        if d is None:
            poss.append(None); continue
        dist = np.hypot(d.X.values - pv.at[f, "X"], d.Y.values - pv.at[f, "Y"])
        i = int(np.argmin(dist))
        poss.append((int(d.pid.values[i]), int(d.tid.values[i])) if dist[i] <= POSS_R else None)

    # runs (allow 1-frame None gaps inside a run)
    runs = []
    for f, p in zip(frames, poss):
        if p is None:
            continue
        if runs and runs[-1]["pid"] == p[0] and f - runs[-1]["end"] <= 2:
            runs[-1]["end"] = f; runs[-1]["n"] += 1
        else:
            runs.append({"pid": p[0], "tid": p[1], "start": f, "end": f, "n": 1})

    def _real_touch(r):
        if r["n"] > 1:
            return True
        f = r["start"]
        try:
            h0, h1 = heading.at[f], heading.at[f + 1]
            s0, s1 = speed.at[f], speed.at[f + 1]
        except KeyError:
            return True
        if any(pd.isna(v) for v in (h0, h1, s0, s1)):
            return True
        turn = abs((h1 - h0 + 180) % 360 - 180)
        chg = abs(s1 - s0) / max(s0, 1e-6)
        return turn >= FLYBY_TURN_DEG or chg >= FLYBY_SPEED_CHG

    touches = [r for r in runs if _real_touch(r) or r["pid"] == scorer]

    # Tips / deflections: the scorer's touch is often 1 frame and a goalie or
    # defender is the nearest body. If the scorer was within TIP_R of the puck in
    # the last TIP_FR frames and has no later touch, insert that touch.
    last_sc = next((t for t in reversed(touches) if t["pid"] == scorer), None)
    sc = pl[(pl.pid == scorer) & (pl.f.between(gframe - TIP_FR, gframe))]
    if len(sc):
        j = sc.set_index("f")[["X", "Y"]].join(pv, rsuffix="_p", how="inner")
        if len(j):
            dd = np.hypot(j.X - j.X_p, j.Y - j.Y_p)
            fmin = int(dd.idxmin())
            if dd.min() <= TIP_R and (last_sc is None or last_sc["end"] < fmin - 1):
                tid_sc = int(sc.tid.iloc[0])
                touches = [t for t in touches if t["end"] < fmin]
                touches.append({"pid": scorer, "tid": tid_sc, "start": fmin, "end": fmin, "n": 1})

    # ---- shooter touch -------------------------------------------------------
    sh_idx = next((i for i in range(len(touches) - 1, -1, -1) if touches[i]["pid"] == scorer), None)
    shooter_found = sh_idx is not None
    if not shooter_found:
        sh_idx = next((i for i in range(len(touches) - 1, -1, -1) if touches[i]["tid"] == att_tid), None)
    if sh_idx is None:
        return None, []
    sht = touches[sh_idx]
    shot_f, recv_f = sht["end"], sht["start"]

    # ---- chain + passes -------------------------------------------------------
    chain = [sht]
    n_def_deflect = 0
    stop_reason = "clip_start"
    for t in reversed(touches[:sh_idx]):
        if t["tid"] != att_tid:
            if t["n"] >= POSS_CHANGE_FR:
                stop_reason = "turnover"; break
            n_def_deflect += 1; continue
        if t["pid"] == chain[-1]["pid"]:
            chain[-1] = {**chain[-1], "start": t["start"]}   # same player regathers
            continue
        chain.append(t)
    chain = chain[::-1]            # oldest -> shot

    def _pt(f):
        f = min(max(f, puck.index.min()), puck.index.max())
        r = puck.loc[f] if f in puck.index else puck.iloc[puck.index.get_indexer([f], method="nearest")[0]]
        return float(r.X), float(r.Y)

    def _nearest_def(f, ref_pid):
        d = pl_by_f.get(f)
        if d is None:
            return np.nan, None, 0
        me = d[d.pid == ref_pid]
        if me.empty:
            return np.nan, None, 0
        mx, my = me.X.values[0], me.Y.values[0]
        dd = d[(d.tid == def_tid) & (d.pos != "G")]
        if dd.empty:
            return np.nan, None, 0
        dist = np.hypot(dd.X.values - mx, dd.Y.values - my)
        i = int(np.argmin(dist))
        return float(dist[i]), int(dd.pid.values[i]), int((dist <= PRESSURE_R).sum())

    passes = []
    for a, b in zip(chain[:-1], chain[1:]):
        sx, sy = _pt(a["end"]); ex, ey = _pt(b["start"])
        dstart, dend = loc_model.predict_proba(_loc_feats([sx, ex], [sy, ey]))[:, 1]
        cross_slot = False
        if np.sign(sy) != np.sign(ey) and abs(sy) >= 2 and abs(ey) >= 2:
            xc = sx + (ex - sx) * (abs(sy) / (abs(sy) + abs(ey)))
            cross_slot = xc >= SLOT_X
        rsp, _, _ = _nearest_def(b["start"], b["pid"])
        pdd, pdid, _ = _nearest_def(a["end"], a["pid"])     # defender nearest the PASSER at release
        passes.append({
            "passer_id": a["pid"], "receiver_id": b["pid"],
            "release_frame": a["end"], "receive_frame": b["start"],
            "x0": sx, "y0": sy, "x1": ex, "y1": ey,
            "length_ft": float(math.hypot(ex - sx, ey - sy)),
            "lateral_ft": float(abs(ey - sy)),
            "cross_slot": bool(cross_slot),
            "zone_entry": bool(sx < BLUE_X <= ex),
            "breakout": bool(sx < -BLUE_X <= ex),
            "danger_start": float(dstart), "danger_end": float(dend),
            "danger_gain": float(dend - dstart),
            "receiver_space_ft": rsp,
            "passer_def_id": pdid, "passer_def_ft": pdd,
            "sec_before_goal": (gframe - b["start"]) / FPS,
        })
    for i, p in enumerate(passes[::-1], 1):
        p["pass_rank"] = i          # 1 = final pass to the shooter
    for p in passes:
        p["impact"] = bool(p["zone_entry"] or p["breakout"] or p["cross_slot"]
                           or p["danger_gain"] >= 0.02
                           or (p["x0"] >= BLUE_X and p["lateral_ft"] >= 20))

    # distinct passers newest-first = tracked assists
    tracked, seen = [], set()
    for p in sorted(passes, key=lambda q: q["pass_rank"]):
        if p["passer_id"] != scorer and p["passer_id"] not in seen:
            seen.add(p["passer_id"]); tracked.append(p)

    # ---- shot-moment features -------------------------------------------------
    px, py = _pt(shot_f)
    shot_dist = float(math.hypot(NET_X - px, py))
    shot_ang = float(math.degrees(math.atan2(abs(py), max(NET_X - px, 0.1))))
    dshot = pl_by_f.get(shot_f, pl.iloc[0:0])
    others = dshot[(dshot.pid != scorer) & ~((dshot.tid == def_tid) & (dshot.pos == "G"))]
    if len(others):
        perp, t = _seg_dist(others.X.values, others.Y.values, px, py, NET_X, 0.0)
        lane = (perp <= LANE_W) & (t > 0.12) & (t < 0.98)
        lane_att = int((lane & (others.tid.values == att_tid)).sum())
        lane_def = int((lane & (others.tid.values == def_tid)).sum())
        nf = np.hypot(NET_X - others.X.values, others.Y.values) <= 10
        nf_att = int((nf & (others.tid.values == att_tid)).sum())
        nf_def = int((nf & (others.tid.values == def_tid)).sum())
    else:
        lane_att = lane_def = nf_att = nf_def = 0

    d_shot, near_def, n_press = _nearest_def(shot_f, scorer)

    # "his man": the defender nearest the scorer in the most frames over the last
    # GUARD_FR frames before release (ties -> closer average), if close on average.
    guard_id, guard_ft = None, np.nan
    _gd = {}
    for f in range(max(shot_f - GUARD_FR, 0), shot_f + 1):
        dd, did, _ = _nearest_def(f, scorer)
        if did is not None:
            c, s = _gd.get(did, (0, 0.0)); _gd[did] = (c + 1, s + dd)
    if _gd:
        did, (c, s) = max(_gd.items(), key=lambda kv: (kv[1][0], -kv[1][1] / kv[1][0]))
        if s / c <= GUARD_MAX_FT:
            guard_id, guard_ft = int(did), float(s / c)

    # high-danger presence at release: attacking skaters (not the scorer) in the
    # home-plate area; defending skaters there too (for context)
    hd_att, hd_def = [], []
    for r_ in dshot.itertuples():
        if r_.pid == scorer or r_.pos == "G" or not _in_home_plate(r_.X, r_.Y):
            continue
        (hd_att if r_.tid == att_tid else hd_def).append(str(int(r_.pid)))
    d_recv, _, _ = _nearest_def(recv_f, scorer)

    # goalie
    gk = dshot[(dshot.tid == def_tid) & (dshot.pos == "G")]
    g_depth = g_off = g_move = np.nan
    if len(gk):
        gx, gy = gk.X.values[0], gk.Y.values[0]
        g_depth = float(NET_X - gx)
        g_off = float(_seg_dist(np.array([gx]), np.array([gy]), px, py, NET_X, 0.0)[0][0])
        gp = pl[(pl.pid == int(gk.pid.values[0])) & (pl.f.between(shot_f - 5, shot_f))].sort_values("f")
        if len(gp) >= 2:
            g_move = float(np.hypot(np.diff(gp.X), np.diff(gp.Y)).sum())

    # rush: last blue-line crossing into the OZ before the shot
    pre = puck[puck.index <= shot_f]
    inside = pre.X >= BLUE_X
    entry_f = None
    if len(inside) and inside.iloc[-1]:
        outs = pre.index[~inside]
        entry_f = int(pre.index[pre.index > outs[-1]][0]) if len(outs) else None
    sec_since_entry = (shot_f - entry_f) / FPS if entry_f is not None else np.nan
    def_goalside = np.nan
    if entry_f is not None and entry_f in pl_by_f:
        de = pl_by_f[entry_f]
        def_goalside = int(((de.tid == def_tid) & (de.pos != "G") & (de.X > puck.at[entry_f, "X"])).sum())

    last_pass = passes[-1] if passes else None
    is_tip = det.get("shotType") in ("tip-in", "deflected")
    one_timer = bool(last_pass and last_pass["receiver_id"] == scorer and sht["n"] <= ONE_TIMER_FR and not is_tip)
    shot_loc_danger = float(loc_model.predict_proba(_loc_feats([px], [py]))[0, 1])

    row = {
        "game_id": rec["game_id"], "season": rec["season"], "game_type": rec["game_type"],
        "event_id": g["eventId"], "period": g["periodDescriptor"]["number"],
        "period_type": g["periodDescriptor"].get("periodType"), "time_in_period": g.get("timeInPeriod"),
        "team_id": att_tid, "opp_team_id": def_tid,
        "team": rec["home"]["abbrev"] if att_tid == home_id else rec["away"]["abbrev"],
        "opp": rec["away"]["abbrev"] if att_tid == home_id else rec["home"]["abbrev"],
        "strength": _strength(g.get("situationCode", ""), att_tid == home_id),
        "shot_type": det.get("shotType"),
        "scorer_id": scorer, "scorer": name_of.get(scorer),
        "a1_id": a1, "a2_id": a2, "goalie_id": def_goalie, "goalie": name_of.get(def_goalie),
        "goal_frame": gframe, "goal_frame_method": gmethod, "shooter_found": shooter_found,
        "shot_frame": shot_f, "n_frames": int(puck.index.max() + 1),
        # shot
        "shot_x": px, "shot_y": py, "shot_dist_ft": shot_dist, "shot_angle": shot_ang,
        "shot_loc_danger": shot_loc_danger, "home_plate": _in_home_plate(px, py),
        "shooter_touch_sec": sht["n"] / FPS, "one_timer": one_timer,
        "quick_release": sht["n"] <= 5,
        # traffic
        "lane_att": lane_att, "lane_def": lane_def, "screened": (lane_att + lane_def) > 0,
        "netfront_att": nf_att, "netfront_def": nf_def,
        # pressure / space
        "def_dist_shot_ft": d_shot, "def_dist_recv_ft": d_recv,
        "space_created_ft": d_shot - d_recv if not (np.isnan(d_shot) or np.isnan(d_recv)) else np.nan,
        "n_def_within_6ft": n_press, "nearest_def_id": near_def, "nearest_def": name_of.get(near_def),
        "guard_id": guard_id, "guard": name_of.get(guard_id), "guard_avg_ft": guard_ft,
        "hd_att_ids": ",".join(hd_att), "hd_def_ids": ",".join(hd_def),
        "pass_def_id": (last_pass["passer_def_id"] if last_pass and last_pass["receiver_id"] == scorer else None),
        "pass_def_ft": (last_pass["passer_def_ft"] if last_pass and last_pass["receiver_id"] == scorer else np.nan),
        # goalie
        "goalie_depth_ft": g_depth, "goalie_off_line_ft": g_off, "goalie_move_last_half_s_ft": g_move,
        # rush
        "sec_since_oz_entry": sec_since_entry,
        "rush": bool(not np.isnan(sec_since_entry) and sec_since_entry <= RUSH_SEC),
        "def_goalside_at_entry": def_goalside,
        # chain
        "n_passes": len(passes), "chain_stop": stop_reason, "n_def_deflections": n_def_deflect,
        "chain_sec": (shot_f - chain[0]["start"]) / FPS,
    }
    for k in range(4):
        p = tracked[k] if k < len(tracked) else None
        row[f"t{k+1}_id"] = p["passer_id"] if p else None
        row[f"t{k+1}"] = name_of.get(p["passer_id"]) if p else None
        row[f"t{k+1}_impact"] = p["impact"] if p else None
        row[f"t{k+1}_danger_gain"] = p["danger_gain"] if p else None
    row["n_tracked_assists"] = len(tracked)

    key = {"game_id": rec["game_id"], "season": rec["season"], "event_id": g["eventId"],
           "team_id": att_tid, "scorer_id": scorer}
    passes = [{**key, **p, "passer": name_of.get(p["passer_id"]),
               "receiver": name_of.get(p["receiver_id"])} for p in passes]
    return row, passes


def _rebound_flags(season: int) -> set:
    p = SHOTS / f"{season}.parquet"
    if not p.exists():
        return set()
    d = pd.read_parquet(p, columns=["game_id", "event_id", "period", "time_secs",
                                    "event_type", "shooting_team_id"])
    d = d[d.event_type.isin(["shot-on-goal", "missed-shot", "goal"])].sort_values(
        ["game_id", "period", "time_secs"])
    prev_t = d.groupby(["game_id", "period", "shooting_team_id"]).time_secs.shift()
    reb = d[(d.event_type == "goal") & ((d.time_secs - prev_t) <= 3)]
    return set(zip(reb.game_id, reb.event_id))


def run_season(season: int, loc_model, incremental: bool = False) -> None:
    # exact "<gameId>.json.gz" only: iCloud sync-conflict copies ("X 2.json.gz") would double-count
    files = sorted(p for p in (RAW / str(season)).glob("*.json.gz") if p.name.split(".")[0].isdigit())
    old_g = old_p = None
    if incremental and (OUT / f"goals_{season}.parquet").exists():
        old_g = pd.read_parquet(OUT / f"goals_{season}.parquet")
        old_p = pd.read_parquet(OUT / f"passes_{season}.parquet")
        done = set(old_g.game_id.astype(int))
        files = [p for p in files if int(p.name.split(".")[0]) not in done]
    rows, passes, status = [], [], {}
    for fp in files:
        rec = None
        for attempt in range(4):          # Documents is iCloud-synced: reads can time out
            try:
                with gzip.open(fp) as fh:
                    rec = json.load(fh)
                break
            except (TimeoutError, OSError, EOFError, json.JSONDecodeError):
                import time; time.sleep(2 * (attempt + 1))
        if rec is None:
            status["unreadable_file"] = status.get("unreadable_file", 0) + 1
            continue
        pos_of = {r["playerId"]: r["pos"] for r in rec.get("roster", [])}
        name_of = {r["playerId"]: r["name"] for r in rec.get("roster", [])}
        for g in rec["goals"]:
            sp = rec["sprites"].get(str(g["eventId"]), {})
            if sp.get("status") != 200:
                status[sp.get("status")] = status.get(sp.get("status"), 0) + 1
                continue
            try:
                row, ps = analyse_goal(g, sp, rec, pos_of, name_of, loc_model)
            except Exception as e:  # keep going; count failures
                status["exception"] = status.get("exception", 0) + 1
                continue
            if row is None:
                status["unusable"] = status.get("unusable", 0) + 1
                continue
            status[200] = status.get(200, 0) + 1
            rows.append(row); passes.extend(ps)
    if not rows:
        print(season, "no goals", status); return
    gdf = pd.DataFrame(rows)
    if old_g is not None:      # incremental: keep games already processed, add the new ones
        gdf = pd.concat([old_g.drop(columns=["rebound"]), gdf], ignore_index=True)
        passes = old_p.to_dict("records") + passes
    reb = _rebound_flags(season)
    gdf["rebound"] = [(gi, ei) in reb for gi, ei in zip(gdf.game_id, gdf.event_id)]
    OUT.mkdir(parents=True, exist_ok=True)
    gdf.to_parquet(OUT / f"goals_{season}.parquet", index=False)
    pd.DataFrame(passes).to_parquet(OUT / f"passes_{season}.parquet", index=False)
    print(season, f"games={len(files)} goals={len(gdf)} passes={len(passes)}", status)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", nargs="*", type=int)
    ap.add_argument("--incremental", action="store_true",
                    help="only process games not already in goals_<season>.parquet (daily CI)")
    a = ap.parse_args()
    seasons = a.seasons or sorted(int(p.name) for p in RAW.iterdir() if p.is_dir())
    m = fit_location_model()
    for s in seasons:
        run_season(s, m, a.incremental)


if __name__ == "__main__":
    main()
