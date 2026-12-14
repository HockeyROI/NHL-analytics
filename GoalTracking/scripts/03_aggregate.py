"""
03_aggregate.py — season-level goal-tracking tables for the Streamlit app.

Reads  Data/goal_tracking_by_season/goals_<season>.parquet, passes_<season>.parquet
Writes Data/goal_tracking_by_season/agg_players.csv   (player, season, game_type)
       Data/goal_tracking_by_season/agg_goalies.csv   (goalie, season, game_type)
       Data/goal_tracking_by_season/agg_teams.csv     (team, season, game_type, for/against)

Empty-net goals are excluded everywhere. All stats are raw counts.
No player floors (the app's sliders handle display floors).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "Data" / "goal_tracking_by_season"

CONTESTED_FT = 5.0     # nearest defender within this at release = scored "with a defender on him"
OPEN_FT = 10.0         # nearest defender this far or more at release = wide open
# All Goal Anatomy stats are RAW COUNTS (plus average feet of space); no percentages.


def _load(prefix: str) -> pd.DataFrame:
    fs = sorted(p for p in D.glob(f"{prefix}_*.parquet")
                if p.stem.split("_")[-1].isdigit())          # exact names only (no " 2" copies)
    return pd.concat([pd.read_parquet(p) for p in fs], ignore_index=True) if fs else pd.DataFrame()


def _ids(s: pd.Series, col: str) -> pd.DataFrame:
    """explode a comma-joined id column into one row per (goal, player)"""
    x = s[col].fillna("").astype(str).str.split(",").explode()
    x = x[x != ""]
    out = s.loc[x.index].copy()
    out["player_id"] = x.astype("int64").values
    return out


def main() -> None:
    g = _load("goals")
    p = _load("passes")
    if g.empty:
        print("no goals parquet yet"); return
    keys = ["season", "game_type"]
    g["tip"] = g.shot_type.isin(["tip-in", "deflected"])
    g["contested"] = g.def_dist_shot_ft <= CONTESTED_FT
    g["wide_open"] = g.def_dist_shot_ft >= OPEN_FT
    ne = g[g.strength != "EN"].copy()

    if not p.empty:
        fp = p[p.pass_rank == 1][["game_id", "event_id", "cross_slot"]].rename(
            columns={"cross_slot": "final_cross_slot"})
        ne = ne.merge(fp, on=["game_id", "event_id"], how="left")
    ne["final_cross_slot"] = ne.get("final_cross_slot", False).fillna(False).astype(bool)
    # clean look: none of the "hard" ingredients and shot from outside home plate
    ne["clean_look"] = ~(ne.screened | ne.rush | ne.rebound | ne.final_cross_slot
                         | ne.tip | ne.home_plate)

    # ------------------------------------------------------------- scorers --
    sc = ne.groupby(["scorer_id"] + keys).agg(
        name=("scorer", "first"), team=("team", "last"),
        goals=("event_id", "size"),
        contested_goals=("contested", "sum"), wide_open_goals=("wide_open", "sum"),
        avg_space_ft=("def_dist_shot_ft", "mean"),
        rush_goals=("rush", "sum"), one_timer_goals=("one_timer", "sum"),
        screened_goals=("screened", "sum"), rebound_goals=("rebound", "sum"), tip_goals=("tip", "sum"),
    ).reset_index().rename(columns={"scorer_id": "player_id"})

    # --------------------------------------------------------- playmakers --
    pm = pd.DataFrame(columns=["player_id"] + keys)
    if not p.empty:
        gk = ne[["game_id", "event_id", "game_type", "a1_id", "a2_id"]]
        pp = p.merge(gk, on=["game_id", "event_id"], how="inner")  # drops EN goals
        # one row per (goal, passer): that passer's LAST pass in the chain
        pp = pp.sort_values("pass_rank").drop_duplicates(["game_id", "event_id", "passer_id"])
        pp = pp[pp.passer_id != pp.scorer_id]
        pp["slot"] = pp.groupby(["game_id", "event_id"]).cumcount() + 1   # 1 = newest passer
        pp["official"] = (pp.passer_id == pp.a1_id) | (pp.passer_id == pp.a2_id)
        pp["assist34"] = (pp.slot >= 3) & pp.impact          # 3rd/4th pass that moved the play
        pp["low_impact_official"] = pp.official & ~pp.impact
        pm = pp.groupby(["passer_id"] + keys).agg(
            name_p=("passer", "first"),
            tracked_passes_to_goals=("event_id", "size"),
            impact_passes=("impact", "sum"),
            assists_3rd_4th=("assist34", "sum"),
            low_impact_official_assists=("low_impact_official", "sum"),
            cross_slot_passes=("cross_slot", "sum"), zone_entry_passes=("zone_entry", "sum"),
        ).reset_index().rename(columns={"passer_id": "player_id"})

    # ---------------------------------------------- HD presence (attack) --
    hd = _ids(ne, "hd_att_ids").groupby(["player_id"] + keys).agg(
        hd_presence=("event_id", "size")).reset_index()

    # ------------------------------------------- defending (goals against) --
    def _def(col, out):
        d = ne.dropna(subset=[col])
        d = d.assign(player_id=d[col].astype("int64"))
        return d.groupby(["player_id"] + keys).agg(**{out: ("event_id", "size")}).reset_index()
    dfn = _def("guard_id", "man_scored") \
        .merge(_def("pass_def_id", "pass_allowed"), on=["player_id"] + keys, how="outer") \
        .merge(_def("nearest_def_id", "closest_at_release"), on=["player_id"] + keys, how="outer")

    # names for defenders who never scored/passed: from any roster-ish column
    nm = pd.concat([
        g[["scorer_id", "scorer"]].set_axis(["player_id", "nm"], axis=1),
        g[["nearest_def_id", "nearest_def"]].set_axis(["player_id", "nm"], axis=1),
        g[["guard_id", "guard"]].set_axis(["player_id", "nm"], axis=1),
        p[["passer_id", "passer"]].set_axis(["player_id", "nm"], axis=1) if not p.empty else None,
        p[["receiver_id", "receiver"]].set_axis(["player_id", "nm"], axis=1) if not p.empty else None,
    ]).dropna().drop_duplicates("player_id")
    nm["player_id"] = nm.player_id.astype("int64")

    players = sc.merge(pm, on=["player_id"] + keys, how="outer") \
                .merge(hd, on=["player_id"] + keys, how="outer") \
                .merge(dfn, on=["player_id"] + keys, how="outer")
    players["player_id"] = players.player_id.astype("int64")
    players["name"] = players.name.fillna(players.pop("name_p"))
    players["name"] = players.name.fillna(players.player_id.map(dict(zip(nm.player_id, nm.nm))))
    # team for every player-season: the team they last appeared for in any role
    roles = [ne[["scorer_id", "season", "game_type", "game_id", "team"]].set_axis(
                 ["player_id", "season", "game_type", "game_id", "tm"], axis=1)]
    for col, side in (("guard_id", "opp"), ("pass_def_id", "opp"), ("nearest_def_id", "opp")):
        roles.append(ne[[col, "season", "game_type", "game_id", side]].set_axis(
                     ["player_id", "season", "game_type", "game_id", "tm"], axis=1))
    roles.append(_ids(ne, "hd_att_ids")[["player_id", "season", "game_type", "game_id", "team"]]
                 .rename(columns={"team": "tm"}))
    if not p.empty:
        roles.append(pp[["passer_id", "season", "game_type", "game_id", "scorer_id"]]
                     .merge(ne[["game_id", "scorer_id", "team"]].drop_duplicates(["game_id", "scorer_id"]),
                            on=["game_id", "scorer_id"])
                     .drop(columns="scorer_id").set_axis(["player_id", "season", "game_type", "game_id", "tm"], axis=1))
    rt = pd.concat(roles).dropna(subset=["player_id"])
    rt["player_id"] = rt.player_id.astype("int64")
    rt = rt.sort_values("game_id").drop_duplicates(["player_id", "season", "game_type"], keep="last")
    players = players.merge(rt[["player_id", "season", "game_type", "tm"]], on=["player_id"] + keys, how="left")
    players["team"] = players.pop("tm").fillna(players["team"])
    cnt = [c for c in players.columns if c not in ("player_id", "season", "game_type", "name",
                                                    "team", "avg_space_ft")]
    players[cnt] = players[cnt].fillna(0).astype(int)
    players.to_csv(D / "agg_players.csv", index=False)

    # ------------------------------------------------------------- goalies --
    gl = ne.dropna(subset=["goalie_id"]).groupby(["goalie_id"] + keys).agg(
        name=("goalie", "first"), team=("opp", "last"), goals_against=("event_id", "size"),
        screened_ga=("screened", "sum"), rush_ga=("rush", "sum"), one_timer_ga=("one_timer", "sum"),
        cross_slot_ga=("final_cross_slot", "sum"), rebound_ga=("rebound", "sum"), tip_ga=("tip", "sum"),
        wide_open_ga=("wide_open", "sum"), clean_look_ga=("clean_look", "sum"),
    ).reset_index()
    gl.to_csv(D / "agg_goalies.csv", index=False)

    # --------------------------------------------------------------- teams --
    def _team(side_col, label):
        t = ne.groupby([side_col] + keys).agg(
            goals=("event_id", "size"), rush=("rush", "sum"), one_timer=("one_timer", "sum"),
            screened=("screened", "sum"), rebound=("rebound", "sum"), cross_slot=("final_cross_slot", "sum"),
            contested=("contested", "sum"), wide_open=("wide_open", "sum"), tips=("tip", "sum"),
            avg_space_ft=("def_dist_shot_ft", "mean"),
        ).reset_index().rename(columns={side_col: "team"})
        t["side"] = label
        return t
    teams = pd.concat([_team("team", "for"), _team("opp", "against")], ignore_index=True)
    teams.to_csv(D / "agg_teams.csv", index=False)

    print(f"players={len(players)} goalies={len(gl)} team-rows={len(teams)}")


if __name__ == "__main__":
    main()
