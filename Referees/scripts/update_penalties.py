#!/usr/bin/env python3
"""Add new games to Referees/output/all_teams_penalties_3seasons.csv (app: Referees tab).

Fetches only finished regular-season games (2023-24 on) that the file lacks or whose
referees were not posted when it was last pulled. Completed rows are left as they are.
Exits 1 without saving if the feed looks broken (nothing could be fetched, or new games
came back without any referee names). Runs daily in CI (NFI/scripts/ci_run_pipeline.py).
Run from anywhere:  python Referees/scripts/update_penalties.py
"""
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import requests

ROOT = os.environ.get("HOCKEYROI_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "Referees", "output", "all_teams_penalties_3seasons.csv")
API = "https://api-web.nhle.com/v1/gamecenter"
OLD_IDS = {"53": "ARI", "59": "UTA", "68": "UTA"}      # team ids the first pull did not map

SAME_REF = {"Jordan Samuels Thomas": "Jordan Samuels-Thomas"}   # feed spelling -> the one used here


def get(url):
    for i in range(4):
        try:
            r = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
            if r.status_code == 200:
                return r.json()
        except requests.RequestException:
            pass
        time.sleep(1 + i)
    return None


def game(g):
    """(game_id, rows); rows is None when the game is not final, "failed" when not fetched."""
    gid, d = int(g.game_id), get(f"{API}/{int(g.game_id)}/play-by-play")
    if not d:
        return gid, "failed"
    if d.get("gameState") not in ("OFF", "FINAL"):
        return gid, None
    rail = get(f"{API}/{gid}/right-rail")
    if rail is None:
        return gid, "failed"
    # the name sits under "fullName" since early 2026, directly on the official before that
    refs = [(o.get("fullName") or o).get("default", "").strip()
            for o in rail.get("gameInfo", {}).get("referees", [])]
    home, away = d["homeTeam"], d["awayTeam"]
    rows = []
    for p in d.get("plays", []):
        if p.get("typeCode") != 509:
            continue
        x = p.get("details", {})
        t = x.get("eventOwnerTeamId")
        side = "home" if t == home["id"] else "away" if t == away["id"] else ""
        mine, opp = (home, away) if side == "home" else (away, home)
        rows.append({"game_id": gid, "season": int(g.season), "date": d.get("gameDate") or g.game_date,
                     "home_team": home["abbrev"], "away_team": away["abbrev"],
                     "penalized_team": mine["abbrev"] if side else "", "opponent": opp["abbrev"] if side else "",
                     "home_or_away": side, "referee": ", ".join(x for x in refs if x) or "Unknown",
                     "penalty_type": str(x.get("descKey", "")).replace("-", " ").replace("_", " ").title(),
                     "duration_minutes": x.get("duration", 0),
                     "period": p.get("periodDescriptor", {}).get("number")})
    return gid, rows


def main():
    df = pd.read_csv(OUT); cols = list(df.columns)
    df["penalized_team"] = df.penalized_team.astype(str).replace(OLD_IDS)
    for side, other in (("home", "away"), ("away", "home")):
        m = df.home_or_away.isna() & (df.penalized_team == df[f"{side}_team"])
        df.loc[m, "opponent"] = df.loc[m, f"{other}_team"]; df.loc[m, "home_or_away"] = side
    have = set(df.game_id[df.referee != "Unknown"])
    g = pd.read_csv(os.path.join(ROOT, "Data", "game_ids.csv"))
    g = g[(g.game_type == "regular") & (g.season >= 20232024) & ~g.game_id.isin(have)
          & (g.game_date <= pd.Timestamp.now().strftime("%Y-%m-%d"))]
    with ThreadPoolExecutor(6) as ex:
        res = dict(ex.map(game, g.itertuples()))
    failed = sorted(k for k, v in res.items() if v == "failed")
    done = {k: v for k, v in res.items() if v and v != "failed"}
    new = pd.DataFrame([r for v in done.values() for r in v], columns=cols)
    nameless = new[new.referee == "Unknown"].game_id.nunique()
    if (failed and len(failed) == len(res)) or (done and nameless == len(done)):
        print(f"feed looks broken, nothing saved: {len(failed)} of {len(res)} games not fetched, "
              f"{nameless} of {len(done)} new games without referee names")
        return 1
    df = pd.concat([df[~df.game_id.isin(done)], new], ignore_index=True)
    df["referee"] = df.referee.replace(SAME_REF, regex=True)
    df.sort_values("game_id", kind="stable")[cols].to_csv(OUT, index=False)
    print(f"asked {len(g)}, added/refreshed {len(done)} games, {len(new)} penalties; "
          f"not final: {sum(v is None for v in res.values())}; failed (retried next run): {failed}; "
          f"still no referee: {nameless}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
