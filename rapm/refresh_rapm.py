"""refresh_rapm.py -- refit every dashboard RAPM on a rolling three-season window.

Window = the two most recent completed seasons + the live one. Fits NFI RAPM, cG RAPM,
ITI and xG RAPM (own xG) with the study code in Zones/2026-09 (imported, never modified),
200 game-bootstrap intervals, and writes the published exports:

  rapm/output/player_rapm_5v5.csv        one row per skater: NFI RAPM, ITI, cG RAPM, xG RAPM
  rapm/output/player_xg_ctx_by_season.csv  one row per (player, season): context-adjusted xG
                                         Quality Game counts + Elite / Mid / Easy xG share

Context-adjusted xG (the per-game / per-matchup partner of xG RAPM). A one-player ridge
estimate cannot be made for a single game, so each player's on-ice xG is divided by what the
RAPM model expects from everyone ELSE on the ice, the score, home ice and zone start, then
scaled to league average:   adj xGF = xGF x league rate x seconds / expected xGF without him.
Same for xGA. It is not shrunk, so read it like the raw number it sits under.

Local job (needs the raw play-by-play cache), about monthly:
  /opt/homebrew/bin/python3.14 rapm/refresh_rapm.py --raw /path/to/HockeyROI --work /tmp/rapm
"""
import argparse, importlib.util, json, os, sys, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(HERE)
WINDOW = ["20242025", "20252026", "20262027"]           # published window
OLD_WINDOW = ["20222023", "20232024", "20242025"]       # context model for 2022-23 / 2023-24 only
LABEL = "2024-25 to 2026-27"
CTX_SEASONS = {"old": ["20222023", "20232024"], "new": WINDOW}
LIVE = "20262027"
H = [f"h{i}" for i in range(5)]; A = [f"a{i}" for i in range(5)]
FEN = ["shot-on-goal", "missed-shot", "goal"]
MIN_TOI, MIN_ATT = 480, 5                               # Quality Games per-game floor


def load_study(raw, work, seasons):
    """Import the study modules with their paths pointed at `work` and the committed data."""
    study = os.path.join(raw, "Zones", "2026-09")
    sys.dont_write_bytecode = True
    for m in ("common", "targets", "build_stints", "build_matrix", "fit_rapm"):
        sys.modules.pop(m, None)
    p = os.path.join(study, "rapm")
    if p not in sys.path: sys.path.insert(0, p)
    import common as C
    C.SEASONS = seasons; C.HERE = work; C.PBP_DIR = os.path.join(work, "..", "pbp")
    C.SHOT_DIR = os.path.join(REPO, "Data", "shot_events_by_season")
    C.CCG_EVENTS_DIR = os.path.join(REPO, "Data", "ccg_events_by_season")
    C.STINTS_PQ = os.path.join(work, "stints.parquet"); C.EVENTS_PQ = os.path.join(work, "events.parquet")
    C.LOG_DIR = os.path.join(work, "logs"); os.makedirs(C.LOG_DIR, exist_ok=True)
    import targets, build_stints, build_matrix, fit_rapm
    build_matrix.MAT_DIR = fit_rapm.MAT_DIR = os.path.join(work, "matrix")

    def xg(stints, events):
        e = targets._fen(events)
        return targets._count(e, np.ones(len(e), bool), e.xg.fillna(0).to_numpy())
    targets.TARGETS["xg"] = (xg, 3600.0, "per60")
    return study, C, targets, build_stints, build_matrix, fit_rapm


def mod(path, name):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s)
    sys.modules[name] = m; s.loader.exec_module(m); return m


def pbp_cache(raw, dst, gids):
    """dst/{gid}.json -> the project cache when that game is final there, else a fresh copy."""
    import requests
    os.makedirs(dst, exist_ok=True)

    def one(g):
        out = os.path.join(dst, f"{g}.json"); src = os.path.join(raw, "Zones", "raw", "pbp", f"{g}.json")
        if os.path.exists(out): return 0
        try:
            if os.stat(src).st_blocks and json.load(open(src)).get("gameState") in ("OFF", "FINAL"):
                os.symlink(src, out); return 0
        except Exception: pass
        for _ in range(4):
            try:
                d = requests.get(f"https://api-web.nhle.com/v1/gamecenter/{g}/play-by-play", timeout=20,
                                 headers={"User-Agent": "Mozilla/5.0"}).json()
                assert d["gameState"] in ("OFF", "FINAL")
                json.dump(d, open(out, "w")); return 1
            except Exception: time.sleep(2)
        raise RuntimeError(f"no final play-by-play for {g}")
    with ThreadPoolExecutor(6) as ex:
        return sum(ex.map(one, gids))


def build(raw, work, seasons):
    study, C, T, BS, BM, FR = load_study(raw, work, seasons)
    ev = pd.concat([pd.read_parquet(os.path.join(C.SHOT_DIR, f"{s}.parquet")) for s in seasons])
    ev = ev[(ev.game_type == "regular") & ev.event_type.isin(BS.CORSI)].dropna(subset=["period", "time_secs"]).copy()
    ev["t"] = (ev.period.astype(int) - 1) * 1200 + ev.time_secs.astype(int)
    xg = pd.read_csv(os.path.join(REPO, "xG", "output", "shot_xg_per_event.csv")).drop_duplicates(["game_id", "event_id"])
    ev = ev.merge(xg, on=["game_id", "event_id"], how="left")
    sh = pd.concat([pd.read_parquet(os.path.join(REPO, "Data", "shift_data_by_season", f"{s}.parquet")) for s in seasons])
    sg = dict(tuple(sh.groupby("game_id"))); eg = dict(tuple(ev.groupby("game_id")))
    print("pbp fetched:", pbp_cache(raw, C.PBP_DIR, sorted(eg)), flush=True)
    mm = lambda x: f"{int(x) // 60}:{int(x) % 60:02d}"
    st, evs, bad, sid = [], [], [], 0
    for g in sorted(eg):
        d = json.load(open(os.path.join(C.PBP_DIR, f"{g}.json")))
        ab = {d[k]["abbrev"]: d[k]["id"] for k in ("homeTeam", "awayTeam")}
        rows = [] if g not in sg else BS.game_stints(int(g), str(eg[g].season.iloc[0]), d, [
            dict(period=int(r.period), startTime=mm(r.abs_start_secs - (int(r.period) - 1) * 1200),
                 endTime=mm(r.abs_end_secs - (int(r.period) - 1) * 1200), playerId=r.player_id,
                 teamId=ab.get(r.team_abbrev)) for r in sg[g].itertuples()])
        if not rows: bad.append(int(g)); continue
        s = pd.DataFrame(rows).sort_values("start").reset_index(drop=True)
        s["stint_id"] = np.arange(sid, sid + len(s)); sid += len(s); st.append(s)
        e = eg[g].copy(); i = BS.assign(e.t.to_numpy(), s.start.to_numpy(), s.end.to_numpy(), "B")
        e["stint_B"] = np.where(i >= 0, s.stint_id.to_numpy()[np.clip(i, 0, None)], -1); evs.append(e)
    st = pd.concat(st, ignore_index=True); st["duration"] = st.end - st.start; st.to_parquet(C.STINTS_PQ, index=False)
    keep = ["game_id", "season", "event_id", "t", "situation_code", "event_type", "shooting_team_id", "home_team_id",
            "away_team_id", "shooter_player_id", "x_coord_norm", "y_coord_norm", "is_goal", "stint_B", "xg"]
    pd.concat(evs, ignore_index=True)[keep].to_parquet(C.EVENTS_PQ, index=False)
    print(f"games {st.game_id.nunique()} (no 5v5 shifts: {bad}), stints {len(st):,}", flush=True)
    BM.main(); return study, C, FR


def fit(FR, targets, boot):
    argv, sys.argv = sys.argv, ["fit_rapm", "--targets", targets, "--boot", str(boot)]
    try: FR.main()
    finally: sys.argv = argv


def fit_iti(study, work, boot, workers):
    Z = mod(os.path.join(study, "rapm", "tzi_allstints", "tzi_allstints.py"), "tzi_allstints")
    os.makedirs(os.path.join(work, "tzi_allstints"), exist_ok=True)
    Z.zone_time_faceoff_only().to_parquet(os.path.join(work, "tzi_allstints", "stint_zone_time_faceoff_only.parquet"), index=False)
    I = mod(os.path.join(study, "iti", "fit_iti.py"), "fit_iti"); I.RAPM = work
    argv, sys.argv = sys.argv, ["fit_iti", "--boot", str(boot), "--workers", str(workers), "--out", os.path.join(work, "iti")]
    try: I.main()
    finally: sys.argv = argv


def collinearity(st, names):
    dur = st.duration.to_numpy(float)
    own = pd.concat([pd.Series(dur, index=st[c].to_numpy()) for c in H + A]).groupby(level=0).sum(); pr = []
    for side in (H, A):
        for i in range(5):
            for j in range(5):
                if i != j: pr.append(pd.DataFrame({"p": st[side[i]].to_numpy(), "q": st[side[j]].to_numpy(), "d": dur}))
    t = pd.concat(pr).groupby(["p", "q"]).d.sum().reset_index().sort_values("d").drop_duplicates("p", keep="last").set_index("p")
    o = pd.DataFrame({"share_with_top_linemate": t.d / own.reindex(t.index)}); o["top_linemate"] = t.q.map(names)
    o["collinearity_flag"] = (o.share_with_top_linemate >= 0.65) & (own.reindex(t.index) >= 500 * 60)
    return o.rename_axis("player_id").reset_index()


def league_rate(C):
    st = pd.read_parquet(C.STINTS_PQ); e = pd.read_parquet(C.EVENTS_PQ); e = e[e.event_type.isin(FEN) & (e.stint_B >= 0)]
    return e.xg.sum() / (2 * st.duration.sum()) * 3600


def export(C, work):
    sys.path.insert(0, HERE); import build_rapm_exports as BE
    pl = pd.read_csv(os.path.join(work, "matrix", "players.csv")); n = len(pl); L = league_rate(C)
    st = pd.read_parquet(C.STINTS_PQ)
    base = pd.read_csv(os.path.join(work, "xg", "player_rapm_all.csv"))[["player_id", "name", "position", "toi_5v5_min"]]
    base["position"] = np.where(base.position == "D", "D", "F"); base["seasons"] = LABEL
    BE.STUDY = work; df = base.merge(BE._team_by_5v5_min(), on="player_id", how="left")
    fam = {k: BE._rapm_family(os.path.join(work, f), k, pl) for f, k in (("doorstep", "nfi_rapm"), ("cg", "cg_rapm"), ("xg", "xg_rapm"))}
    iti = pd.read_csv(os.path.join(work, "iti", "player_iti_all.csv")).drop(
        columns=["anchor", "source", "unit", "name", "position", "toi_5v5_min", "seasons"], errors="ignore")
    pct = lambda a, s: 100 * (L + a) / (2 * L + a - s)
    be = np.load(os.path.join(work, "xg", "beta.npy")); B = np.load(os.path.join(work, "xg", "boot_betas.npy"))
    M = pct(B[:, 1:n + 1], -B[:, n + 1:2 * n + 1]); lo, hi = np.percentile(M, [2.5, 97.5], axis=0)
    xp = pd.DataFrame({"player_id": pl.player_id, "xg_rapm_pct": pct(be[1:n + 1], -be[n + 1:2 * n + 1]).round(2),
                       "xg_rapm_pct_lo": lo.round(2), "xg_rapm_pct_hi": hi.round(2), "xg_rapm_pct_clears_zero": (lo > 50) | (hi < 50)})
    for f in (fam["nfi_rapm"], iti, fam["cg_rapm"], fam["xg_rapm"], xp, collinearity(st, pl.set_index("player_id").name)):
        df = df.merge(f, on="player_id", how="left", validate="1:1")
    df["xg_league_rate"] = round(L, 4); df = df.sort_values("nfi_rapm", ascending=False)
    df.to_csv(os.path.join(HERE, "output", "player_rapm_5v5.csv"), index=False)
    print(f"export {len(df)} skaters, league xG/60 {L:.3f}, flagged {int(df.collinearity_flag.sum())}", flush=True)


def context_games(C, work, seasons, tier):
    """Per (player, game, matchup tier): seconds, on-ice xG for/against, and the xG the RAPM
    model expects from everyone else on the ice plus score / home / zone start."""
    pl = pd.read_csv(os.path.join(work, "matrix", "players.csv")); n = len(pl)
    b = np.load(os.path.join(work, "xg", "beta.npy")); off, de, c = b[1:n + 1], b[n + 1:2 * n + 1], b[2 * n + 1:]
    st = pd.read_parquet(C.STINTS_PQ).reset_index(drop=True); ix = pd.Series(np.arange(n), index=pl.player_id)
    hm, am = (ix.loc[st[k].to_numpy().ravel()].to_numpy().reshape(-1, 5) for k in (H, A))
    zi = {"OZ": c[0], "DZ": c[1], "NZ": c[2], "OTF": 0.0}; za = {"OZ": c[1], "DZ": c[0], "NZ": c[2], "OTF": 0.0}
    sc = {-2: c[3], -1: c[4], 0: 0.0, 1: c[5], 2: c[6]}; sd = st.score_diff_home
    rh = b[0] + off[hm].sum(1) + de[am].sum(1) + st.start_type_home.map(zi).to_numpy() + sd.map(sc).to_numpy() + c[7]
    ra = b[0] + off[am].sum(1) + de[hm].sum(1) + st.start_type_home.map(za).to_numpy() + (-sd).map(sc).to_numpy()
    e = pd.read_parquet(C.EVENTS_PQ); e = e[e.event_type.isin(FEN) & (e.stint_B >= 0)]; hs = (e.shooting_team_id == e.home_team_id).to_numpy()
    xh, xa = (np.bincount(e.stint_B[m], weights=e.xg[m].fillna(0), minlength=len(st)) for m in (hs, ~hs))
    assert (st.stint_id.to_numpy() == np.arange(len(st))).all()
    keep = st.season.astype(str).isin(seasons).to_numpy(); se = st.season.astype(str).to_numpy(); dur = st.duration.to_numpy(float)

    def cls(cols):
        lab = np.column_stack([[tier.get((int(p), s), "M") for p, s in zip(st[k], se)] for k in cols])
        el, po = (lab == "E").any(1), (lab == "P").any(1)
        return np.where(el & ~po, "elite", np.where(po & ~el, "easy", "mid"))
    out = []
    for cols, idx, rf, rg, f, a, opp in ((H, hm, rh, ra, xh, xa, cls(A)), (A, am, ra, rh, xa, xh, cls(H))):
        for k in range(5):
            i = idx[:, k]
            out.append(pd.DataFrame({"player_id": st[cols[k]], "season": se, "game_id": st.game_id, "tier": opp, "sec": dur, "f": f, "a": a,
                                     "ef": dur * (rf - off[i]) / 3600, "ea": dur * (rg - de[i]) / 3600})[keep])
    return pd.concat(out).groupby(["player_id", "season", "game_id", "tier"], as_index=False).sum()


def context_table(G, L):
    """Season rows: adjusted Quality Game counts (same floor, same position-median rule as
    Quality_Games/scripts 02-03) and adjusted xG for/against by matchup difficulty."""
    def adj(d):
        d["af"] = d.f * d.L * d.sec / 3600 / d.ef; d["aa"] = d.a * d.L * d.sec / 3600 / d.ea; return d
    G["L"] = G.season.map(L); key = ["player_id", "season"]
    g = adj(G.groupby(key + ["game_id", "L"], as_index=False)[["sec", "f", "a", "ef", "ea"]].sum())
    q = pd.read_csv(os.path.join(REPO, "Quality_Games", "output", "per_player_game.csv"), dtype={"season": str})
    q = q[q.position.isin(["F", "D"])]
    m = q.merge(g, on=key + ["game_id"], how="left"); print("QG games without a context row:", int(m.sec.isna().sum()), "of", len(m))
    m = m[(m.TOI_on_sec >= MIN_TOI) & (m.attempts_for + m.attempts_ag >= MIN_ATT) & m.sec.notna()].copy()
    m["p"] = np.where(m.af + m.aa > 0, m.af / (m.af + m.aa), np.nan); m["f60"] = m.af / m.sec * 3600; m["a60"] = m.aa / m.sec * 3600
    med = m.groupby("position")[["p", "f60", "a60"]].median(); print(med.round(4).to_string())
    for c, o, hi in (("p", "ctx_QG", 1), ("f60", "ctx_QG_F", 1), ("a60", "ctx_QG_A", 0)):
        t = m.position.map(med[c]); m[o] = np.where(m[c].isna(), np.nan, (m[c] >= t) if hi else (m[c] <= t))
    s = m.groupby(key)[["ctx_QG", "ctx_QG_F", "ctx_QG_A"]].agg(["sum", "count"])
    s.columns = [f"{a}_{'count' if b == 'sum' else 'qual_GP'}" for a, b in s.columns]
    # denominators stay additive so the app pools seasons as ratio of sums
    t = adj(G.groupby(key + ["tier", "L"], as_index=False)[["sec", "f", "a", "ef", "ea"]].sum())
    w = t.pivot_table(index=key, columns="tier", values=["sec", "f", "a", "af", "aa"], aggfunc="sum").fillna(0)
    w.columns = [f"{b}_{a}" for a, b in w.columns]
    al = adj(G.groupby(key + ["L"], as_index=False)[["sec", "f", "a", "ef", "ea"]].sum()).set_index(key)[["sec", "f", "a", "af", "aa"]].add_prefix("all_")
    o = al.join(w).join(s).reset_index().sort_values(key)
    o.round(5).to_csv(os.path.join(HERE, "output", "player_xg_ctx_by_season.csv"), index=False); return o


def load_tiers(raw):
    t = pd.read_csv(os.path.join(raw, "Elites", "Output", "tiers.csv"), dtype={"season": str}); k = {"Elite": "E", "Poor": "P"}
    lab = np.where(t.season == LIVE, t.tier, t.tier_current)     # same rule as build_elite_context.py
    return {(int(p), s): k[l] for p, s, l in zip(t.player_id, t.season, lab) if l in k}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--raw", default=REPO); ap.add_argument("--work", required=True)
    ap.add_argument("--boot", type=int, default=200); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--stage", default="all", choices=["all", "fit", "iti", "old", "export"])
    a = ap.parse_args(); new, old = (os.path.join(a.work, k) for k in ("new", "old")); do = lambda s: a.stage in ("all", s)
    for p in (new, old): os.makedirs(p, exist_ok=True)
    if do("old"):
        _, C, FR = build(a.raw, old, OLD_WINDOW); fit(FR, "xg", 0)
    if do("fit"):
        _, C, FR = build(a.raw, new, WINDOW); fit(FR, "xg,doorstep,cg", a.boot)
    if do("iti"):
        study, *_ = load_study(a.raw, new, WINDOW); fit_iti(study, new, a.boot, a.workers)
    if do("export"):
        tier = load_tiers(a.raw); parts, L = [], {}
        for k, w, se in (("old", old, OLD_WINDOW), ("new", new, WINDOW)):
            C = load_study(a.raw, w, se)[1]; L.update({s: league_rate(C) for s in CTX_SEASONS[k]})
            parts.append(context_games(C, w, CTX_SEASONS[k], tier))
        export(C, new); context_table(pd.concat(parts), L)


if __name__ == "__main__":
    main()
