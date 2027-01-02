"""Freeze completed seasons after a full pipeline run; print the files to commit.

The pipeline rebuilds every season, but completed seasons (everything before
the live one) are FROZEN byte-for-byte: a rebuild re-completes old snapshots
and reorders rows, and the published history must never drift. After the
pipeline has run, for every tracked file it changed:

  FREEZE  app-read multi-season files: committed completed-season lines kept
          verbatim + only the live season's rows from the rebuild appended.
  LIVE    files that only hold the live season (name has 20262027 / 2026-27 /
          a live-only scope) or are live-including by design: kept as rebuilt.
  WINDOW  NFI/output/team_zone.csv: keyed by `window`; only the live window
          is replaced.
  else    side-effect outputs (pooled baselines, completed-season scope files
          and parquets, article tables, intermediates): restored to HEAD.

Then it checks every FREEZE file: completed lines identical to HEAD and the
header unchanged, or exit 1 (nothing gets committed).

Prints one path per line (the files to `git add`) on stdout; logs to stderr.
Run from anywhere; HOCKEYROI_ROOT picks the checkout.
"""
import io
import os
import re
import subprocess
import sys

import pandas as pd

ROOT = os.environ.get("HOCKEYROI_ROOT", "/Users/ashgarg/Documents/HockeyROI")

FREEZE = [
    "Data/box_score_pbp.csv", "Data/box_score_skaters.csv",
    "Data/player_ccg_by_season.csv", "Data/team_ccg_by_season.csv",
    "Data/player_situation_onice.csv", "Data/player_situation_toi.csv",
    "Data/team_situation_onice.csv", "Data/team_box_score.csv",
    "NFI/output/fully_adjusted/player_fully_adjusted.csv",
    "NFI/output/fully_adjusted/team_fully_adjusted.csv",
    "NFI/output/goalie_nfi_gsax_by_season.csv",
    "NFI/output/player_counts_by_state_zone_per_season.csv",
    "NFI/output/player_pdo_5v5_per_season.csv",
    "NFI/output/player_pdo_allsit_per_season.csv",
    "NFI/output/team_level_all_metrics.csv",
    "NFI/output/team_nfi_verification_and_attack_suppress.csv",
    "NFI/output/standings_pool5.csv",
    "NFI/goalie_consistency/output/qnfs_per_season_2022-2026.csv",
    "NFI/goalie_consistency/output/qs_gsax_per_season_2022-2026.csv",
    "NFI/goalie_consistency/output/qg_savepct_per_season_2022-2026.csv",
    "NFI/goalie_consistency/output/qg_savepct_per_season_2022-2026_allsit.csv",
    "NFI/goalie_consistency/output/qg_tier_baselines_by_season.csv",
    "NFI/goalie_consistency/output/qg_tier_baselines_by_season_allsit.csv",
    "Quality_Games/output/per_player_game.csv",
    "Quality_Games/output/per_player_qg_fa.csv",
    "Quality_Games/output/per_player_season.csv",
    "Quality_Games/output/per_team_qg_fa.csv",
    "Quality_Games/output/per_team_season.csv",
    "Zones/output/zone_start_per_game.csv",
    "Zones/output/zone_start_per_season.csv",
    "Referees/output/all_teams_penalties_3seasons.csv",
    "edge/output/edge_skater_stats.csv",
    "xG/output/shot_xg_per_event.csv",
    "xG/output/shot_pbp_features.csv",
]
# kept exactly as rebuilt
KEEP = {
    "NFI/output/player_positions.csv",            # append-only master list
    "NFI/processed_game_ids.json", "NFI/last_updated_current.txt",
    "NFI/output/fully_adjusted/current_season_team_fully_adjusted.csv",
    # Elite Context's pooled scope includes the live season by design
    "Elites/Output/elite_context/pooled_defense.csv",
    "Elites/Output/elite_context/pooled_forwards.csv",
    # Goal Anatomy aggregates: rebuilt from the per-season goal parquets, whose
    # completed seasons are committed and never rebuilt on CI
    "Data/goal_tracking_by_season/agg_players.csv",
    "Data/goal_tracking_by_season/agg_goalies.csv",
    "Data/goal_tracking_by_season/agg_teams.csv",
}
# never committed from CI (header-only snapshot the app does not read)
RESTORE_ALWAYS = {
    "NFI/output/fully_adjusted/current_season_player_fully_adjusted.csv",
}


def git(*args):
    return subprocess.run(["git", "-C", ROOT, *args], capture_output=True,
                          text=True, check=True).stdout


def season_of(df):
    for c in ("season", "Season", "season_id"):
        if c in df.columns:
            return pd.to_numeric(df[c], errors="coerce")
    for c in ("game_id", "gid", "gameId"):
        if c in df.columns:
            y = pd.to_numeric(df[c], errors="coerce") // 1000000
            return y * 10000 + y + 1
    raise ValueError("no season/game_id column")


def live_season():
    g = pd.read_csv(os.path.join(ROOT, "Data", "game_ids.csv"),
                    usecols=["season"])
    return int(g.season.max())


def live_patterns(live):
    y0 = str(live)[:4]
    y1 = str(live)[-2:]
    return re.compile(rf"({live}|{y0}-{y1}|{y0}_{y1}|current_season)")


def freeze_file(rel, live):
    """Committed completed lines verbatim + the rebuild's live rows."""
    path = os.path.join(ROOT, rel)
    old_txt = git("show", f"HEAD:{rel}")
    new = pd.read_csv(path, low_memory=False)
    old = pd.read_csv(io.StringIO(old_txt), low_memory=False)
    if list(old.columns) != list(new.columns):
        raise SystemExit(f"[freeze] schema changed in {rel}: refusing to freeze")
    lines = old_txt.splitlines(keepends=True)
    keep = (season_of(old) != live).values
    body = "".join(l for l, k in zip(lines[1:], keep) if k)
    if body and not body.endswith("\n"):
        body += "\n"
    buf = io.StringIO()
    new[season_of(new) == live].to_csv(buf, index=False, header=False)
    with open(path, "w") as f:
        f.write(lines[0] + body + buf.getvalue())
    print(f"[freeze] {rel}: {int(keep.sum())} completed rows kept, "
          f"{int((season_of(new) == live).sum())} live rows", file=sys.stderr)


def freeze_team_zone(live):
    rel = "NFI/output/team_zone.csv"
    label = f"{str(live)[:4]}-{str(live)[-2:]}"
    path = os.path.join(ROOT, rel)
    old_txt = git("show", f"HEAD:{rel}")
    new = pd.read_csv(path)
    old = pd.read_csv(io.StringIO(old_txt))
    lines = old_txt.splitlines(keepends=True)
    body = "".join(l for l, w in zip(lines[1:], old.window) if w != label)
    buf = io.StringIO()
    new[new.window == label].to_csv(buf, index=False, header=False)
    with open(path, "w") as f:
        f.write(lines[0] + body + buf.getvalue())


def verify(rel, live):
    old_txt = git("show", f"HEAD:{rel}")
    new_txt = open(os.path.join(ROOT, rel)).read()
    old = pd.read_csv(io.StringIO(old_txt), low_memory=False)
    new = pd.read_csv(io.StringIO(new_txt), low_memory=False)
    oc = [l for l, k in zip(old_txt.splitlines()[1:], season_of(old) != live) if k]
    nc = [l for l, k in zip(new_txt.splitlines()[1:], season_of(new) != live) if k]
    return oc == nc and old_txt.splitlines()[0] == new_txt.splitlines()[0]


def main() -> int:
    live = live_season()
    is_live = live_patterns(live)
    changed = [l[3:] for l in git("status", "--porcelain",
                                  "--untracked-files=no").splitlines()
               if not l[3:].endswith((".py", ".yml", ".yaml", ".md", ".txt",
                                      ".gitignore", ".sh"))
               or l[3:] in KEEP]
    stage, frozen = [], []
    for rel in changed:
        if rel in RESTORE_ALWAYS:
            git("checkout", "HEAD", "--", rel)
        elif rel in FREEZE:
            freeze_file(rel, live)
            frozen.append(rel)
            stage.append(rel)
        elif rel == "NFI/output/team_zone.csv":
            freeze_team_zone(live)
            stage.append(rel)
        elif rel in KEEP or is_live.search(os.path.basename(rel)):
            stage.append(rel)
        else:
            git("checkout", "HEAD", "--", rel)
    bad = [r for r in frozen if not verify(r, live)]
    if bad:
        print(f"[freeze] completed-season rows changed in: {bad}", file=sys.stderr)
        return 1
    restored = len(changed) - len(stage)
    print(f"[freeze] {len(stage)} files to commit, {restored} side-effect files "
          f"restored to HEAD, {len(frozen)} frozen + verified", file=sys.stderr)
    print("\n".join(stage))
    return 0


if __name__ == "__main__":
    sys.exit(main())
