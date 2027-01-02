"""Run the FULL live-season pipeline in dependency order (CI and local).

Same order as a local full refresh. Each script runs with its own folder as
the working directory (several resolve relative paths / pass /tmp pickles to
the next step). Stops at the first failure, except for the OPTIONAL steps at
the end: those only read an outside NHL feed and nothing later needs them, so
if one breaks its files stay as last published, everything else still goes out,
and the failure is listed in $PIPELINE_FAILURES (the workflow turns the run red
after publishing). Pass a step number to resume:
    python NFI/scripts/ci_run_pipeline.py 23
and an optional last step (e.g. `1 2` = only refresh the raw caches):
    python NFI/scripts/ci_run_pipeline.py 1 2

Order matters:
  - raw sync first (new games' PBP/shifts -> raw CSVs, new players, standings)
  - xG BEFORE anything that merges it (situation, elite context, PDO, goalie)
    — an xG-dependent build that runs first silently zeros the live season
  - parquets (CI's committed copies of the raw CSVs) right after the sync
Completed seasons are frozen afterwards by ci_freeze.py.
"""
import os
import subprocess
import sys
import time

ROOT = os.environ.get("HOCKEYROI_ROOT", "/Users/ashgarg/Documents/HockeyROI")

STEPS = [
    # ---- raw inputs -----------------------------------------------------------
    "NFI/scripts/update_current_season.py",
    "NFI/scripts/ci_sync_raw.py",
    "NFI/scripts/build_shot_chart_data.py",       # Data/shot_events_by_season
    "NFI/scripts/build_shift_data_parquet.py",    # Data/shift_data_by_season
    # ---- xG (everything below merges it) --------------------------------------
    "xG/build_pbp_features.py",
    "xG/build_xg.py",
    # ---- NFI fully-adjusted chain (strict order; /tmp pickles between) --------
    "NFI/scripts/03_onice_attribution_pillars.py",
    "NFI/scripts/04_corsi_nfi_variants.py",
    "NFI/scripts/06_qoc_qot.py",
    "NFI/scripts/07_finalize_outputs.py",
    "NFI/scripts/decision_tree_stage123.py",
    "NFI/scripts/decision_tree_stage4.py",
    "NFI/scripts/build_fa_factors.py",
    "NFI/scripts/fully_adjusted.py",
    "NFI/scripts/fa_linemate_without_me.py",
    "NFI/scripts/tnfi_relatives_pp_pk.py",
    "NFI/scripts/stage5_7_finalize.py",
    "NFI/scripts/rename_and_momentum.py",
    "NFI/scripts/team_nfi_verification.py",       # team Attack/Suppress events
    "NFI/scripts/build_pdo_sog.py",
    # ---- per-situation engines -----------------------------------------------
    "NFI/scripts/build_situation_toi.py",
    "NFI/scripts/build_situation_onice.py",
    "NFI/scripts/build_situation_onice_team.py",
    # ---- goalies (03_onice above writes shots_tagged.csv for step 21) ---------
    "NFI/goalie_consistency/scripts/compute_qnfs_per_season.py",
    "NFI/goalie_consistency/scripts/compute_qs_gsax.py",
    "NFI/goalie_consistency/scripts/compute_qg_tiered.py",
    "NFI/scripts/21_goalie_gsax_by_season.py",
    # ---- quality games ---------------------------------------------------------
    "Quality_Games/scripts/01_build_per_player_game.py",
    "Quality_Games/scripts/02_quality_game_aggregation.py",
    "Quality_Games/scripts/03_quality_game_for_against.py",
    # ---- zone impact -----------------------------------------------------------
    # (compute_zone_and_overlap / pqr_roc_rol / iozc_iozl_dozi / tozi_tdzi are
    # not here: they need gitignored helper files and write only the legacy
    # Zones/adjusted_rankings/*_adjusted_* tables, which the app does not read.
    # The app's zone index, zone starts and team zone are built below.)
    "Zones/scripts/build_zone_index100.py",
    "Zones/scripts/build_zone_index_per_game.py --live",   # game log OZI..TZI
    "Zones/scripts/compute_zone_start_per_season.py",
    "NFI/scripts/build_team_zone.py",
    # ---- CCG / scoring / per-game box -----------------------------------------
    "Zones/scripts/build_ccg_events.py",
    "Zones/scripts/build_ccg_by_season.py",
    "Elites/scripts/2026_08/build_elites_scoring.py",
    "NFI/scripts/build_box_pbp_per_game.py",
    # ---- elites (after xG + shifts) -------------------------------------------
    "Elites/scripts/2026_08/shifts_ingest.py",
    "Elites/scripts/2026_08/tiers.py",
    "Elites/scripts/2026_08/build_player_ratings.py",
    "Elites/scripts/2026_08/build_elite_context.py",
    "Elites/scripts/2026_08/build_pp_pk_app.py",
    # ---- box score + EDGE (NHL APIs) ------------------------------------------
    "NFI/scripts/build_box_score.py",
    "NFI/scripts/build_team_box_score.py",
    "NFI/scripts/build_box_score_pbp.py",
    "edge/scripts/pull_edge_stats.py",
    "GoalTracking/scripts/ci_goal_tracking.py",   # EDGE goal tracking (Goal Anatomy)
    "Referees/scripts/update_penalties.py",       # Referees tab, new games only
]

# Independent end-of-pipeline steps that depend on an outside NHL feed ->
# the files to put back if the step fails part-way.
OPTIONAL = {
    "NFI/scripts/build_box_score.py": ["Data/box_score_skaters.csv"],
    "NFI/scripts/build_team_box_score.py": ["Data/team_box_score.csv"],
    "edge/scripts/pull_edge_stats.py": ["edge/output"],
    "GoalTracking/scripts/ci_goal_tracking.py": ["Data/goal_tracking_by_season"],
    "Referees/scripts/update_penalties.py": ["Referees/output/all_teams_penalties_3seasons.csv"],
}


def main() -> int:
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    end = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] else len(STEPS)
    env = {**os.environ, "HOCKEYROI_ROOT": ROOT, "PYTHONUNBUFFERED": "1"}
    on_ci = os.environ.get("GITHUB_ACTIONS") == "true"
    failures = []
    t_all = time.time()
    for i, step in enumerate(STEPS, 1):
        if i < start or i > end:
            continue
        script, *args = step.split()
        path = os.path.join(ROOT, script)
        print(f"::group::[{i}/{len(STEPS)}] {step}", flush=True)
        t0 = time.time()
        rc = subprocess.run([sys.executable, os.path.basename(path), *args],
                            cwd=os.path.dirname(path), env=env).returncode
        print("::endgroup::", flush=True)
        print(f"[{i}/{len(STEPS)}] {step}: rc={rc} in {time.time() - t0:.0f}s",
              flush=True)
        if rc != 0 and script in OPTIONAL:
            print(f"::error::{script} failed; its data stays as last published, "
                  "the rest of the update continues", flush=True)
            failures.append(script)
            if on_ci:       # never discard files in a local checkout
                subprocess.run(["git", "-C", ROOT, "checkout", "HEAD", "--",
                                *OPTIONAL[script]], check=True)
            continue
        if rc != 0:
            print(f"::error::pipeline step {i} failed: {step} "
                  f"(resume with: python NFI/scripts/ci_run_pipeline.py {i})")
            return rc
    out = os.environ.get("PIPELINE_FAILURES")
    if out:
        with open(out, "w") as f:
            f.write("\n".join(failures))
    elif failures:
        print(f"FAILED (skipped): {', '.join(failures)}")
        return 1
    print(f"pipeline complete in {(time.time() - t_all) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
