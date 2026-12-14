"""Run the FULL live-season pipeline in dependency order (CI and local).

Same order as a local full refresh. Each script runs with its own folder as
the working directory (several resolve relative paths / pass /tmp pickles to
the next step). Stops at the first failure. Pass a step number to resume:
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
    "NFI/scripts/build_box_score_pbp.py",
    "edge/scripts/pull_edge_stats.py",
    "GoalTracking/scripts/ci_goal_tracking.py",   # EDGE goal tracking (Goal Anatomy)
]


def main() -> int:
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    end = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] else len(STEPS)
    env = {**os.environ, "HOCKEYROI_ROOT": ROOT, "PYTHONUNBUFFERED": "1"}
    t_all = time.time()
    for i, step in enumerate(STEPS, 1):
        if i < start or i > end:
            continue
        path = os.path.join(ROOT, step)
        print(f"::group::[{i}/{len(STEPS)}] {step}", flush=True)
        t0 = time.time()
        rc = subprocess.run([sys.executable, os.path.basename(path)],
                            cwd=os.path.dirname(path), env=env).returncode
        print("::endgroup::", flush=True)
        print(f"[{i}/{len(STEPS)}] {step}: rc={rc} in {time.time() - t0:.0f}s",
              flush=True)
        if rc != 0:
            print(f"::error::pipeline step {i} failed: {step} "
                  f"(resume with: python NFI/scripts/ci_run_pipeline.py {i})")
            return rc
    print(f"pipeline complete in {(time.time() - t_all) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
