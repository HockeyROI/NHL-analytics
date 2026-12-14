"""
ci_goal_tracking.py — daily CI step for the EDGE goal-tracking family (live season only).

1. 01_fetch_goal_sprites.py --seasons <live> --repair   (new FINAL games; raw cache in Actions cache)
2. 02_goal_features.py --seasons <live> --incremental   (adds only games not yet in goals_<live>.parquet,
                                                         so it works even if the raw cache expired)
3. 03_aggregate.py                                       (all seasons, from the committed parquets)

Completed seasons are never refetched or rebuilt here.
"""
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
live = str(int(pd.read_csv(ROOT / "Data" / "game_ids.csv", usecols=["season"]).season.max()))
for args in (["01_fetch_goal_sprites.py", "--seasons", live, "--repair"],
             ["02_goal_features.py", "--seasons", live, "--incremental"],
             ["03_aggregate.py"]):
    print(">>", *args, flush=True)
    rc = subprocess.run([sys.executable, *args], cwd=HERE, env=os.environ).returncode
    if rc:
        sys.exit(rc)
