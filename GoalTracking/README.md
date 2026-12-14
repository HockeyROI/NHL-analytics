# Goal Tracking (NHL EDGE goal sprites)

Frame-by-frame player + puck positions for every non-shootout NHL goal since
**2023-24** (the first season the NHL serves this data; 2022-23 and earlier return 403).
Source: the undocumented feed behind NHL.com's goal visualizer,
`https://wsr.nhle.com/sprites/<season>/<gameId>/ev<eventId>.json`.

Each goal clip is ~120-140 frames at **10 frames/second**, covering roughly
**8 seconds before the goal** and a few seconds after. Goals only: there is no
tracking for saves, misses or anything else.

## Pipeline (run in order)

| Script | Does | Output |
|---|---|---|
| `scripts/01_fetch_goal_sprites.py` | Downloads PBP + every goal clip (resumable; only FINAL games, so re-run for new live games). `--repair` re-tries failed clips. | `raw/<season>/<gameId>.json.gz` (~400 MB, gitignored) |
| `scripts/02_goal_features.py` | Per-goal features: goal/shot frame, passes, tracked assist chain, rush, one-timer, screen, defender distance, goalie position. | `Data/goal_tracking_by_season/goals_<s>.parquet`, `passes_<s>.parquet` |
| `scripts/03_aggregate.py` | Season tables per player / goalie / team. | `Data/goal_tracking_by_season/agg_*.csv` |
| `scripts/04_export_frames.py` | Full frame dump for exploration. | `frames/frames_<s>.parquet` (~0.9 GB total, gitignored), `frames/goals_index.parquet`, `frames/sample_50_goals.csv` |

## `frames/frames_<season>.parquet`: one row per object per frame

| Column | Meaning |
|---|---|
| `season`, `game_id`, `game_type`, `event_id` | Goal key (`event_id` = PBP event id of the goal) |
| `period`, `time_in_period`, `strength` | When the goal happened; strength from the scoring team's view (5v5, PP, SH, EN, 4v4, 3v3) |
| `scoring_team`, `defending_team` | Team abbreviations |
| `frame` | 0-based frame number within the clip (10 per second) |
| `t_sec` | Seconds since clip start |
| `t_rel_goal_sec` | Seconds relative to the goal frame (negative = before the goal) |
| `is_goal_frame` | First frame the puck crosses the goal line between the posts |
| `is_shot_frame` | Scorer's last touch before the goal (release, tip or deflection) |
| `is_puck` | True for the puck row (one per frame) |
| `player_id`, `name`, `team`, `position`, `sweater` | Player identity (empty for the puck). Position C/L/R/D/G |
| `side` | `att` (scoring team), `def` (defending team) or `puck` |
| `x_in`, `y_in` | Raw NHL coordinates, inches from the rink corner (x 0-2400, y 0-1020) |
| `x_ft`, `y_ft` | Feet, centre ice = (0,0), as the arena sees it |
| `x_att`, `y_att` | Feet, flipped so the scoring team always attacks the net at **x = +89** (goal line), y = 0. Blue line at x = +25 |
| `dist_to_puck_ft` | That object's distance to the puck that frame |
| `nearest_to_puck` | Closest player to the puck that frame |
| `possessor` | Nearest player AND within 5 ft (a simple possession guess) |
| `is_scorer`, `is_a1`, `is_a2` | Official goal scorer / primary / secondary assist |
| `is_goalie` | Position G |

Positions are the player's tracked body centre, so a puck on the stick usually
reads 2-5 ft away. The puck can briefly vanish from frames, and a player can drop
out of a frame.

## Accuracy of derived features (vs official scoring)

Tracked first passer = official A1 about **90%** of the time; tracked second passer = A2 about
**77-80%**. A2 can't go much above ~86% because the A2 touch often happens before the clip
starts. The same limit applies to 3rd and 4th assists: they're only visible inside the ~8 s window.
