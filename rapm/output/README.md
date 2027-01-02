# RAPM dashboard exports

Published RAPM data for the Streamlit dashboard. Built by `rapm/refresh_rapm.py` (see
`rapm/REFRESH.md`), which refits with the study code in `Zones/2026-09/` and changes
nothing there.

## Files

- `player_rapm_5v5.csv` — one row per skater in the fit (everyone, no minutes floor).
- `player_xg_ctx_by_season.csv` — one row per skater and season, 2022-23 on: Quality Game
  counts (`ctx_QG*`) and for/against xG by matchup (`elite_`, `mid_`, `easy_`, `all_`; `f`/`a`
  raw, `af`/`aa` adjusted) on RAPM-adjusted xG.

## Seasons

Three regular seasons pooled: **2024-25, 2025-26 and the live 2026-27**. 5v5 only.

## Four families (each with net, Attack, Suppress)

| Column prefix | Metric | Source fit |
|---|---|---|
| `nfi_rapm` | **NFI RAPM** — on-ice effect on NFI-zone (CNFI ∪ MNFI) Fenwick rate | `Zones/2026-09/rapm/doorstep` |
| `iti` | **ITI** (Ice Tilt Impact) — on-ice effect on 5v5 offensive-zone time | `Zones/2026-09/iti/player_iti.csv` |
| `cg_rapm` | **cG RAPM** — on-ice effect on Chaos Created Goals rate | `Zones/2026-09/rapm/cg` |
| `xg_rapm` | **xG RAPM** — on-ice effect on own-model xG per 60 | `refresh_rapm.py`, target `xg` |

`xg_rapm_pct` puts xG RAPM on the xG% scale, 100 × (L + A) / (2L + A − S) with L =
`xg_league_rate`; 50 = average, and its `_clears_zero` means the interval excludes 50.

For each family there are three measures:
- `<prefix>` = **net**, `<prefix>_a` = **Attack (A)**, `<prefix>_s` = **Suppress (S)**.
- Each carries `_lo`, `_hi` (95% interval) and `_clears_zero` (interval excludes 0).

## Conventions

- **Positive = better on every column.** Attack is the offence coefficient; Suppress
  is the negated defence coefficient (the defence coefficient is the player's effect
  on the *opponent's* rate, where lower is better, so it is sign-flipped).
- **Net = A + S, with its 95% interval summed within each of the 200 game bootstrap
  resamples** — not by adding the two separate intervals. (Same method as
  `iti/fit_iti.py`; see `Zones/2026-09/rapm/docs_draft/methodology_rapm_DRAFT.md`.)
- Intervals are bootstrap percentiles (2.5 / 97.5) over 200 game resamples with α
  fixed at its cross-validated value. Bootstrap is the only interval method for RAPM
  coefficients (Wilson is for true proportions, Poisson for count rates).
- **ITI zone-start control (since 2026-12-22):** the location of the last 5v5 faceoff and the
  time since it (up to 60 s), not just whether the stint began at a faceoff. The earlier
  control missed the ice time after the first line change and flattered players with heavy
  offensive-zone starts. NFI RAPM and cG RAPM still use the stint-start control.
- Units: NFI RAPM and cG RAPM are per-60 rates; ITI is offensive-zone seconds per 60
  minutes of zone-assigned 5v5 time.

## Collinearity flag

`collinearity_flag` is true when ≥ 65% of a skater's pooled 5v5 TOI is with one
same-team skater (`top_linemate`, `share_with_top_linemate`), among skaters with 500+ minutes. A flagged estimate is **less certain**, not lower — ridge splits the
shared credit between the pair, so one of a pair can sit near zero even when the pair
drives play.

## RAPM-adjusted xG (per game / per matchup)

A single player cannot be fitted for one game or one matchup tier, so these are adjusted
rates, not RAPM fits. On-ice xG is divided by what the xG RAPM model expects from the other
nine skaters, the score, home ice and zone start, then scaled to the league rate; the same for
xG against. Quality Games use the raw metric's floor (8 minutes, 5 attempts) and a
position-median bar; matchup tiers are the Elite Context ones. 2024-25 on uses the published
window's fit, 2022-23 and 2023-24 a fit on 2022-23 to 2024-25. Not shrunk.

## Not published

Special-teams (PP/PK) RAPM is **not** published: power-play units share too much ice
for the model to separate players reliably. HD-Fenwick, NFI-zone G−xG, NZ-seconds and
the shorthanded reverse model are also study-only (too little signal or not
directional). None of these appear on the dashboard.
