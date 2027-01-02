# RAPM refresh

Every dashboard RAPM (NFI RAPM, ITI, cG RAPM, xG RAPM) and the RAPM-adjusted xG columns are
rebuilt together by one **local** script, about monthly. It is not on CI: it needs the study
code and raw caches, which are not committed.

```bash
/opt/homebrew/bin/python3.14 rapm/refresh_rapm.py --raw /path/to/HockeyROI --work /path/to/scratch/rapm
```

- `--raw`: checkout that holds `Zones/2026-09/`, `Zones/raw/pbp` and `Elites/Output/tiers.csv`.
  Shots, shifts, xG and Quality Games come from this repo, so pull first. Games missing from
  the play-by-play cache are fetched into `--work`.
- `--stage old|fit|iti|export` reruns one part. Intermediates stay in `--work`.
- Writes `rapm/output/player_rapm_5v5.csv` and `rapm/output/player_xg_ctx_by_season.csv`.

**Window:** the two latest completed seasons plus the live one. When a season rolls over,
change `WINDOW`, `OLD_WINDOW`, `CTX_SEASONS`, `LIVE` and `LABEL` in the script, and
`RAPM_WINDOW` plus the written season labels in `Streamlit/app_final.py`.

`build_rapm_exports.py` is now a helper for this script. Running it alone would put the old
2023-24 to 2025-26 study export back.
