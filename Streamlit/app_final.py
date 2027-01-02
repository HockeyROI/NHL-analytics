"""HockeyROI — NHL Impact Analytics (Net-Front Impact, Zone, xG, Quality Games, Goalie GSAx)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
ZONES = REPO_ROOT / "Zones"
ADJ = ZONES / "adjusted_rankings"
VARS_DIR = ZONES / "zone_variations"
NFI_ADJ = REPO_ROOT / "NFI" / "output" / "fully_adjusted"
EDGE_DIR = REPO_ROOT / "edge" / "output"
RATINGS_DIR = REPO_ROOT / "Elites" / "Output" / "player_ratings"
ELITE_CTX_DIR = REPO_ROOT / "Elites" / "Output" / "elite_context"
PPPK_DIR = REPO_ROOT / "Elites" / "Output" / "pp_pk_ratings"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False, ttl=3600)
def load_player_names() -> dict:
    """{player_id: player_name} from the shared name table — used to backfill any
    id whose own source file is missing a real name (scrape gaps)."""
    fp = REPO_ROOT / "xG" / "Created_Goals" / "Output" / "player_names.csv"
    if not fp.exists():
        return {}
    df = pd.read_csv(fp)
    if not {"player_id", "player_name"} <= set(df.columns):
        return {}
    df = df.dropna(subset=["player_id", "player_name"])
    df = df[~df["player_name"].astype(str).str.fullmatch(r"\d+")]
    return dict(zip(df["player_id"].astype(int), df["player_name"].astype(str)))


@st.cache_data(show_spinner=False, ttl=3600)
def load_nfi_player() -> pd.DataFrame:
    fp = NFI_ADJ / "player_fully_adjusted.csv"
    if not fp.exists():
        return pd.DataFrame()
    df = pd.read_csv(fp)
    df["season"] = df["season"].astype(str)
    if "toi_min" not in df.columns and "toi_sec" in df.columns:
        df["toi_min"] = df["toi_sec"] / 60
    return df


# RAPM (3-season pooled, 2024-25 to 2026-27) — four published families, each
# net / Attack (A) / Suppress (S). Keyed by player_id. See rapm/output/README.md.
# (display net, display A, display S, raw-prefix)
RAPM_FAMILIES = [
    ("NFI RAPM", "NFI RAPM-A", "NFI RAPM-S", "nfi_rapm"),
    ("ITI", "ITI-A", "ITI-S", "iti"),
    ("cG RAPM", "cG RAPM-A", "cG RAPM-S", "cg_rapm"),
    # xG RAPM%: the net column is an xG share (50 = average), A / S are per-60.
    ("xG RAPM%", "xG RAPM-A", "xG RAPM-S", "xg_rapm"),
]
RAPM_WINDOW = "2024-25 to 2026-27"
# Context-adjusted xG (the per-game / per-matchup partner of xG RAPM%): the raw
# on-ice xG corrected for teammates, opponents, score, home ice and zone start.
XG_CTX_QG = {"xG RAPM-QG%": "ctx_QG", "xG RAPM-QG-F%": "ctx_QG_F", "xG RAPM-QG-A%": "ctx_QG_A"}
XG_CTX_TIER = {"Elite RAPM xGF%": "elite", "Mid RAPM xGF%": "mid", "Easy RAPM xGF%": "easy"}
XG_CTX_COLS = [*XG_CTX_QG, *XG_CTX_TIER]


@st.cache_data(show_spinner=False, ttl=3600)
def load_rapm_5v5() -> pd.DataFrame:
    """Published RAPM export (rapm/output/player_rapm_5v5.csv): NFI RAPM, ITI, cG RAPM
    and xG RAPM, each net/A/S with bootstrap 95% intervals + clears-zero, plus the
    collinearity flag. 3-season pooled 5v5; one row per qualified skater
    (every skater in the fit — low-minute players are shrunk toward 0 with wide
    intervals), keyed by player_id. Positive = better."""
    fp = REPO_ROOT / "rapm" / "output" / "player_rapm_5v5.csv"
    if not fp.exists():
        return pd.DataFrame()
    df = pd.read_csv(fp)
    # xG RAPM is shown as a share, so its "net" columns become the xg_rapm_pct ones.
    _suf = ("", "_lo", "_hi", "_clears_zero")
    df = df.drop(columns=[f"xg_rapm{x}" for x in _suf], errors="ignore")
    return df.rename(columns={f"xg_rapm_pct{x}": f"xg_rapm{x}" for x in _suf})


@st.cache_data(show_spinner=False, ttl=3600)
def load_xg_ctx() -> pd.DataFrame:
    """Context-adjusted xG per (player, season): Quality Game counts and for/against
    xG by matchup difficulty (rapm/refresh_rapm.py). Regular season, 5v5."""
    fp = REPO_ROOT / "rapm" / "output" / "player_xg_ctx_by_season.csv"
    return pd.read_csv(fp, dtype={"season": str}) if fp.exists() else pd.DataFrame()


def _xg_ctx_rates(scope_key: str) -> pd.DataFrame:
    """XG_CTX_COLS for a scope, ratio-of-sums across its seasons. Quality Games are
    0-1 like the raw xG-QG%; the matchup shares are 0-100 like the raw xGF%."""
    df = load_xg_ctx()
    if df.empty:
        return pd.DataFrame()
    ssn = (POOLED_SEASONS if scope_key == "pooled" else POOLED_2YR_SEASONS
           if scope_key == "pooled_2yr" else [str(scope_key)])
    g = df[df["season"].isin(ssn)].groupby("player_id").sum(numeric_only=True)
    out = pd.DataFrame(index=g.index)
    for d, c in XG_CTX_QG.items():
        out[d] = (g[f"{c}_count"] / g[f"{c}_qual_GP"]).where(g[f"{c}_qual_GP"] > 0)
    for d, t in XG_CTX_TIER.items():
        _tot = g[f"{t}_af"] + g[f"{t}_aa"]
        out[d] = (100.0 * g[f"{t}_af"] / _tot).where(_tot > 0)
    return out.reset_index()


# ---------------------------------------------------------------------------
# Goalie loaders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False, ttl=3600)
def load_goalie_nfi() -> pd.DataFrame:
    """Pooled goalie GSAx — canonical source.

    Reads the v2 pooled file (NFI/output/goalie_nfi_gsax_pooled_v2.csv)
    built by NFI/scripts/22_pool_goalie_gsax.py. The v2 file is itself
    aggregated up from goalie_nfi_gsax_by_season.csv so the pooled view
    and per-season view share the same CNFI+MNFI denominator and the
    same shots-faced threshold (300 pooled / 100 per season).

    Native columns of the v2 file:
        goalie_id, goalie_name, team, n_seasons, games, total_faced,
        es_toi_min, GSAx, GSAx_per60

    Optional Tier joined from publication_goalies_top60.csv.
    Optional CNFI_rebound_goal_rate / rebound_z joined from
    goalie_rebound_control.csv when present.
    """
    base = REPO_ROOT / "NFI" / "output" / "goalie_nfi_gsax_pooled_v2.csv"
    if not base.exists():
        return pd.DataFrame()
    df = pd.read_csv(base)

    # Backwards-compatible alias so any caller still expecting the legacy
    # column names doesn't break (the live goalie renderer uses GSAx /
    # GSAx_per60 directly, but external consumers may still reference the
    # old NFI_GSAx_cumulative / NFI_GSAx_per60 / ES_TOI_min names).
    if "GSAx" in df.columns:
        df["NFI_GSAx_cumulative"] = df["GSAx"]
    if "GSAx_per60" in df.columns:
        df["NFI_GSAx_per60"] = df["GSAx_per60"]
    if "es_toi_min" in df.columns:
        df["ES_TOI_min"] = df["es_toi_min"]

    # Tier from publication file (still useful colour-tagging)
    pub_fp = REPO_ROOT / "NFI" / "output" / "publication_goalies_top60.csv"
    if pub_fp.exists():
        pub = pd.read_csv(pub_fp)
        df = df.merge(
            pub[["goalie_name", "tier_label_text"]].rename(columns={"tier_label_text": "Tier"}),
            on="goalie_name", how="left",
        )
    if "Tier" not in df.columns:
        df["Tier"] = np.nan

    # Optional rebound-control join
    reb_fp = REPO_ROOT / "NFI" / "output" / "goalie_rebound_control.csv"
    if reb_fp.exists():
        reb = pd.read_csv(reb_fp)
        df = df.merge(
            reb[["goalie_id", "CNFI_rebound_goal_rate", "z_score"]].rename(
                columns={"z_score": "rebound_z"}
            ),
            on="goalie_id", how="left",
        )

    return df


@st.cache_data(show_spinner=False, ttl=3600)
def load_goalie_nfi_by_season() -> pd.DataFrame:
    """Per-season goalie GSAx (one row per goalie-season).

    Source: NFI/output/goalie_nfi_gsax_by_season.csv (built by
    NFI/scripts/21_goalie_gsax_by_season.py). CNFI+MNFI denominator,
    minimum 100 dangerous-zone shots-faced per season.
    """
    fp = REPO_ROOT / "NFI" / "output" / "goalie_nfi_gsax_by_season.csv"
    if not fp.exists():
        return pd.DataFrame()
    df = pd.read_csv(fp)
    if "season" in df.columns:
        df["season"] = df["season"].astype(int)
    return df


# ---------------------------------------------------------------------------
# Styling — palette + CSS
# ---------------------------------------------------------------------------
PALETTE = {
    # --- White theme (migrated from dark navy, June 2026) ---
    "bg":          "#FFFFFF",   # app background
    "surface":     "#FFFFFF",
    "panel":       "#F0F4F8",   # light blue-grey — filter rows / expanders / cards
    "border":      "#D9E2EC",
    "blue":        "#2E7DC4",
    "lightblue":   "#4AB3E8",
    "text":        "#1B3A5C",   # primary text + headers (navy)
    "text_dark":   "#1B3A5C",   # dropdown / input text (key kept for back-compat)
    "text_secondary": "#888888",
    "input_bg":    "#FFFFFF",
    "orange":      "#FF6B35",
    # momentum (+/-) text colours that read on white
    "rising":      "#2E8B57",
    "stable":      "#888888",
    "declining":   "#C8504F",
    # heatmap / tertile shading (diverging, reads on white)
    "high":        "#3FA66B",
    "mid":         "#E8B43C",
    "low":         "#C8504F",
    # primary-metric emphasis (brand orange family, white text)
    "primary_top": "#F2622E",
    "primary_mid": "#C68A3A",
    "primary_low": "#A23B3B",
}

# Per-series line-chart colors. Orange (primary) is line 1; light blue is the
# 2nd line on every chart; the 3rd line on the 3-line charts (RelNFI, Zone) is
# brand blue. NZI is the orange line in the Zone chart, by request.
_CHART_PRIMARY = PALETTE["orange"]       # #FF6B35
_CHART_SECOND = PALETTE["lightblue"]     # #4AB3E8 light blue
_CHART_THIRD = PALETTE["blue"]           # #2E7DC4 brand blue (reads blue, not black)
_CHART_FOURTH = "#7E57C2"                # purple — 4th line on 4-series charts
# Line-chart palette by ASPECT (matches the QG line chart): overall = orange,
# offense / For / attack = light-blue, defense / Against / suppress = blue.
_CHART_COLORS = {
    "NFI%": _CHART_PRIMARY,
    "RelNFI%": _CHART_PRIMARY, "RelNFI-A%": _CHART_SECOND, "RelNFI-S%": _CHART_THIRD,
    "NFI-A/60": _CHART_SECOND, "NFI-S/60": _CHART_THIRD,
    "NZI": _CHART_PRIMARY, "DZI": _CHART_SECOND, "OZI": _CHART_THIRD,
    "TZI": _CHART_FOURTH,
    # Elite Exposure trio (distinct colours per line/bar)
    "Elite Exposure%": _CHART_PRIMARY, "Elite Support%": _CHART_SECOND,
    "Elite xGF%": _CHART_FOURTH,
    # xGF% by matchup difficulty (Easy / Mid / Elite) — three distinct lines
    "Easy xGF%": _CHART_SECOND, "Mid xGF%": _CHART_PRIMARY,
    # EV vs PP rating trajectory line
    "Elite Rating": _CHART_PRIMARY, "PP Rating": _CHART_SECOND,
    "NFI-QG%": _CHART_PRIMARY, "xG-QG%": _CHART_SECOND,
    "RelNFI-QG%": _CHART_PRIMARY, "RelxG-QG%": _CHART_SECOND, "RelxG%": _CHART_PRIMARY,
    "NFI-GSAx/60": _CHART_PRIMARY, "QNFG%": _CHART_PRIMARY, "QG%": _CHART_SECOND,
    # xG family — For = orange, Against = blue (two shades of blue read too similar)
    "xGF/60": _CHART_PRIMARY, "xGA/60": _CHART_THIRD,
    "RelxG-F%": _CHART_SECOND, "RelxG-A%": _CHART_THIRD,
    # goalie extras (NFI SV% = purple; sQS% = blue/third)
    "NFI SV%": _CHART_FOURTH, "sQS%": _CHART_THIRD,
    "NFI-GSAx": _CHART_PRIMARY, "GSAx": _CHART_THIRD,
    "GSAx/60": _CHART_THIRD,
    "GSAx-ON": _CHART_SECOND, "GSAx-ON/60": _CHART_SECOND,
    # EDGE zone-time trio (same "3rd line = brand blue" convention as NZI/DZI/OZI);
    # the other EDGE charts are single-line, so they default to orange below.
    "EDGE OZ%": _CHART_PRIMARY, "EDGE NZ%": _CHART_SECOND, "EDGE DZ%": _CHART_THIRD,
    "EDGE Top Speed": _CHART_PRIMARY, "EDGE Bursts 20+": _CHART_PRIMARY,
    "EDGE Distance (mi)": _CHART_PRIMARY,
    "OZ Start%": _CHART_PRIMARY, "DZ Start%": _CHART_THIRD,
}


def inject_css() -> None:
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Inter:wght@400;600;700&display=swap');

        html, body, [data-testid="stAppViewContainer"], .main {{
            background-color: {PALETTE['bg']} !important;
            color: {PALETTE['text']} !important;
            font-family: 'Inter', Arial, sans-serif;
        }}
        [data-testid="stHeader"] {{ background: {PALETTE['bg']}; }}
        /* Sidebar removed — filters live in the main page body. Hide the panel
           and its expand/collapse control entirely. */
        [data-testid="stSidebar"],
        [data-testid="stSidebarCollapsedControl"],
        [data-testid="stSidebarCollapseButton"],
        [data-testid="collapsedControl"] {{ display: none !important; }}
        /* Sidebar label text stays white, but EXCLUDE input controls (handled below) */
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] p {{ color: {PALETTE['text']} !important; }}

        h1, h2, h3, h4 {{
            font-family: 'Bebas Neue', Impact, 'Arial Black', sans-serif;
            color: {PALETTE['text']};
            letter-spacing: 0.5px;
        }}

        .hockeyroi-brand {{
            font-family: 'Bebas Neue', Impact, sans-serif;
            font-size: 3.2rem;
            line-height: 1;
            letter-spacing: 2px;
        }}
        .hockeyroi-brand .hockey {{ color: {PALETTE['text']}; }}
        .hockeyroi-brand .roi    {{ color: {PALETTE['orange']}; }}

        .tagline {{ color: {PALETTE['text']}; opacity: 0.85; font-size: 1rem; margin-top: -0.25rem; }}
        .timestamp {{ color: {PALETTE['lightblue']}; font-size: 0.85rem; margin-top: 0.25rem; }}

        /* Disclaimer box — orange border, orange heading, white body */
        .disclaimer-box {{
            border: 2px solid {PALETTE['orange']};
            background: {PALETTE['panel']};
            padding: 1rem 1.25rem;
            border-radius: 6px;
            margin: 1rem 0 1.5rem 0;
            color: {PALETTE['text']};
            font-size: 0.95rem;
            line-height: 1.5;
        }}
        .disclaimer-box strong {{ color: {PALETTE['orange']}; }}

        /* Dataframe */
        [data-testid="stDataFrame"],
        [data-testid="stDataFrame"] table {{
            background-color: {PALETTE['surface']} !important;
            color: {PALETTE['text']} !important;
        }}

        /* Expander — orange border, white summary + body text. Body text color
           set inline in each expander (see render_*_explainers) to avoid CSS
           specificity conflicts with Streamlit's own styles. */
        [data-testid="stExpander"] {{
            background-color: {PALETTE['panel']};
            border: 1px solid {PALETTE['orange']};
            border-radius: 4px;
        }}
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary p,
        [data-testid="stExpander"] summary span {{
            color: {PALETTE['text']} !important;
            font-weight: 600;
        }}
        /* Chevron SVG stays white for contrast */
        [data-testid="stExpander"] summary svg,
        [data-testid="stExpander"] summary svg path,
        [data-testid="stExpander"] summary svg polygon {{
            fill: {PALETTE['text']} !important;
            stroke: {PALETTE['text']} !important;
        }}

        /* Tabs — text white, active tab white underline */
        [data-testid="stTabs"] {{ background-color: {PALETTE['bg']}; }}
        [data-testid="stTabs"] button {{
            color: {PALETTE['text']} !important;
            background-color: transparent !important;
        }}
        [data-testid="stTabs"] button[aria-selected="true"] {{
            color: {PALETTE['text']} !important;
            border-bottom: 3px solid {PALETTE['orange']} !important;
        }}

        /* Footer */
        .hockeyroi-footer {{
            border-top: 1px solid {PALETTE['blue']};
            margin-top: 2rem;
            padding-top: 1rem;
            color: {PALETTE['text']};
            opacity: 0.8;
            font-size: 0.85rem;
            text-align: center;
        }}
        .hockeyroi-footer a {{ color: {PALETTE['lightblue']}; text-decoration: none; }}

        /* Buttons */
        .stButton > button {{
            background-color: {PALETTE['blue']};
            color: {PALETTE['text']};
            border: 0;
        }}
        .stButton > button:hover {{ background-color: {PALETTE['lightblue']}; }}

        /* --- DROPDOWN / INPUT READABILITY (ISSUE 2 FIX) --- */
        /* Selectbox displayed value */
        [data-testid="stSelectbox"] > div > div {{
            color: {PALETTE['text_dark']} !important;
            background-color: {PALETTE['input_bg']} !important;
        }}
        /* Multiselect container */
        [data-testid="stMultiSelect"] > div > div {{
            color: {PALETTE['text_dark']} !important;
            background-color: {PALETTE['input_bg']} !important;
        }}
        /* Base select — selected value text */
        [data-baseweb="select"] span,
        [data-baseweb="select"] div[role="button"] span {{
            color: {PALETTE['text_dark']} !important;
        }}
        /* Dropdown menu options */
        [data-baseweb="menu"] {{
            background-color: {PALETTE['input_bg']} !important;
        }}
        [data-baseweb="menu"] li,
        [data-baseweb="menu"] li div {{
            color: {PALETTE['text_dark']} !important;
            background-color: {PALETTE['input_bg']} !important;
        }}
        [data-baseweb="menu"] li:hover {{
            background-color: #D9E2EC !important;
        }}
        /* Multiselect selected tags */
        [data-baseweb="tag"] {{
            background-color: {PALETTE['lightblue']} !important;
        }}
        [data-baseweb="tag"] span {{
            color: {PALETTE['text_dark']} !important;
        }}
        /* Text input */
        input[type="text"] {{
            color: {PALETTE['text_dark']} !important;
            background-color: {PALETTE['input_bg']} !important;
        }}
        [data-testid="stTextInput"] input {{
            color: {PALETTE['text_dark']} !important;
            background-color: {PALETTE['input_bg']} !important;
        }}
        /* Radio option text stays white in sidebar */
        [data-testid="stRadio"] label,
        [data-testid="stRadio"] label p {{
            color: {PALETTE['text']} !important;
        }}

        /* FIX 1 — Expander summary stays dark navy with orange text after open */
        [data-testid="stExpander"] details summary {{
            background-color: {PALETTE['bg']} !important;
        }}
        [data-testid="stExpander"] details[open] summary {{
            background-color: {PALETTE['bg']} !important;
            color: {PALETTE['orange']} !important;
        }}
        [data-testid="stExpander"] details[open] summary * {{
            color: {PALETTE['orange']} !important;
        }}
        [data-testid="stExpander"] details[open] summary svg,
        [data-testid="stExpander"] details[open] summary svg path,
        [data-testid="stExpander"] details[open] summary svg polygon {{
            fill: {PALETTE['orange']} !important;
            stroke: {PALETTE['orange']} !important;
        }}

        /* FIX 5 — Metric stat box styling: dark navy bg, white labels, orange values */
        [data-testid="stMetric"] {{
            background-color: {PALETTE['bg']} !important;
            border: 1px solid {PALETTE['orange']};
            border-radius: 6px;
            padding: 0.85rem 1rem;
        }}
        [data-testid="stMetric"] label,
        [data-testid="stMetricLabel"] {{
            color: {PALETTE['text']} !important;
        }}
        [data-testid="stMetricValue"] {{
            color: {PALETTE['orange']} !important;
            font-weight: 700 !important;
        }}
        [data-testid="stMetricValue"] * {{
            color: {PALETTE['orange']} !important;
        }}

        /* FIX 11 — Framework toggle buttons */
        [data-testid="stButton"] button[kind="primary"] {{
            background-color: {PALETTE['orange']} !important;
            color: {PALETTE['text']} !important;
            border: none !important;
            font-weight: 700 !important;
        }}
        [data-testid="stButton"] button[kind="secondary"] {{
            background-color: {PALETTE['bg']} !important;
            color: {PALETTE['text']} !important;
            border: 1px solid {PALETTE['blue']} !important;
        }}
        /* FIX 4 — ensure buttons remain tappable on mobile (no overlay layer
           is intercepting clicks; force pointer events + tap optimisations). */
        [data-testid="stButton"] button {{
            pointer-events: auto !important;
            touch-action: manipulation !important;
            -webkit-tap-highlight-color: rgba(0,0,0,0) !important;
            cursor: pointer !important;
            position: relative !important;
            z-index: 100 !important;
        }}

        /* FIX 11 — small mobile-only filter hint */
        @media (max-width: 768px) {{
            .mobile-filter-hint {{
                display: block !important;
                color: {PALETTE['lightblue']};
                font-size: 0.8rem;
                margin-bottom: 0.5rem;
            }}
        }}
        @media (min-width: 769px) {{
            .mobile-filter-hint {{ display: none !important; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Common UI
# ---------------------------------------------------------------------------
def render_header() -> None:
    st.markdown(
        """
        <div style="display:flex; justify-content:space-between; align-items:flex-end; flex-wrap:wrap;">
          <div class="hockeyroi-brand"><span class="hockey">HOCKEY</span><span class="roi">ROI</span></div>
          <div style="color:#2E7DC4; font-size:0.9rem; padding-bottom:0.45rem;">How these metrics work → <strong>Methodology</strong> tab (far right)</div>
        </div>
        <div class="tagline">NHL Impact Analytics — Net-Front Impact, Zone Impact, xG &amp; Quality Games, PDO, and NHL EDGE tracking, for skaters and goalies</div>
        <div style="color:#888888; font-size:0.85rem; margin-top:0.15rem;">
          <a href="https://github.com/HockeyROI/NHL-analytics/blob/main/docs/METHODOLOGY.md" style="color:#2E7DC4;">Methodology on GitHub</a>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        "ℹ️ A **blank cell** on the Player/Goalie lists means that player or goalie "
        "fell below the metric's qualifying **sample-size** minimum for that scope — "
        "it's “not enough data”, not zero. Each metric shows **(league rank / team "
        "rank)** — rank within **all skaters (F + D)** league-wide, then within their "
        "own team. Only players with **≥ 500 ES minutes** are ranked; lower the Min ES "
        "TOI slider to reveal the rest as **(UR)** = unranked (same meaning as a blank "
        "cell — shown but unranked, not zero). NFI-S/60 (shots against): lowest = #1."
    )


def render_footer() -> None:
    st.markdown(
        """
        <div class="hockeyroi-footer">
        HockeyROI — <a href="https://hockeyROI.substack.com">hockeyROI.substack.com</a> |
        <a href="https://twitter.com/HockeyROI">@HockeyROI</a> |
        <a href="https://github.com/HockeyROI/NHL-analytics">github.com/HockeyROI/NHL-analytics</a><br/>
        Built from NHL play-by-play data. Methodology open source.
        </div>
        """,
        unsafe_allow_html=True,
    )


def _sort_hint() -> None:
    """Small note above a table explaining the native header-sort cycle."""
    st.caption("↕ Click any column header to sort — 1st click ascending, "
               "2nd descending, 3rd clears.")


# Abbreviation → full name, shown as a hover tooltip on the column header of any
# data table (via st.column_config help). Covers the metric abbreviations used
# across the Players, Goalies, Teams and Referees tables. PDO is deliberately
# just "Luck" — the whole point of the metric is that it's a luck proxy.
_ABBR_FULL = {
    # RAPM (3-season pooled 2024-25 to 2026-27, 5v5). Positive = better. ● in the
    # CI = 95% interval clears zero; ⚠ = collinearity-flagged (shares ≥65% of 5v5
    # ice with one teammate — estimate less certain, not lower).
    "NFI RAPM": "NFI RAPM — on-ice effect on the NFI-zone (net-front) shot rate, teammates/"
                "opponents/deployment held constant. 3-season pooled 5v5, + = better.",
    "NFI RAPM-A": "NFI RAPM Attack — effect on your team's NFI-zone shot rate (offence).",
    "NFI RAPM-S": "NFI RAPM Suppress — effect on the opponent's NFI-zone shot rate (defence, sign-flipped so + = better).",
    "NFI RAPM CI": "95% bootstrap interval for NFI RAPM (net). ● = clears zero; ⚠ = collinearity-flagged.",
    "NFI RAPM-A CI": "95% bootstrap interval for NFI RAPM Attack. ● = clears zero.",
    "NFI RAPM-S CI": "95% bootstrap interval for NFI RAPM Suppress. ● = clears zero.",
    "ITI": "ITI (Ice Tilt Impact) — on-ice effect on 5v5 offensive-zone time, teammates/"
           "opponents/deployment held constant. Replaces TZI for player rankings. "
           "3-season pooled, + = better.",
    "ITI-A": "ITI Attack — effect on your team's offensive-zone seconds per 60.",
    "ITI-S": "ITI Suppress — effect on the opponent's offensive-zone seconds per 60 (sign-flipped so + = better).",
    "ITI CI": "95% bootstrap interval for ITI (net). ● = clears zero; ⚠ = collinearity-flagged.",
    "ITI-A CI": "95% bootstrap interval for ITI Attack. ● = clears zero.",
    "ITI-S CI": "95% bootstrap interval for ITI Suppress. ● = clears zero.",
    "cG RAPM": "cG RAPM — on-ice effect on the Chaos Created Goals rate, teammates/"
               "opponents/deployment held constant. 3-season pooled 5v5, + = better.",
    "cG RAPM-A": "cG RAPM Attack — effect on your team's cG rate (offence).",
    "cG RAPM-S": "cG RAPM Suppress — effect on the opponent's cG rate (defence, sign-flipped so + = better).",
    "cG RAPM CI": "95% bootstrap interval for cG RAPM (net). ● = clears zero; ⚠ = collinearity-flagged.",
    "cG RAPM-A CI": "95% bootstrap interval for cG RAPM Attack. ● = clears zero.",
    "cG RAPM-S CI": "95% bootstrap interval for cG RAPM Suppress. ● = clears zero.",
    "xG RAPM%": "xG RAPM% — the 5v5 xG share an otherwise average team would have with this "
                "player on the ice, teammates/opponents/deployment held constant. 50 = average. "
                "Three seasons pooled (2024-25 to 2026-27), same number in every season view.",
    "xG RAPM-A": "xG RAPM Attack — effect on your team's xG per 60 (+ = better).",
    "xG RAPM-S": "xG RAPM Suppress — effect on the opponent's xG per 60 (sign-flipped so + = better).",
    "xG RAPM% CI": "95% bootstrap interval for xG RAPM%. ● = clears 50; ⚠ = collinearity-flagged.",
    "xG RAPM-A CI": "95% bootstrap interval for xG RAPM Attack. ● = clears zero.",
    "xG RAPM-S CI": "95% bootstrap interval for xG RAPM Suppress. ● = clears zero.",
    "xG RAPM-QG%": "Quality Games % on RAPM-adjusted xG — each game's xG share corrected for "
                   "teammates, opponents, score, home ice and zone starts, then the same rule as "
                   "xG-QG%. An adjusted rate for the selected season(s), not a separate RAPM fit.",
    "xG RAPM-QG-F%": "Quality Games (For) % on RAPM-adjusted xG.",
    "xG RAPM-QG-A%": "Quality Games (Against) % on RAPM-adjusted xG.",
    "Elite RAPM xGF%": "Elite xGF% with the xG corrected for who else was on the ice, score, home "
                       "ice and zone starts. 50 = average.",
    "Mid RAPM xGF%": "Mid xGF% on RAPM-adjusted xG. 50 = average.",
    "Easy RAPM xGF%": "Easy xGF% on RAPM-adjusted xG. 50 = average.",
    "PrimP": "Primary Points — goals + primary (first) assists, all situations.",
    # Player Ratings (EV 5v5)
    "Elite Rating": "Player Rating — EV 5v5 quality, 0–100 index (~50 = position-group "
              "average). Forwards: 40% ice time + 30% individual xG/60 + 30% "
              "primary points/60; Defensemen: 60% ice time + 40% primary points/60. "
              "Percentiles within position; same-season for single years, pooled for "
              "the multi-year views.",
    "Elite Rating Tier": "Elite (top 15% of the position) / Middle (next 55%) / Poor "
                   "(bottom 30%), from the Player Rating.",
    "PP Rating": "Power-play rating — 0–100 (0.40·PP TOI/GP + 0.30·PP ixG/60 + "
                 "0.30·PP points/60, percentiles within position). Higher = better.",
    "PP Tier": "Elite / Middle / Poor from the PP Rating (top 15% / 55% / 30%).",
    "PK Rating": "Penalty-kill rating (signed): performance vs competition, adjusted. "
                 "ASYMMETRIC — only the liability (negative) side is reliable; the "
                 "positive side is a soft-deployment artifact, so it is NOT ranked. "
                 "See PK Flag.",
    "PK Flag": "'Confirmed Liability' = the whole Wilson CI is below zero (a "
               "publishable bad penalty-killer); 'Repeat Liability' = confirmed in "
               "≥2 seasons. Blank = not a confirmed liability (says nothing about "
               "being good).",
    # Elite Context (same-season quality of competition / support, 0–100 %)
    "Elite Exposure F%": "Quality of competition — % of 5v5 ice vs an opposing FORWARD "
                   "group with ≥1 elite forward and zero poor forwards (same-season tiers).",
    "Elite Exposure D%": "Quality of competition — % of 5v5 ice vs an opposing DEFENSE "
                   "pair with ≥1 elite defenseman and zero poor defensemen.",
    "Elite Exposure%": "Full-strength exposure — % of 5v5 ice vs a matchup with ≥1 elite "
                 "and zero poor among all five opponents (league average ~31%).",
    "Elite Support%": "% of 5v5 ice with ≥1 elite TEAMMATE on the ice (excludes self).",
    "Elite xGF%": "On-ice expected-goals share (xGF%) during the ELITE-matchup "
                     "shifts (≥1 elite, 0 poor) — how the player did in the toughest matchups (50 = even).",
    "Mid xGF%": "On-ice xGF% in MID matchups (all-middle opponents, or a five with both "
                "an elite and a poor) — 50 = even. Read alongside Elite/Easy xGF% to see "
                "how a player holds up as competition rises.",
    "Easy xGF%": "On-ice xGF% in EASY matchups (≥1 poor, 0 elite) — 50 = even. Being "
                 "underwater here (below 50 vs soft competition) is the genuine red flag; "
                 "a low Elite xGF% but healthy Easy/Mid means over his head, not bad.",
    "Elite ixG": "Individual expected goals per 60 the player generates himself "
                "during ELITE-matchup shifts (his own shot danger vs the best). "
                "Distinct from Elite xGF%, which is the on-ice team share.",
    "Mid ixG": "Individual expected goals per 60 the player generates in MID-matchup "
               "shifts — his own offense against middling competition.",
    "Easy ixG": "Individual expected goals per 60 the player generates in EASY-matchup "
                "shifts — his own offense against weak competition. Compare with Mid/Elite "
                "ixG to see whether his shot creation holds up as competition rises.",
    # Zone Impact index (0–100, 50 = position-group average)
    "OZI": "Offensive Zone Impact — O-zone time after offensive-zone faceoffs (0–100, 50 = average)",
    "DZI": "Defensive Zone Impact — O-zone time after defensive-zone faceoffs (0–100, 50 = average)",
    "NZI": "Neutral Zone Impact — O-zone time after neutral-zone faceoffs (0–100, 50 = average)",
    "TZI": "Transitional Zone Impact — O-zone minus D-zone time after neutral-zone faceoffs (0–100, 50 = average)",
    "OZ Start%": "Offensive-Zone Start % — O-zone share of the O-zone + D-zone 5v5 faceoffs a player was on the ice for (NHL.com's OZ%). 50 = even",
    "DZ Start%": "Defensive-Zone Start % — 100 − OZ Start%",
    "NZ FO%": "Neutral-Zone Faceoff % — share of ALL a player's on-ice 5v5 faceoffs taken in the neutral zone. Context only; not part of OZ/DZ Start%",
    # Net Front Impact family
    "NFI%": "Net Front Impact %",
    "NFI-A/60": "Net Front Impact — Attack per 60 minutes",
    "NFI-S/60": "Net Front Impact — Suppress per 60 minutes",
    "RelNFI%": "Relative Net Front Impact % (vs own team)",
    "RelNFI-A%": "Relative Net Front Impact — Attack % (vs own team)",
    "RelNFI-S%": "Relative Net Front Impact — Suppress % (vs own team)",
    # Quality Games family
    "NFI-QG%": "Net Front Impact — Quality Games %",
    "NFI-QG-A%": "Net Front Impact — Quality Games (Attack) %",
    "NFI-QG-S%": "Net Front Impact — Quality Games (Suppress) %",
    "RelNFI-QG%": "Relative Net Front Impact — Quality Games %",
    "xG-QG%": "Expected Goals — Quality Games %",
    "xG-QG-F%": "Expected Goals — Quality Games (For) %",
    "xG-QG-A%": "Expected Goals — Quality Games (Against) %",
    "RelxG-QG%": "Relative Expected Goals — Quality Games %",
    "RelxG-QG-F%": "Relative Expected Goals — Quality Games (For) %, vs own team",
    "RelxG-QG-A%": "Relative Expected Goals — Quality Games (Against) %, vs own team",
    "RelNFI-QG-A%": "Relative Net Front Impact — Quality Games (Attack) %, vs own team",
    "RelNFI-QG-S%": "Relative Net Front Impact — Quality Games (Suppress) %, vs own team",
    # xG family
    "xGF/60": "Expected Goals For per 60 minutes",
    "xGA/60": "Expected Goals Against per 60 minutes",
    "xG%": "Expected Goals % (share of on-ice expected goals that are for)",
    "RelxG%": "Relative Expected Goals % (vs own team)",
    "RelxG-F%": "Relative Expected Goals — For % (vs own team)",
    "RelxG-A%": "Relative Expected Goals — Against % (vs own team)",
    "PDO": "Luck",
    "TOI/GP": "Even-strength minutes per game (ES TOI ÷ games played)",
    "PDOxG": "Luck, xG-adjusted — SH% & SV% net of expected goals (0-centered)",
    # NHL EDGE tracking
    "EDGE OZ%": "NHL EDGE — Offensive-Zone time %",
    "EDGE OZ% (EV)": "NHL EDGE — Offensive-Zone time % (even strength)",
    "EDGE NZ%": "NHL EDGE — Neutral-Zone time %",
    "EDGE DZ%": "NHL EDGE — Defensive-Zone time %",
    "EDGE Top Speed": "NHL EDGE — Top skating speed (mph)",
    "EDGE Bursts 20+": "NHL EDGE — Number of 20+ mph speed bursts (season total)",
    "EDGE Bursts/60": "NHL EDGE — 20+ mph speed bursts per 60 minutes (all situations)",
    "EZI": "EDGE Zone Impact — O-zone time earned above/below what O-zone faceoff starts predict (0–100, 50 = average)",
    "EDGE Distance (mi)": "NHL EDGE — Distance skated (miles)",
    "EDGE Distance/60": "NHL EDGE — Distance skated per 60 minutes (miles)",
    # Goalies
    "NFI-GSAx": "Net Front Impact — Goals Saved Above Expected (net-front shots)",
    "NFI-GSAx/60": "Net Front Impact — Goals Saved Above Expected per 60 minutes",
    "NFI SV%": "Net Front Impact — Save % (on the net-front shot set)",
    "QNFG%": "Quality Net-Front Games % — share of games beating expected on net-front shots",
    "QG": "Quality Games — share of games with all-shot Goals Saved Above Expected ≥ 0",
    "QGx": "Quality Games (GSAx-based) — share of games with GSAx ≥ 0",
    "sQS%": "Starter Quality Start % — share of games clearing that season's starter-tier save% baseline",
    "QG%s": "Quality Start % vs Starter-tier save% baseline",
    "QG%b": "Quality Start % vs Backup-tier save% baseline",
    "GSAx": "Goals Saved Above Expected (all shots, HockeyROI xG)",
    "GSAx/60": "Goals Saved Above Expected per 60 (all shots, HockeyROI xG)",
    "GSAx-ON": "Goals Saved Above Expected on shots ON GOAL only — xG from a model of shots that reached the goalie, so missed shots (which never tested him) don't count. More repeatable year to year than GSAx (r 0.22 vs 0.10)",
    "GSAx-ON/60": "GSAx-ON per 60 (shots on goal only; missed shots excluded)",
    # Per-situation suite — all follow the Situation toggle (5v5/PP/PK/4v4/3v3/All)
    # Situation-driven columns (these follow the Situation filter). Listed after
    # the originals above so they override those entries with the fuller text.
    "CF/60": "On-ice Corsi (shot attempts) For per 60 — follows the Situation filter",
    "CA/60": "On-ice Corsi Against per 60 — follows the Situation filter",
    "CF%": "On-ice Corsi For % (CF/(CF+CA)) — follows the Situation filter",
    "FF/60": "On-ice Fenwick (unblocked attempts) For per 60 — Situation filter",
    "FA/60": "On-ice Fenwick Against per 60 — Situation filter",
    "FF%": "On-ice Fenwick For % — Situation filter",
    "xGF/60": "On-ice Expected Goals For per 60 (HockeyROI xG model) — Situation filter",
    "xGA/60": "On-ice Expected Goals Against per 60 — Situation filter",
    "xG%": "On-ice Expected Goals For % (xGF/(xGF+xGA)) — Situation filter",
    "GF/60": "On-ice Goals For per 60 — Situation filter",
    "GA/60": "On-ice Goals Against per 60 — Situation filter",
    "GF%": "On-ice Goals For % — Situation filter",
    "iCF/60": "Individual shot attempts per 60 — Situation filter",
    "ixG/60": "Individual Expected Goals per 60 — Situation filter",
    "iG/60": "Individual Goals per 60 — Situation filter",
    "ixG": "Individual Expected Goals (total) — Situation filter",
    "iG": "Individual Goals (total) — Situation filter",
    "CCG": "Chaos Created Goals (total) — count of the player's shots (on-goal / missed / blocked) that were followed by a TEAMMATE goal within 0-30s of the same continuous play (rebounds included). Follows the Situation filter.",
    "CCG/60": "Chaos Created Goals per 60 — CCG rate per 60 min of ice time. Follows the Situation filter. Higher = generates more downstream goals off their shots.",
    "Rel-CCG": "Relative CCG (count) — the player's CCG total minus what a teammate-rate skater would produce in the same ice time (leave-one-out team environment, same Situation/scope). + = beats their own linemates. Approximate across trades / pooled scopes.",
    "Rel-CCG/60": "Relative CCG per 60 — the player's CCG/60 minus their TEAMMATES' CCG/60 (leave-one-out team environment, same Situation/scope). Rate version of Rel-CCG; + = beats their own linemates.",
    "PP Value": "Power-play value: on-ice xGF/60 + CF/60 (higher = better) — set Situation to PP",
    "PK Value": "Penalty-kill value: on-ice xGA/60 + CA/60 (LOWER = better) — set Situation to PK",
    "RelCF%": "Relative Corsi For % — on-ice CF% minus the team's CF% with the player OFF (Situation filter; season-aggregate on/off, exact for one-team players, approximate across trades)",
    "RelxGF%": "Relative xGF % — on-ice xGF% minus the team's xGF% with the player OFF (Situation filter; season-aggregate on/off)",
    "PDO": "PDO (luck) — on-ice SH% + SV% (SOG-based), Situation filter; ~100 = neutral, higher = running hot. Raw, NOT xG-adjusted (that's PDOxG).",
    "PDOxG": "PDOxG — PDO net of expected: (SH% − xSH%) + (SV% − xSV%) from the xG model, SOG-based. 0-centered; + = finishing/goaltending above xG.",
    # Box Score — skater counting stats (all situations)
    "G": "Goals",
    "A": "Assists",
    "A1": "Primary (first) assists",
    "A2": "Secondary assists",
    "Pts": "Points (goals + assists)",
    "PPP": "Power-play points",
    "SHP": "Shorthanded points",
    "PPG Share%": "Power-play goal share — % of goals scored on the power play (PPG ÷ G)",
    "PPA Share%": "Power-play assist share — % of assists earned on the power play (PP assists ÷ A)",
    "Shots": "Shots on goal",
    "Shot%": "Shooting % (goals ÷ shots on goal)",
    "GWG": "Game-winning goals",
    "Reb Created": "Rebounds created",
    "TK": "Takeaways",
    "GV": "Giveaways",
    "Hits": "Hits given",
    "Hits Taken": "Hits taken (received)",
    "Blocks": "Blocked shots",
    "Blk": "Blocked shots",
    "Min Pen": "Minor penalties",
    "Maj Pen": "Major penalties",
    "PIM": "Penalty minutes",
    "Pen Drawn": "Penalties drawn",
    "SO G": "Shootout goals",
    "SO Att": "Shootout attempts",
    "SO%": "Shootout shooting % (shootout goals ÷ attempts)",
    "FO W": "Faceoffs won",
    "FO L": "Faceoffs lost",
    "FO%": "Faceoff win % (won ÷ total)",
    # Team Box Score + Special Teams (official NHL team totals)
    "EN G": "Empty-net goals for",
    "PP%": "Power-play % — power-play goals ÷ power-play opportunities (official)",
    "PK%": "Penalty-kill % — 1 − (power-play goals against ÷ times shorthanded) (official)",
    "SHGA Share%": "Shorthanded-against share — % of goals allowed that came while shorthanded (PPGA ÷ GA)",
    "PPGF": "Power-play goals for",
    "PP Opp": "Power-play opportunities",
    "PPGA": "Power-play goals against — goals allowed while shorthanded (on the PK)",
    "Times SH": "Times shorthanded (penalty kills faced)",
    "SHGF": "Shorthanded goals for — goals scored while shorthanded (on the PK)",
    "SHGA": "Shorthanded goals against — goals allowed while on the power play",
}


def _show_df(obj, **kwargs) -> None:
    """st.dataframe with the leading identity column pinned (frozen on the left)
    and columns sized to their content so numbers aren't clipped — the table
    scrolls horizontally instead of squeezing every column. Works for plain
    DataFrames and Stylers (Styler.data holds the underlying frame). Any column
    whose name is a known abbreviation (_ABBR_FULL) gets a hover-tooltip on its
    header spelling out the full metric name."""
    cols = obj.data.columns if hasattr(obj, "data") else obj.columns
    if len(cols):
        cc = dict(kwargs.pop("column_config", {}) or {})
        # The leading "Season" column doesn't size to content reliably (it clips),
        # so give it an explicit pixel width fitted to its longest label: tight for
        # single-season views ("2024-25") and just wide enough for the long pooled
        # "2yr avg (24-26)" row — no dead space, no clipping (important on mobile).
        if str(cols[0]) == "Season":
            _frame = obj.data if hasattr(obj, "data") else obj
            _vals = _frame[cols[0]].astype(str).tolist()
            _maxlen = max([len("Season")] + [len(v) for v in _vals])
            _w = min(190, max(50, round(_maxlen * 7.0) + 12))
        else:
            _w = None   # other leading columns stay content-sized
        def _abbr_help(name):
            """Full name for a column, matching the bare abbrev or a suffixed one
            like 'OZI (4yr)' → look up 'OZI'."""
            s = str(name)
            return _ABBR_FULL.get(s) or _ABBR_FULL.get(s.split(" (")[0])
        cc.setdefault(cols[0], st.column_config.Column(
            pinned=True, width=_w, help=_abbr_help(cols[0])))
        # Header hover-tooltips: spell out each abbreviation's full name. Columns
        # size to content (width="content" below) — with the (league / team) rank
        # bracket the cell text is wider than the header, so long headers like
        # "Rel-CCG/60" no longer clip.
        # Columns whose HEADER (or string value, e.g. PK Flag's "Confirmed
        # Liability") is wider than their numeric data get an explicit pixel width
        # so content-sizing doesn't clip the header. Others stay content-sized.
        _WIDE_PX = {"Elite Rating": 110, "Elite Rating Tier": 120,
                    "Elite Exposure%": 135, "Elite Exposure F%": 145,
                    "Elite Exposure D%": 145, "Elite Support%": 130,
                    "Elite xGF%": 110, "Mid xGF%": 100, "Easy xGF%": 105,
                    "Elite RAPM xGF%": 145, "Mid RAPM xGF%": 140, "Easy RAPM xGF%": 145,
                    "xG RAPM-QG%": 125, "xG RAPM-QG-F%": 135, "xG RAPM-QG-A%": 135,
                    "xG RAPM%": 105,
                    "Elite ixG": 100, "Mid ixG": 95, "Easy ixG": 100,
                    "PP Rating": 105, "PP Tier": 95, "PK Rating": 100, "PK Flag": 160}
        for _c in cols[1:]:
            _full = _abbr_help(_c)
            _wpx = _WIDE_PX.get(str(_c))
            if (_full or _wpx) and _c not in cc:
                cc[_c] = st.column_config.Column(help=_full, width=_wpx)
        kwargs["column_config"] = cc
    kwargs["width"] = "content"   # size to content (no clipping) rather than stretch
    return st.dataframe(obj, **kwargs)   # returns selection state when on_select set


def _apply_ranks(disp, fmt, cohort, rank_cols, lower_better=(), second_cohort=None,
                 mark_unranked=False, qualified=None, team_rank_idx=None):
    """Append ' (rank)' to each ranked column's DISPLAY string while leaving the
    underlying cell value numeric, so header-sort still orders by the real value.

    Ranks are computed over `cohort` (a frame sharing the display column names),
    #1 = best; columns in `lower_better` rank lowest-value-first. NaN cells get
    no rank. If `second_cohort` is given (e.g. a single team), a second rank
    within it is appended as ' (league / team)'.

    Two modes:
    • qualified=None (default): value→rank map applied via the Styler formatter.
      Used for self-ranked tables (e.g. Teams) where every row is rankable.
    • qualified=<bool Series aligned to disp.index>: ROW-BASED. A row gets its
      rank only when its mask is True; otherwise ' (UR)' (unranked) when
      mark_unranked, else nothing. To keep the decision per-row (not per-value,
      which would mis-rank a sub-floor row whose fraction equals a qualified
      row's), cells are nudged by an index-scaled epsilon (≤1e-6, invisible to
      the formatted value and to sort order) so each row maps to its own string."""
    lower = set(lower_better)
    rowwise = qualified is not None
    for col in rank_cols:
        if col not in disp.columns or col not in cohort.columns or col not in fmt:
            continue
        s = pd.to_numeric(cohort[col], errors="coerce")
        ranks = s.rank(ascending=(col in lower), method="min")
        vmap = {v: int(r) for v, r in zip(s.values, ranks.values)
                if pd.notna(v) and pd.notna(r)}
        vmap2 = None
        if second_cohort is not None and col in second_cohort.columns:
            s2 = pd.to_numeric(second_cohort[col], errors="coerce")
            r2 = s2.rank(ascending=(col in lower), method="min")
            vmap2 = {v: int(r) for v, r in zip(s2.values, r2.values)
                     if pd.notna(v) and pd.notna(r)}

        if not rowwise:
            def _mk(base_f, vm, vm2, mark):
                def f(x):
                    if pd.isna(x):
                        return base_f(x)
                    r = vm.get(x)
                    if r is None:
                        return f"{base_f(x)} (UR)" if mark else base_f(x)
                    r2 = vm2.get(x) if vm2 is not None else None
                    return (f"{base_f(x)} ({r} / {r2})" if r2 is not None
                            else f"{base_f(x)} ({r})")
                return f
            fmt[col] = _mk(fmt[col], vmap, vmap2, mark_unranked)
            continue

        # Row-based: build each row's suffix from its OWN qualification, then make
        # cell values unique (real + i·1e-9) so the formatter keys back to it. The
        # second (team) rank comes from team_rank_idx[col][row] when given (per-row
        # own-team rank), else from second_cohort's value map.
        real = pd.to_numeric(disp[col], errors="coerce")
        qmask = qualified.reindex(disp.index).fillna(False).astype(bool)
        _trk = (team_rank_idx or {}).get(col, {})
        suffix = {}
        realval = {}        # perturbed key -> true value (format the true value)
        # A column that happens to be all-whole-number with no NaNs in the
        # filtered set (e.g. a Team filter shrinking the sample) can infer as
        # int64, which can't hold the epsilon-perturbed float below — force
        # float64 so the perturbation always has somewhere to go.
        perturbed = real.astype("float64").copy()
        for i, (idx, x) in enumerate(real.items()):
            if pd.isna(x):
                continue
            px = x + i * 1e-9
            perturbed.iloc[i] = px
            realval[px] = x
            if qmask.iloc[i]:
                r = vmap.get(x)
                if team_rank_idx is not None:
                    r2 = _trk.get(idx)
                else:
                    r2 = vmap2.get(x) if vmap2 is not None else None
                if r is None:
                    suffix[px] = " (UR)" if mark_unranked else ""
                elif r2 is not None:
                    suffix[px] = f" ({r} / {r2})"
                else:
                    suffix[px] = f" ({r})"
            else:
                suffix[px] = " (UR)" if mark_unranked else ""
        disp[col] = perturbed

        def _mk_row(base_f, sfx, rv):
            def f(x):
                if pd.isna(x):
                    return base_f(x)
                return f"{base_f(rv.get(x, x))}{sfx.get(x, '')}"
            return f
        fmt[col] = _mk_row(fmt[col], suffix, realval)
    return fmt


def _aggregate_nfi_pooled(df: pd.DataFrame) -> pd.DataFrame:
    """Career TOI-weighted means per player for pooled view."""
    if df.empty:
        return df
    rows = []
    for (pid, name, pos), g in df.groupby(["player_id", "player_name", "position"]):
        toi = g["toi_min"].astype(float)
        toi_total = float(toi.sum())
        if toi_total <= 0:
            continue

        def tw(col: str) -> float:
            if col not in g.columns:
                return np.nan
            vals = pd.to_numeric(g[col], errors="coerce")
            m = vals.notna() & (toi > 0)
            return float(np.average(vals[m], weights=toi[m])) if m.any() else np.nan

        # Only the columns the Players tab displays — raw NFI% + RelNFI family.
        rows.append({
            "player_id": int(pid),
            "player_name": name,
            "position": pos,
            "team": g.sort_values("season")["team"].iloc[-1],
            "toi_min": toi_total,
            "NFI_pct":      tw("NFI_pct"),
            "RelNFI_F_pct": tw("RelNFI_F_pct"),
            "RelNFI_A_pct": tw("RelNFI_A_pct"),
            "RelNFI_pct":   tw("RelNFI_pct"),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Methodology tab
# ---------------------------------------------------------------------------
GITHUB_METHODOLOGY_URL = (
    "https://github.com/HockeyROI/NHL-analytics/blob/main/docs/METHODOLOGY.md"
)
TAB_LABELS = ["Player List", "Goalie List",
              "Trade Analyzer", "Teams", "Goal Anatomy", "Referees", "Methodology"]


def _meth_framework(name: str, body: str) -> str:
    return (
        f"<div style='margin:0.55rem 0; max-width:62rem;'>"
        f"<span style='color:{PALETTE['blue']}; font-weight:700;'>{name}</span>"
        f"<span style='color:{PALETTE['text']};'> — {body}</span></div>"
    )


def render_methodology() -> None:
    st.markdown(
        f"<h2 style='color:{PALETTE['text']}; margin-bottom:0.25rem;'>Methodology</h2>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<p style='color:{PALETTE['text']}; font-size:0.97rem; line-height:1.55; max-width:62rem;'>"
        "HockeyROI re-defines high-danger scoring chances around the geometry where shot location "
        "actually predicts conversion, then applies that lens across players, teams, goalies, and "
        "zone deployment. Short summaries are below; the full canonical methodology — definitions, "
        "derivations, locked spot-check values, and verification work — lives in a single "
        "source-of-truth document on GitHub.</p>",
        unsafe_allow_html=True,
    )
    st.link_button("Full methodology →", GITHUB_METHODOLOGY_URL, type="primary")

    st.markdown(
        f"<h3 style='color:{PALETTE['text']}; margin-top:1.2rem;'>The frameworks</h3>",
        unsafe_allow_html=True,
    )
    st.markdown(
        _meth_framework(
            "Quality Games (QG)",
            "Per-game consistency — the share of a player's 5v5 regulation games where their "
            "on-ice danger share beat the position median, on two bases: our xG "
            "(<b>xG-QG%</b>) and NFI (<b>NFI-QG%</b>), with a half-credit rule for exact-median "
            "ties. <b>Relative QG</b> (<b>RelNFI-QG%</b>, <b>RelxG-QG%</b>) runs the same per-game "
            "median test on the player's <i>team-relative</i> danger share (on-ice vs off-ice), so "
            "it credits beating the bar after isolating individual contribution from team strength "
            "— the QG analog of RelNFI%. <b>Offense / Defense split</b> grades each game's offense "
            "and defense separately: the share of games where the player's on-ice offense rate per "
            "60 beat the league position-median, and where the on-ice defense rate per 60 was below "
            "it. xG uses For/Against labels (<b>xG-QG-F%</b>, <b>xG-QG-A%</b>); NFI uses "
            "Attack/Suppress to match the NFI family (<b>NFI-QG-A%</b> = attack/offense, "
            "<b>NFI-QG-S%</b> = suppress/defense). Higher is better on all four; available at team "
            "level too.",
        )
        + _meth_framework(
            "Player Ratings",
            "The <b>Elite Rating</b> — a single EV (5v5) player-quality score on a "
            "<b>0–100</b> scale (~50 = position-group average), plus an Elite / Middle "
            "/ Poor <b>Elite Rating Tier</b> "
            "(top 15% / next 55% / bottom 30% of the position). Position-specific by "
            "design, from percentiles within position: <b>forwards</b> = 40% EV TOI/GP "
            "+ 30% individual xG/60 + 30% primary points/60; <b>defensemen</b> = 60% EV "
            "TOI/GP + 40% primary points/60 (a D's defensive value is hard to measure "
            "individually, so deployment — the most reliable signal — carries more). "
            "Component weights were chosen from a reliability study; chaos-xG, skating "
            "speed, and relative xG were tested and left out for being too noisy or too "
            "team-dependent. Single seasons use that season's stats; the 2yr / 4yr "
            "scopes pool the window. <b>PP Rating</b> (power play) mirrors the forward "
            "formula on PP ice: 0.40 PP TOI/GP + 0.30 PP ixG/60 + 0.30 PP points/60, "
            "0–100 with its own Elite/Middle/Poor <b>PP Tier</b>. <b>PK Rating</b> "
            "(penalty kill) is different: a competition-adjusted signed rating with a "
            "Wilson confidence interval, and it is <b>asymmetric</b> — the positive "
            "(good) side is a soft-deployment artifact and is NOT graded or ranked. "
            "Only the liability side is reliable, so a <b>PK Flag</b> marks a "
            "<i>Confirmed Liability</i> (whole CI below zero) and a <i>Repeat "
            "Liability</i> (confirmed in ≥2 seasons); the drill-in PK chart shows the "
            "rating with its CI, red where confirmed. There is deliberately no "
            "“best penalty-killer” leaderboard.",
        )
        + _meth_framework(
            "Elite Exposure (Player Ratings)",
            "Same-season quality of competition and support, shown with the Player "
            "Ratings family. Opponents and teammates "
            "are labelled by that season's Rating Tier. Three exposure buckets — each "
            "the share of 5v5 ice vs a unit with <b>≥1 elite and zero poor</b>: "
            "<b>Elite Exposure F%</b> (opposing forwards), <b>Elite Exposure D%</b> (opposing "
            "defense), and <b>Elite Exposure%</b> (all five opponents, full-strength; league "
            "average ~31%). <b>Elite Support%</b> is the share of ice with ≥1 elite "
            "teammate on (excludes self). "
            "<b>Results by matchup difficulty:</b> every 5v5 shift is classed by the "
            "opposing five into one of three tiers (mutually exclusive, so the exposure "
            "%s sum to 100) — <b>ELITE</b> (≥1 elite, 0 poor), <b>EASY</b> (≥1 poor, 0 "
            "elite), and <b>MID</b> (everything else: all-middle, or a five with both an "
            "elite and a poor). <b>Elite xGF%</b>, <b>Mid xGF%</b> and <b>Easy xGF%</b> "
            "are the on-ice expected-goals share (50 = even) in each tier. Read them "
            "together: a low Elite xGF% alongside a healthy Mid/Easy xGF% means a player "
            "who's fine at his level but over his head against the best; being underwater "
            "even vs EASY (below 50 vs soft competition) is the genuine red flag. Note "
            "quality-of-competition effects in hockey are smaller than intuition suggests "
            "(line-matching + the zero-sum of on-ice shares), so most curves are gentler "
            "than expected — a big drop, or an underwater easy number, is what stands out. "
            "<b>Elite ixG / Mid ixG / Easy ixG</b> are the player's own individual "
            "expected goals per 60 generated within each matchup tier — his personal shot "
            "danger vs the best / middling / weak, distinct from the on-ice (team) xGF%s. "
            "Deployment and results are kept as separate columns.",
        )
        + _meth_framework(
            "Expected Goals (xG) — our own model",
            "The xG behind <b>PDOxG</b> and the on-ice <b>xGF/xGA</b> (incl. the per-situation "
            "engine) is HockeyROI's own — a Fenwick-based gradient-boosted model "
            "(<code>xG/build_xg.py</code>) trained on shot geometry (distance / angle), shot type, "
            "and pre-shot context read from the <b>full play-by-play</b>: rebound, <b>rush</b>, time "
            "&amp; distance since the last event of any kind (faceoff / hit / turnover / shot), the "
            "last event's type and zone, plus running score &amp; strength state and home/away. "
            "Held-out <b>AUC 0.779</b>, tightly calibrated, and its player-season xG totals correlate "
            "<b>0.99</b> with the public benchmark it was validated against. "
            "<i>(This one model now powers everything — the Quality-Games xG, on-ice xGF/xGA, "
            "GSAx and PDOxG all read it; no third-party xG anywhere.)</i>",
        )
        + _meth_framework(
            "xG — Expected Goals",
            "On-ice expected goals, split into For and Against. <b>xGF/60</b> and "
            "<b>xGA/60</b> are the raw on-ice expected goals for / against per 60 while the player "
            "is on the ice. <b>RelxG%</b> is the season-level <i>relative</i> xG rate (on-ice − "
            "off-ice per 60) — the xG counterpart to RelNFI% — and <b>RelxG-F%</b> / <b>RelxG-A%</b> "
            "split that relative rate into its For and Against halves. All are built from HockeyROI's "
            "own per-event xG (<code>xG/build_xg.py</code>) with our own qualifying filter. "
            "(Split out of Quality Games: QG is the per-game consistency %; xG is the "
            "underlying rate.)",
        )
        + _meth_framework(
            "PDOxG",
            "PDO's luck signal net of shot quality. Standard PDO treats every on-ice shot as a "
            "coin-flip against league-average conversion, but a player who generates (or concedes) "
            "better chances will run a high (or low) PDO by shot quality alone — not luck. PDOxG "
            "replaces the league-average baseline with an <b>expected</b> one from my SOG-conditional "
            "xG model (shot distance/angle/type): PDOxG = (SH% − xSH%) + (SV% − xSV%), where xSH% = "
            "on-ice xGF ÷ SOG-for and xSV% = 1 − (on-ice xGA ÷ SOG-against). <b>Centered on 0</b> — "
            "positive = finishing/goaltending beyond what shot quality predicts (still likely luck, "
            "but the shot-quality portion is removed); negative = the reverse. Same 5v5/all-"
            "situations toggle and ≥200-min floor as PDO. Descriptive, not a ranking. Note it does "
            "<b>not</b> adjust for the finishing talent of linemates or the goalie behind you — that "
            "would be a further, teammate-relative step.",
        )
        + _meth_framework(
            "CCG (Chaos Created Goals)",
            "A player's shot — on-goal, missed, <b>or</b> blocked — followed by a goal from a "
            "<b>teammate</b> within <b>0–30 seconds</b> of the same continuous play (never crossing a "
            "whistle/faceoff; immediate rebounds ARE included). It credits the shots that "
            "<i>generate</i> downstream goals for others, not the shooter's own finish. Four columns: "
            "<b>CCG</b> (total count in the current scope + situation), <b>CCG/60</b> (per-60 rate), "
            "and two team-relatives vs the player's <b>teammates'</b> rate (leave-one-out team "
            "environment, same scope/situation) — <b>Rel-CCG</b> (count: created goals above/below what "
            "a teammate-rate skater makes in the same ice time) and <b>Rel-CCG/60</b> (the rate "
            "version). The relatives isolate individual signal from linemate quality (+ = beats their "
            "own linemates; approximate across trades / pooled scopes; teams compare vs the league). "
            "Follows the Situation filter; built from raw play-by-play. It measures a "
            "<b>net-front / point-shot creation</b> skill — high-volume shooters and shooting "
            "defensemen lead it — and by design captures only <b>shots</b> (not passing/playmaking); "
            "it is descriptive, not a total-value metric. The team columns are the same idea summed "
            "over the roster, with Rel-CCG measured vs the league average.",
        )
        + _meth_framework(
            "Situations (all game states)",
            "The <b>Situation</b> toggle (and the <b>Sit</b> columns / Situation-splits table) "
            "recomputes the on-ice possession/xG/individual suite for a chosen game state: "
            "<b>5v5</b>, <b>PP</b> (5v4+5v3+4v3), <b>PK</b> (4v5+3v5+3v4), <b>4v4</b>, <b>3v3</b> "
            "(regular-season OT), or <b>All</b>. Built from a fresh per-situation on-ice "
            "attribution over the raw shot + shift data: each strength state comes from the event "
            "<i>situation_code</i>, on-ice players from the shift intervals, and time-on-ice per "
            "situation is reconstructed the same way (so every rate is counts ÷ that situation's TOI, "
            "by ratio-of-sums). Columns: <b>CF/CA, FF/FA, xGF/xGA, GF/GA</b> per-60 and their shares "
            "(<b>CF%/FF%/xGF%/GF%</b>), individual <b>iCF/ixG/iG</b> per-60, on/off relatives "
            "(<b>Sit RelCF%/RelxGF%</b> — the player's share minus his team's share with him off, "
            "per situation; a season-aggregate on/off, exact for one-team players and approximate "
            "across mid-scope trades), plus dedicated special-teams value scores — "
            "<b>PP xGF+CF/60</b> (higher = better) and <b>PK xGA+CA/60</b> (lower = better), an "
            "NST-style single number for power-play offense and penalty-kill defense. xG is "
            "HockeyROI's own model throughout, and a matching Situation toggle on the Teams tab gives "
            "team-level versions of all these. "
            "<b>Scope note:</b> the bespoke 5v5-native families — RelNFI, Quality Games, Zone Impact "
            "— stay on their 5v5 basis and are <i>not</i> re-derived per situation (their "
            "team-relative / per-game-median / faceoff-anchored constructions assume even strength). "
            "Per-situation league totals also carry an on-ice roster-size multiplier, so compare "
            "players on the per-60 rates and shares, not raw totals.",
        )
        + _meth_framework(
            "PDO",
            "Shooting% + save% luck proxy, 5v5 or all-situations (toggle-able): SH% = on-ice goals-for "
            "÷ on-ice shots-on-goal-for; SV% = 1 − (on-ice goals-against ÷ on-ice shots-on-goal-"
            "against); <b>PDO</b> = (SH% + SV%) × 100. Shots-on-goal based (not Fenwick/Corsi) — the "
            "conventional definition. Centers on ~100 league-wide; well above/below is usually "
            "unsustainable shooting or save luck rather than skill. A raw descriptive column shown "
            "beside xG — no relative or Quality-Games version, and it isn't used for ranking.",
        )
        + _meth_framework(
            "NFI — Net-Front Impact",
            "Fenwick shot share (shots + misses + goals, blocks excluded) in the CNFI "
            "(close net-front) and MNFI (mid / high-slot) zones while a player is on ice. "
            "<b>RelNFI%</b> measures net-front impact relative to a player's own team "
            "(on-ice vs off-ice), isolating individual contribution from team strength.",
        )
        + _meth_framework(
            "Ice Tilt (ITI) &amp; zone context",
            "<b>ITI (Ice Tilt Impact)</b> is a player's own effect on 5v5 offensive-zone time, "
            "holding constant who he played with, who he played against, and how he was deployed "
            "(zone starts, score, home ice) — a regularised adjusted plus-minus on zone time. "
            "<b>ITI-A</b> is his effect on his team's O-zone seconds per 60; <b>ITI-S</b> is his "
            "effect on the opponent's, sign-flipped so <b>positive is better</b>; <b>ITI (net) = "
            "A + S</b>. It is 3-season pooled (2024-25 to 2026-27) with a bootstrap 95% interval. "
            "ITI <b>replaces the old OZI / DZI / NZI / TZI 0–100 zone indices for player rankings</b>: "
            "those were driven as much by the faceoff time window as by player quality (it ranked "
            "established drivers like Crosby and MacKinnon poorly), and it validates against NHL "
            "EDGE zone time. The OZI/DZI/NZI/TZI indices are kept on the <b>Teams</b> tab and as a "
            "<b>post-faceoff diagnostic</b> (what happens on shifts that start with a neutral-zone "
            "draw), not as a player ranking. <b>OZ/DZ Start%</b> remains alongside ITI as deployment "
            "context: <b>OZ Start%</b> is the O-zone share of the O-zone and D-zone 5v5 faceoffs a "
            "player was on the ice for (NHL.com's definition, 50 = even), <b>DZ Start%</b> is the "
            "other side of that split, and <b>NZ FO%</b> is the neutral-zone share of all his 5v5 "
            "faceoffs.",
        )
        + _meth_framework(
            "Adjusted impact (RAPM) &amp; Primary Points",
            "<b>RAPM</b> (regularised adjusted plus-minus) estimates a player's own on-ice effect "
            "on a rate while holding his linemates, opponents and deployment constant — it answers "
            "“what happens to this rate with him on the ice, beyond who he's with and against?” "
            "Four 5v5 families sit beside their raw counterparts, each as net / Attack (A) / "
            "Suppress (S), with <b>positive = better</b> on every column: <b>NFI RAPM</b> (effect on "
            "the net-front shot rate, beside RelNFI), <b>ITI</b> (effect on O-zone time, in place of "
            "TZI), <b>cG RAPM</b> (effect on the Chaos-Created-Goals rate, beside CCG) and <b>xG "
            "RAPM</b> (effect on expected goals, beside xG%). All four are <b>3-season pooled "
            "(2024-25 to 2026-27, refreshed about monthly)</b>, 5v5, and every skater is included: "
            "low-minute players are pulled toward average and carry wide intervals. "
            "<b>xG RAPM%</b> puts the xG effect on the xG% scale: the share an otherwise average "
            "team would have with him on the ice, so <b>50 = average</b>, and it sits much closer to "
            "50 than raw xG%. Because one player cannot be fitted for a single game or matchup, "
            "<b>xG RAPM-QG%</b> and the <b>Elite / Mid / Easy RAPM xGF%</b> columns are "
            "<b>adjusted rates</b>: his on-ice xG divided by what the model expects from everyone "
            "else on the ice, the score, home ice and zone starts, then run through the same "
            "Quality Games and matchup rules as the raw versions. They follow the season filter "
            "and, unlike RAPM itself, are not pulled toward average. Each value carries a <b>95% bootstrap interval</b> (200 game "
            "resamples); a <b>●</b> marks an interval that <b>clears zero</b> (the effect is "
            "distinguishable from average). A <b>⚠ collinearity flag</b> marks a player who "
            "spends <b>≥ 65% of his 5v5 ice with one teammate</b> (shown with that teammate and "
            "the share): the model can't fully separate the pair, so the estimate is <b>less certain, "
            "not lower</b> — one of a pair can sit near zero even when the pair tilts play strongly. "
            "<b>Interval rules:</b> RAPM/ITI use the <b>bootstrap</b> (the only valid interval for a "
            "penalised regression coefficient); <b>Wilson</b> intervals are used only for true "
            "proportions, and <b>Poisson</b> for count rates over fixed exposure. Single-season RAPM "
            "would be noisy, which is why these are pooled — read the interval and the clears-zero "
            "mark, not the raw rank order. "
            "Special-teams (PP/PK) RAPM was studied but is <b>not shown</b>: power-play units share "
            "too much ice for the model to separate players reliably. "
            "<b>Primary Points</b> (box score) = goals + <b>primary (first) assists</b>, all "
            "situations — the share of scoring a player is most directly responsible for.",
        )
        + _meth_framework(
            "NHL EDGE",
            "NHL's own player-tracking data (by player position, not puck position) — offensive / "
            "neutral / defensive-zone time share, top skating speed, 20+ mph speed bursts (NHL's "
            "raw season total <b>and</b> a per-60 rate, <b>EDGE Bursts/60</b>), and distance skated "
            "(also per-60). Both per-60 rates now divide by <b>all-situations</b> TOI (from the "
            "per-situation engine), the correct matching denominator for these all-situations "
            "tracking totals — fixing an earlier ES-only-TOI approximation that inflated "
            "special-teams players. The scope toggle defaults to even strength to match the rest "
            "of the page."
            "<br><br>"
            "A <b>different measurement basis</b> than the zone metrics above: EDGE tracks "
            "continuously across all-situations or even-strength TOI (toggle-able for OZ%); "
            "NZI/DZI/OZI track puck position after strict-5v5 faceoffs and OZ/DZ Start% counts the "
            "5v5 faceoffs themselves — do not read EDGE zone-time% as the same metric as those. Each EDGE value shows "
            "a computed (league / team) rank rather than NHL's own percentile, matching every other "
            "ranked column in the app; pooled/2yr views are a games-played-weighted average across "
            "seasons, regular season only."
            "<br><br>"
            "<b>EZI (EDGE Zone Impact)</b> relates a player's O-zone time to their O-zone faceoff "
            "starts: a 0–100 index (50 = position-group average) built from a <b>regression "
            "residual</b>, not a plain difference. <code>OZ time% − OZ Start%</code> sounds right "
            "but is badly biased — Start% swings far more with deployment (std≈7–11) than O-zone "
            "time actually does (std≈1.8), so a plain subtraction correlates about −0.98 with Start% "
            "itself, i.e. it was mostly just an inverted deployment metric. EZI instead fits "
            "<code>OZ time% ~ OZ Start%</code> per position group (slope ≈0.07 forwards, 0.14 defense — starts "
            "predict time far more weakly than 1-for-1) and uses the residual: positive means a "
            "player earns more O-zone time than their own starts predict (driving play beyond "
            "deployment), negative means sheltered starts aren't converting into time. The residual "
            "is exactly uncorrelated with Start% by construction, then recentred onto the same "
            "0–100/50-average scale as OZI/DZI/NZI/TZI. Regular season only (no playoff zone-start "
            "data).",
        )
        + _meth_framework(
            "Teams",
            "Team-level CNFI+MNFI share, plus a roster-talent-vs-on-ice-result “two ways” "
            "comparison that flags teams whose talent and results diverge.",
        )
        + _meth_framework(
            "Goalies",
            "Two families. GSAx-based: <b>NFI-GSAx</b> (net-front goals saved above expected), "
            "<b>QNFG%</b> (consistency of beating expected on net-front shots), and "
            "<b>QG</b> (share of games with all-shot GSAx ≥ 0 — goals-saved-above-expected, "
            "as a game rate; formerly GQG). <b>NFI SV%</b> is the one raw-save% exception in that "
            "family — an unadjusted save% on NFI-GSAx's own net-front shot set, a sanity check, "
            "not a replacement. Save%-based: <b>sQS%</b> — the little <b>s</b> is <b>Starter</b>. "
            "sQS% = share of games where per-game save% (all-situations shots on goal) cleared that season's "
            "starter-tier baseline — the volume-weighted save% of that season's top-32-GP "
            "(starter) or next-32-GP (backup) goalies. A traditional Quality Start, but against a "
            "population-specific bar recomputed every season instead of one fixed league-average "
            "line. Toggle above switches baseline/scope; the leaderboard always shows the "
            "currently-selected one. Qualifying floors differ by metric, so the cohorts differ.",
        )
        + _meth_framework(
            "Goal Anatomy",
            "How every goal was built, from NHL EDGE player &amp; puck tracking (2023-24 onward; "
            "~8 seconds before each goal at 10 frames/sec). <b>Raw counts</b>, no percentages. "
            "Scoring: goals with a defender on the shooter (within 5 ft at release), wide open "
            "(10+ ft), average space, rush, one-timers, screens, rebounds, tips. Playmaking: "
            "impact passes and <b>3rd/4th assists</b> (passes further back in the chain that "
            "moved the play — never on the scoresheet), plus official assists whose pass did "
            "little. Net front: <b>HD presence</b> (in the home-plate area when a team-mate "
            "scored). Defending: <b>his man scored</b>, <b>pass allowed</b> (closest to the "
            "passer on the goal pass) and closest at release. Tracking only exists for goals.",
        )
        + _meth_framework(
            "Referees",
            "Penalty-call environment by official across 2023-24 → 2026-27. A referee needs 40 games "
            "to be listed (20 in the live season).",
        ),
        unsafe_allow_html=True,
    )

    # Vollman disambiguation callout
    st.markdown(
        f"""
        <div style="border:2px solid {PALETTE['orange']}; background:{PALETTE['panel']};
             border-radius:6px; padding:1rem 1.25rem; margin:1.25rem 0; max-width:62rem;">
          <div style="color:{PALETTE['orange']}; font-weight:700; margin-bottom:0.3rem;">
            A note on QG / QNFG% vs. sQS% vs. &ldquo;Quality Starts&rdquo;</div>
          <div style="color:{PALETTE['text']}; font-size:0.94rem; line-height:1.5;">
            Robert Vollman's Quality Starts (~2009) flags a game where save% beats a single
            <b>league-average save%</b> line. <b>QG</b> (formerly GQG, formerly QS-GSAx) and
            <b>QNFG%</b> are <b>not</b> that — a quality game there is <b>per-game GSAx &ge; 0</b>,
            the goalie beating expected on a danger / xG-weighted basis, not on raw save%
            (QNFG% on net-front shots only, QG on all shots). Don't map either to Vollman's
            metric, or map them to each other.<br><br>
            <b>sQS% is save%-based</b>, in the spirit of Vollman — but instead of one fixed
            league-average line, it uses a baseline recomputed every season: the volume-weighted
            save% of that season's top-32-GP &ldquo;starter&rdquo; tier. So <b>sQS%</b> asks
            &ldquo;does this goalie perform like a starter?&rdquo; rather than merely beating a
            league-average line that a backup would clear too. sQS% is measured over
            <b>all situations</b> — QG and QNFG% stay 5v5-only regardless.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"<p style='color:{PALETTE['text_secondary']}; font-size:0.85rem; max-width:62rem;'>"
        "Cohorts differ by metric by design — qualifying floors vary (e.g. pooled goalie NFI-GSAx "
        "requires ≥300 net-front shots; QNFG% requires ≥25 games in a season), so a player or "
        "goalie may appear in one table and not another. The live 2026-27 season updates daily — "
        "early-season samples are small, so rate metrics are noisy and small-sample players are "
        "flagged; Zone Impact, Elite Rating and EDGE build up as the season progresses.</p>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Players tab — NFI + Quality Games (+ Zone Impact in the Pooled view)
# ---------------------------------------------------------------------------
SEASON_KEY = {
    "2026-27": "20262027",
    "2025-26": "20252026",
    "2024-25": "20242025",
    "2023-24": "20232024",
    "2022-23": "20222023",
    "2yr (2024–2026)": "pooled_2yr",
    # Referee data only exists 2023-24+; this pool is its 3-season view. The
    # metric tabs show a "not available" notice for it (see REF_ONLY_LABEL).
    "3yr (2023-2026) — Referees only": "ref_pooled",
    "4yr (2022-2026)": "pooled",
}
REF_ONLY_LABEL = "3yr (2023-2026) — Referees only"


def _block_ref_only(season_label: str) -> bool:
    """The 3yr Referees pool is not a metric scope. When it's selected, show a
    notice on a metric tab and signal the caller to stop. Returns True if blocked."""
    if season_label == REF_ONLY_LABEL:
        st.info("The **3yr (2023-2026)** pool is a Referees-only view — pick a single "
                "season or the 2yr / 4yr pool for this tab.")
        return True
    return False

# Seasons covered by the "2yr (2024–2026)" pooled-style view. Loaders that
# aggregate across seasons restrict to these when the season key is
# "pooled_2yr"; tabs without per-season support for 2yr fall back gracefully.
POOLED_2YR_SEASONS = ["20242025", "20252026"]


@st.cache_data(show_spinner=False, ttl=3600)
def load_qg_player_season() -> pd.DataFrame:
    """Quality Games per (player, season) — xG-QG% / NFI-QG% / GP / qual GP."""
    fp = REPO_ROOT / "Quality_Games" / "output" / "per_player_season.csv"
    if not fp.exists():
        return pd.DataFrame()
    df = pd.read_csv(fp)
    df["season"] = df["season"].astype(str)
    if "player_id" in df.columns:
        df["player_id"] = df["player_id"].astype("Int64")
    return df


@st.cache_data(show_spinner=False, ttl=3600)
def load_player_season_team_order() -> dict:
    """{(player_id:int, season:str): [team, team, ...]} — the teams a player
    suited up for that season in the order they first appeared (by game_id, which
    is chronological within a season). Source: per_player_game.csv. Used to show
    traded players as "EDM / COL" in play order rather than alphabetically."""
    fp = REPO_ROOT / "Quality_Games" / "output" / "per_player_game.csv"
    if not fp.exists():
        return {}
    df = pd.read_csv(fp, usecols=["player_id", "season", "game_id", "team_abbrev"])
    df["season"] = df["season"].astype(str)
    agg = (df.groupby(["player_id", "season", "team_abbrev"])
           .agg(first_game=("game_id", "min"), games=("game_id", "size"))
           .reset_index().sort_values(["player_id", "season", "first_game"]))
    out = {}
    for (pid, sn), g in agg.groupby(["player_id", "season"], sort=False):
        # Drop stray single-game teams (mislabeled game logs — e.g. a 1-game VGK
        # blip for a player who really split the season COL/CGY) when the player
        # has a real multi-game team; keep all if every team is a single game.
        _real = g[g["games"] >= 2]
        keep = _real if not _real.empty else g
        out[(int(pid), sn)] = keep["team_abbrev"].tolist()
    return out


@st.cache_data(show_spinner=False, ttl=3600)
def load_player_season_primary_team() -> dict:
    """{(player_id:int, season:str): team} — the team a player had the MOST games
    for that season (a tie goes to the later team). This is the one team a traded
    player's season is charted and ranked under."""
    fp = REPO_ROOT / "Quality_Games" / "output" / "per_player_game.csv"
    if not fp.exists():
        return {}
    df = pd.read_csv(fp, usecols=["player_id", "season", "game_id", "team_abbrev"])
    df["season"] = df["season"].astype(str)
    g = (df.groupby(["player_id", "season", "team_abbrev"])["game_id"]
         .agg(["size", "max"]).reset_index().sort_values(["size", "max"])
         .drop_duplicates(["player_id", "season"], keep="last"))
    return {(int(p), sn): t for p, sn, t in
            zip(g["player_id"], g["season"], g["team_abbrev"])}


def _assign_scope_team(df: pd.DataFrame, season_label: str) -> pd.DataFrame:
    """Set each player's `team` for the selected scope, so charts, tooltips and
    team ranks agree. Single season: the team he played the most games for THAT
    season (never his current team). Pooled windows: his most recent team in the
    window. No-op if there's no player_id/team column or no order map."""
    key = SEASON_KEY.get(season_label)
    if (not key or key == "ref_pooled"
            or "player_id" not in df.columns or "team" not in df.columns):
        return df
    order = load_player_season_team_order()
    if not order:
        return df
    df = df.copy()
    if key in ("pooled", "pooled_2yr"):
        # Pooled: the player's MOST RECENT team in the window (the last team of the
        # latest season they appear in) — a single dot already carries their full
        # multi-season totals; just label it with where they are now.
        _seasons = sorted(POOLED_2YR_SEASONS if key == "pooled_2yr" else PROFILE_SEASONS)

        def _cur(r):
            pid = r.get("player_id")
            if pd.isna(pid):
                return r.get("team")
            for s in reversed(_seasons):
                o = order.get((int(pid), s))
                if o:
                    return o[-1]
            return r.get("team")
    else:
        primary = load_player_season_primary_team()

        def _cur(r):
            pid = r.get("player_id")
            t = primary.get((int(pid), key)) if pd.notna(pid) else None
            return t or r.get("team")

    df["team"] = df.apply(_cur, axis=1)
    return df


@st.cache_data(show_spinner=False, ttl=3600)
def load_team_rosters() -> dict:
    """{(season:str, team): set(player_id)} — who suited up for each team each
    season (any team they appeared for). Built from the chronological order map;
    used for within-team ranks on the player-detail page."""
    out = {}
    for (pid, sn), teams in load_player_season_team_order().items():
        for t in teams:
            out.setdefault((sn, t), set()).add(int(pid))
    return out


@st.cache_data(show_spinner=False, ttl=3600)
def load_zone_pooled() -> pd.DataFrame:
    """Pooled OZI / DZI / NZI / TZI (0–100 index, 50 = position-group average)
    from zone_index100/pooled_{forwards,defense}.csv. Name-keyed (a `_pos_group`
    column is added so the merge to NFI is on (player_name, pos-group) — this
    guards the rare same-name / different-position case, e.g. the two Sebastian
    Ahos). See build_zone_index100.py for the 50=average rescale."""
    frames = []
    for pos_file, grp in (("forwards", "F"), ("defense", "D")):
        fp = ADJ / "zone_index100" / f"pooled_{pos_file}.csv"
        if not fp.exists():
            continue
        d = pd.read_csv(fp)
        keep = [c for c in ("player_name", "OZI", "DZI", "NZI", "TZI")
                if c in d.columns]
        d = d[keep].copy()
        d["_pos_group"] = grp
        frames.append(d)
    if not frames:
        return pd.DataFrame()
    z = pd.concat(frames, ignore_index=True)
    return z.drop_duplicates(subset=["player_name", "_pos_group"], keep="first")


@st.cache_data(show_spinner=False, ttl=3600)
def load_zone_2yr() -> pd.DataFrame:
    """2-year (2024-25 + 2025-26) pooled OZI/DZI/NZI/TZI (0–100 index, 50 =
    position-group average) from zone_index100/2yr_{forwards,defense}.csv.
    Name-keyed, so the merge mirrors load_zone_pooled exactly: on
    (player_name, _pos_group). The 2yr index is recentred on the 2yr pool's own
    per-position average (not carried over from the 4-yr pool)."""
    frames = []
    for pos_file, grp in (("forwards", "F"), ("defense", "D")):
        fp = ADJ / "zone_index100" / f"2yr_{pos_file}.csv"
        if not fp.exists():
            continue
        d = pd.read_csv(fp)
        keep = [c for c in ("player_name", "OZI", "DZI", "NZI", "TZI")
                if c in d.columns]
        d = d[keep].copy()
        d["_pos_group"] = grp
        frames.append(d)
    if not frames:
        return pd.DataFrame()
    z = pd.concat(frames, ignore_index=True)
    return z.drop_duplicates(subset=["player_name", "_pos_group"], keep="first")


def _load_ratings_files(scope: str) -> pd.DataFrame:
    """Player Ratings (EV 5v5) for one scope, name-keyed on (player_name,
    _pos_group) like the zone loaders. `Rating` is a 0-100 index (~50 =
    position-group average); `Rating Tier` is Elite/Middle/Poor. Built by
    Elites/scripts/2026_08/build_player_ratings.py. scope in
    {"pooled","2yr","2022-23",...,"2025-26"}."""
    frames = []
    for pos_file, grp in (("forwards", "F"), ("defense", "D")):
        fp = RATINGS_DIR / f"{scope}_{pos_file}.csv"
        if not fp.exists():
            continue
        d = pd.read_csv(fp)
        keep = [c for c in ("player_name", "Rating", "Tier") if c in d.columns]
        d = d[keep].rename(columns={"Rating": "Elite Rating", "Tier": "Elite Rating Tier"})
        d = d.drop_duplicates("player_name", keep="first")
        d["_pos_group"] = grp
        frames.append(d)
    if not frames:
        return pd.DataFrame()
    r = pd.concat(frames, ignore_index=True)
    return r.drop_duplicates(subset=["player_name", "_pos_group"], keep="first")


@st.cache_data(show_spinner=False, ttl=3600)
def load_ratings_pooled() -> pd.DataFrame:
    """4-yr (2022-2026) pooled Player Ratings."""
    return _load_ratings_files("pooled")


@st.cache_data(show_spinner=False, ttl=3600)
def load_ratings_2yr() -> pd.DataFrame:
    """2-yr (2024-2026) pooled Player Ratings."""
    return _load_ratings_files("2yr")


@st.cache_data(show_spinner=False, ttl=3600)
def load_ratings_per_season(season: str) -> pd.DataFrame:
    """Single-season Player Ratings (files named '2024-25' etc.)."""
    return _load_ratings_files(SEASON_DISPLAY.get(season, season))


@st.cache_data(show_spinner=False, ttl=3600)
def load_ratings_all_seasons() -> pd.DataFrame:
    """Long per-season Player Ratings frame (season, player_name, _pos_group,
    Rating, Rating Tier) across PROFILE_SEASONS — for the per-player drill-in."""
    out = []
    for ssn in PROFILE_SEASONS:
        d = _load_ratings_files(SEASON_DISPLAY.get(ssn, ssn))
        if d.empty:
            continue
        d = d.copy()
        d["season"] = ssn
        out.append(d)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


_CTX_REN = {"vsEliteF": "Elite Exposure F%", "vsEliteD": "Elite Exposure D%",
            "vsElite": "Elite Exposure%", "vsMid": "Mid Exposure%", "vsEasy": "Easy Exposure%",
            "EliteSupport": "Elite Support%",
            "xGFvsElite": "Elite xGF%", "xGFvsMid": "Mid xGF%", "xGFvsEasy": "Easy xGF%",
            "ixG60": "Elite ixG", "ixgMid60": "Mid ixG", "ixgEasy60": "Easy ixG"}


def _load_ctx_files(scope: str) -> pd.DataFrame:
    """Elite Context (same-season quality-of-competition / support) for one scope,
    name-keyed on (player_name, _pos_group) like the zone/ratings loaders. Built by
    Elites/scripts/2026_08/build_elite_context.py. Three exposure buckets
    (vs elite forwards / vs elite D / vs elite full-strength, all >=1 elite & 0 poor)
    + Elite Support% (>=1 elite teammate) + Elite xGF% (on-ice xGF in the
    full-strength shifts). Values are 0-100."""
    frames = []
    for pos_file, grp in (("forwards", "F"), ("defense", "D")):
        fp = ELITE_CTX_DIR / f"{scope}_{pos_file}.csv"
        if not fp.exists():
            continue
        d = pd.read_csv(fp)
        keep = ["player_name"] + [c for c in _CTX_REN if c in d.columns]
        d = d[keep].rename(columns=_CTX_REN)
        d = d.drop_duplicates("player_name", keep="first")
        d["_pos_group"] = grp
        frames.append(d)
    if not frames:
        return pd.DataFrame()
    c = pd.concat(frames, ignore_index=True)
    return c.drop_duplicates(subset=["player_name", "_pos_group"], keep="first")


@st.cache_data(show_spinner=False, ttl=3600)
def load_ctx_pooled() -> pd.DataFrame:
    return _load_ctx_files("pooled")


@st.cache_data(show_spinner=False, ttl=3600)
def load_ctx_2yr() -> pd.DataFrame:
    return _load_ctx_files("2yr")


@st.cache_data(show_spinner=False, ttl=3600)
def load_ctx_per_season(season: str) -> pd.DataFrame:
    return _load_ctx_files(SEASON_DISPLAY.get(season, season))


_PPPK_COLS = ["player_name", "PP Rating", "PP Tier", "PK Rating",
              "PK ci_low", "PK ci_high", "PK Flag"]


def _load_pppk_files(scope: str) -> pd.DataFrame:
    """Special-teams ratings (PP Rating + PK liability) for one scope, name-keyed
    on (player_name, _pos_group). PP Rating is a 0-100 rating (higher = better);
    PK is asymmetric -- only the liability side is reliable, so PK Rating is a
    plain signed number and PK Flag ('Confirmed/Repeat Liability') carries the
    meaning. Per-season only (no pooled). Built by build_pp_pk_app.py."""
    frames = []
    for pos_file, grp in (("forwards", "F"), ("defense", "D")):
        fp = PPPK_DIR / f"{scope}_{pos_file}.csv"
        if not fp.exists():
            continue
        d = pd.read_csv(fp)
        keep = [c for c in _PPPK_COLS if c in d.columns]
        d = d[keep].drop_duplicates("player_name", keep="first")
        d["_pos_group"] = grp
        frames.append(d)
    if not frames:
        return pd.DataFrame()
    p = pd.concat(frames, ignore_index=True)
    return p.drop_duplicates(subset=["player_name", "_pos_group"], keep="first")


@st.cache_data(show_spinner=False, ttl=3600)
def load_pppk_per_season(season: str) -> pd.DataFrame:
    return _load_pppk_files(SEASON_DISPLAY.get(season, season))


@st.cache_data(show_spinner=False, ttl=3600)
def load_pppk_all_seasons() -> pd.DataFrame:
    """Long per-season PP/PK frame across PROFILE_SEASONS for the drill-in."""
    out = []
    for ssn in PROFILE_SEASONS:
        d = _load_pppk_files(SEASON_DISPLAY.get(ssn, ssn))
        if d.empty:
            continue
        d = d.copy()
        d["season"] = ssn
        out.append(d)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


@st.cache_data(show_spinner=False, ttl=3600)
def load_pppk_pooled(scope_key: str) -> pd.DataFrame:
    """Pooled PP/PK for the multi-season leaderboard scopes (no pooled source
    files exist — PP/PK is built per-season — so aggregate the per-season files):
    PP/PK Rating = mean across the scope's seasons; PP Tier recomputed within the
    pooled position group; PK Flag = Repeat Liability if flagged in >=2 seasons,
    else Confirmed if flagged in >=1, else blank. Name-keyed on (player_name,
    _pos_group), matching the ratings/ctx pooled merges."""
    allp = load_pppk_all_seasons()
    if allp.empty:
        return pd.DataFrame()
    seasons = (POOLED_2YR_SEASONS if scope_key == "pooled_2yr" else POOLED_SEASONS)
    allp = allp[allp["season"].astype(str).isin(seasons)]
    if allp.empty:
        return pd.DataFrame()
    g = allp.groupby(["player_name", "_pos_group"], dropna=False)
    out = g.agg(**{"PP Rating": ("PP Rating", "mean"),
                   "PK Rating": ("PK Rating", "mean")}).reset_index()
    out["PP Rating"] = out["PP Rating"].round(1)
    out["PK Rating"] = out["PK Rating"].round(2)
    _liab = allp["PK Flag"].isin(["Confirmed Liability", "Repeat Liability"])
    _n = (allp[_liab].groupby(["player_name", "_pos_group"]).size()
          .rename("_nflag").reset_index())
    out = out.merge(_n, on=["player_name", "_pos_group"], how="left")
    out["PK Flag"] = np.where(out["_nflag"].fillna(0) >= 2, "Repeat Liability",
                              np.where(out["_nflag"].fillna(0) >= 1,
                                       "Confirmed Liability", ""))
    # PP Tier: top 15% / next 55% / bottom 30% within the pooled position group.
    out["PP Tier"] = "Middle"
    for _grp, _idx in out.groupby("_pos_group").groups.items():
        _p = out.loc[_idx, "PP Rating"].rank(pct=True)
        out.loc[_idx[_p >= 0.85], "PP Tier"] = "Elite"
        out.loc[_idx[_p <= 0.30], "PP Tier"] = "Poor"
    out.loc[out["PP Rating"].isna(), "PP Tier"] = ""
    return out[["player_name", "_pos_group", "PP Rating", "PP Tier",
                "PK Rating", "PK Flag"]]


@st.cache_data(show_spinner=False, ttl=3600)
def load_ctx_all_seasons() -> pd.DataFrame:
    """Long per-season Elite Context frame (season, player_name, _pos_group + the
    5 metric cols) across PROFILE_SEASONS, for the per-player trend / Trade line."""
    out = []
    for ssn in PROFILE_SEASONS:
        d = _load_ctx_files(SEASON_DISPLAY.get(ssn, ssn))
        if d.empty:
            continue
        d = d.copy()
        d["season"] = ssn
        out.append(d)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def _qg_pooled(qg: pd.DataFrame) -> pd.DataFrame:
    """Career-pooled QG: rates = total quality games / total qualifying GP."""
    if qg.empty:
        return qg
    # QG-flag rates (xG/NFI/RelxG/RelNFI _QG) pool by ratio-of-sums on their
    # count/qual_GP denominators. RelxG_pct is a per-60 rate with no count
    # denominator, so it pools by TOI-weighted mean (weights = TOI_total_sec) —
    # the same method _aggregate_nfi_pooled uses for RelNFI_pct.
    aggs = dict(
        GP=("GP", "sum"),
        qualifying_GP=("qualifying_GP", "sum"),
        _xc=("xG_QG_count", "sum"), _xq=("xG_qual_GP", "sum"),
        _nc=("NFI_QG_count", "sum"), _nq=("NFI_qual_GP", "sum"),
    )
    _has_rel = {"RelxG_QG_count", "RelxG_qual_GP",
                "RelNFI_QG_count", "RelNFI_qual_GP"}.issubset(qg.columns)
    if _has_rel:
        aggs.update(_rxc=("RelxG_QG_count", "sum"), _rxq=("RelxG_qual_GP", "sum"),
                    _rnc=("RelNFI_QG_count", "sum"), _rnq=("RelNFI_qual_GP", "sum"))
    g = qg.groupby("player_id").agg(**aggs).reset_index()
    g["xG_QG_pct"] = np.where(g["_xq"] > 0, g["_xc"] / g["_xq"], np.nan)
    g["NFI_QG_pct"] = np.where(g["_nq"] > 0, g["_nc"] / g["_nq"], np.nan)
    out_cols = ["player_id", "GP", "qualifying_GP", "xG_QG_pct", "NFI_QG_pct"]
    if _has_rel:
        g["RelxG_QG_pct"] = np.where(g["_rxq"] > 0, g["_rxc"] / g["_rxq"], np.nan)
        g["RelNFI_QG_pct"] = np.where(g["_rnq"] > 0, g["_rnc"] / g["_rnq"], np.nan)
        out_cols += ["RelxG_QG_pct", "RelNFI_QG_pct"]
    # RelxG_pct / RelxG_F_pct / RelxG_A_pct — TOI-weighted means of per-season
    # values (no count denominator), mirroring _aggregate_nfi_pooled's RelNFI_pct.
    for _rc in ("RelxG_pct", "RelxG_F_pct", "RelxG_A_pct"):
        if {_rc, "TOI_total_sec"}.issubset(qg.columns):
            t = qg[["player_id", _rc, "TOI_total_sec"]].copy()
            t[_rc] = pd.to_numeric(t[_rc], errors="coerce")
            t["w"] = pd.to_numeric(t["TOI_total_sec"], errors="coerce")
            t = t[t[_rc].notna() & (t["w"] > 0)]
            t["_num"] = t[_rc] * t["w"]
            rx = t.groupby("player_id").agg(_num=("_num", "sum"),
                                            _den=("w", "sum")).reset_index()
            rx[_rc] = np.where(rx["_den"] > 0, rx["_num"] / rx["_den"], np.nan)
            g = g.merge(rx[["player_id", _rc]], on="player_id", how="left")
            out_cols.append(_rc)
    return g[out_cols]


@st.cache_data(show_spinner=False, ttl=3600)
def load_as_counts() -> pd.DataFrame:
    """Per-(player_id, season) building blocks for raw attack/suppress per-60.

    Source: NFI/output/player_counts_by_state_zone_per_season.csv (Gate D).
    Keep ES, zone in {CNFI, MNFI}; sum on-ice for/against attempts per
    (player_id, season). ES TOI is per-(player, season, state) — identical
    across the zone rows — so it's taken once (`first`), NOT summed over zones.
    Returns counts + ES TOI (additive) so any scope's rate is the correct
    ratio-of-sums: sum(counts) / sum(ES TOI) * 60.
    """
    fp = REPO_ROOT / "NFI" / "output" / "player_counts_by_state_zone_per_season.csv"
    if not fp.exists():
        return pd.DataFrame()
    df = pd.read_csv(fp)
    df = df[(df["state"] == "ES") & (df["zone"].isin(["CNFI", "MNFI"]))].copy()
    if df.empty:
        return pd.DataFrame()
    df["season"] = df["season"].astype(str)
    g = df.groupby(["player_id", "season"]).agg(
        # Fenwick (blocks excluded) — the raw NFI-A/60 / NFI-S/60 source. The
        # _att (Corsi) columns are still present but the NFI definition is
        # Fenwick; see the matching fix in script 03's per-season writer.
        for_att=("onice_for_fen", "sum"),
        ag_att=("onice_ag_fen", "sum"),
        es_toi_min=("toi_min", "first"),   # ES TOI constant across CNFI/MNFI rows
    ).reset_index()
    return g


def _as_rates(scope_key: str) -> pd.DataFrame:
    """Raw attack/suppress per-60 for one scope, by ratio-of-sums.

    scope_key is the SEASON_KEY value: "pooled" (4yr 2022-26, EXCLUDES 2021-22),
    "pooled_2yr" (2024-26), or a single-season string like "20252026". Counts
    and ES TOI are summed across the scope's seasons, then divided — pooling on
    rates would be wrong; pooling on counts+TOI is correct.
    """
    g = load_as_counts()
    if g.empty:
        return pd.DataFrame()
    if scope_key == "pooled":
        sub = g[g["season"].isin(POOLED_SEASONS)]            # 4yr, no 2021-22
    elif scope_key == "pooled_2yr":
        sub = g[g["season"].isin(POOLED_2YR_SEASONS)]        # 2024-25 + 2025-26
    else:
        sub = g[g["season"] == scope_key]                    # single season
    if sub.empty:
        return pd.DataFrame()
    agg = sub.groupby("player_id").agg(
        for_att=("for_att", "sum"), ag_att=("ag_att", "sum"),
        es_toi_min=("es_toi_min", "sum"),
    ).reset_index()
    ok = agg["es_toi_min"] > 0
    agg["NFI_A_rate"] = np.where(ok, agg["for_att"] / agg["es_toi_min"] * 60.0, np.nan)
    agg["NFI_S_rate"] = np.where(ok, agg["ag_att"] / agg["es_toi_min"] * 60.0, np.nan)
    return agg[["player_id", "NFI_A_rate", "NFI_S_rate"]]


# ---------------------------------------------------------------------------
# Per-situation engine (Data/player_situation_onice.csv + _toi.csv)
#   Built by NFI/scripts/build_situation_onice.py — per (player, season,
#   game_type, situation) on-ice + individual counts. The situation toggle rolls
#   the granular skater-matchups into display buckets and derives the full
#   possession/xG/individual suite by ratio-of-sums (sum counts / sum TOI).
# ---------------------------------------------------------------------------
SITUATION_BUCKETS: dict[str, list[str] | None] = {
    "All situations": None,           # every matchup
    "5v5": ["5v5"],
    "PP": ["5v4", "5v3", "4v3"],      # man-advantage (player's own team up)
    "PK": ["4v5", "3v5", "3v4"],      # shorthanded
    "4v4": ["4v4"],
    "3v3": ["3v3"],
}
# Buckets where the bespoke 5v5-native families (RelNFI/QG/Zone) still apply
# as-is. Outside this, those columns are shown labeled "5v5" or as N/A.
_SIT_IS_5V5 = "5v5"


@st.cache_data(show_spinner=False, ttl=3600)
def load_situation_onice() -> pd.DataFrame:
    fp = REPO_ROOT / "Data" / "player_situation_onice.csv"
    if not fp.exists():
        return pd.DataFrame()
    return pd.read_csv(fp, dtype={"season": str})


@st.cache_data(show_spinner=False, ttl=3600)
def load_player_ccg() -> pd.DataFrame:
    """Chaos Created Goals per (player_id, season, game_type, situation) — a
    player's shot followed by a TEAMMATE goal within 0-30s (rebounds included).
    Built by Zones/scripts/build_ccg_by_season.py. Same granular situation
    labels as player_situation_onice.csv so it rolls into the same buckets."""
    fp = REPO_ROOT / "Data" / "player_ccg_by_season.csv"
    if not fp.exists():
        return pd.DataFrame()
    return pd.read_csv(fp, dtype={"season": str})


@st.cache_data(show_spinner=False, ttl=3600)
def load_team_ccg() -> pd.DataFrame:
    """Team-level Chaos Created Goals per (team, season, game_type, situation)."""
    fp = REPO_ROOT / "Data" / "team_ccg_by_season.csv"
    if not fp.exists():
        return pd.DataFrame()
    return pd.read_csv(fp, dtype={"season": str})


def _situation_toggle_state() -> str:
    """Shared situation-scope toggle (set by the widget in render_players, read
    wherever the per-situation suite is built this run — same shared-session
    pattern as _pdo_toggle_state). Defaults to 5v5 (the app's native basis)."""
    s = st.session_state.get("g_situation", "5v5")
    return s if s in SITUATION_BUCKETS else "5v5"


def _allsit_toi(scope_key: str, playoffs: bool = False) -> pd.DataFrame:
    """Per-player TOTAL all-situations TOI (sum over every situation) for one
    scope, by ratio-of-sums. This is the correct denominator for NHL EDGE
    all-situations totals (speed bursts, distance) — the NFI toi_min is ES-only
    and silently inflated EDGE per-60 rates for special-teams players."""
    df = load_situation_onice()
    if df.empty:
        return pd.DataFrame()
    df = df[df["game_type"] == ("playoff" if playoffs else "regular")]
    seasons = _situation_seasons(scope_key, playoffs)
    if seasons is not None:
        df = df[df["season"].isin(seasons)]
    if df.empty:
        return pd.DataFrame()
    g = df.groupby("player_id")["toi_min"].sum().reset_index()
    return g.rename(columns={"toi_min": "allsit_toi_min"})


def _situation_seasons(scope_key: str, playoffs: bool) -> list[str] | None:
    """Seasons included for a scope_key; None means 'all seasons in file'
    (used for the pooled playoff view)."""
    if playoffs:
        return None
    if scope_key == "pooled":
        return list(POOLED_SEASONS)
    if scope_key == "pooled_2yr":
        return list(POOLED_2YR_SEASONS)
    return [scope_key]


# internal count columns produced by the engine
_SIT_COUNTS = ["CF", "FF", "xGF", "GF", "CA", "FA", "xGA", "GA", "SOGF", "SOGA",
               "xGFs", "xGAs", "iCF", "iFF", "ixG", "iG", "toi_min"]


def _situation_metrics(scope_key: str, bucket_label: str,
                       playoffs: bool = False) -> pd.DataFrame:
    """Per-player possession/xG/individual suite for one scope + situation
    bucket, by ratio-of-sums over the scope's seasons and the bucket's
    matchups. Returns display-named rate/share columns keyed on player_id."""
    df = load_situation_onice()
    if df.empty:
        return pd.DataFrame()
    df = df[df["game_type"] == ("playoff" if playoffs else "regular")]
    seasons = _situation_seasons(scope_key, playoffs)
    if seasons is not None:
        df = df[df["season"].isin(seasons)]
    mats = SITUATION_BUCKETS.get(bucket_label, ["5v5"])
    if mats is not None:
        df = df[df["situation"].isin(mats)]
    if df.empty:
        return pd.DataFrame()
    g = df.groupby("player_id")[_SIT_COUNTS].sum().reset_index()
    g = g.merge(df.groupby("player_id")["gp"].max().reset_index(), on="player_id")
    toi = g["toi_min"]
    ok = toi > 0

    def per60(col):
        return np.where(ok, g[col] / toi * 60.0, np.nan)

    def share(f, a):
        d = g[f] + g[a]
        return np.where(d > 0, g[f] / d * 100.0, np.nan)

    # Display names are prefixed "Sit " — ASCII-safe, collision-free with the
    # 5v5 xG family's "xGF/60"/"xGA/60", and a clear signal these follow the
    # situation toggle. sit_TOI/sit_GP kept unprefixed for internal ranking use.
    out = pd.DataFrame({"player_id": g["player_id"]})
    out["sit_TOI"] = toi
    out["sit_GP"] = g["gp"]
    out["Sit TOI/GP"] = np.where(g["gp"] > 0, toi / g["gp"], np.nan)
    out["Sit CF/60"], out["Sit CA/60"] = per60("CF"), per60("CA")
    out["Sit FF/60"], out["Sit FA/60"] = per60("FF"), per60("FA")
    out["Sit xGF/60"], out["Sit xGA/60"] = per60("xGF"), per60("xGA")
    out["Sit GF/60"], out["Sit GA/60"] = per60("GF"), per60("GA")
    out["Sit CF%"], out["Sit FF%"] = share("CF", "CA"), share("FF", "FA")
    out["Sit xGF%"], out["Sit GF%"] = share("xGF", "xGA"), share("GF", "GA")
    out["Sit iCF/60"], out["Sit ixG/60"] = per60("iCF"), per60("ixG")
    out["Sit iG/60"] = per60("iG")
    out["Sit ixG"], out["Sit iG"] = g["ixG"].round(2), g["iG"].astype(int)
    # Dedicated special-teams player value (NST-style): PP offence = xGF/60 +
    # CF/60; PK defence = xGA/60 + CA/60 (lower is better on PK).
    out["Sit PP xGF+CF/60"] = out["Sit xGF/60"] + out["Sit CF/60"]
    out["Sit PK xGA+CA/60"] = out["Sit xGA/60"] + out["Sit CA/60"]
    # PDO (raw luck) = on-ice SH% + SV%, SOG-based, per situation (NST-style)
    _ok_pdo = (g["SOGF"] > 0) & (g["SOGA"] > 0)
    _sh = np.where(g["SOGF"] > 0, g["GF"] / g["SOGF"], np.nan)
    _sv = np.where(g["SOGA"] > 0, 1 - g["GA"] / g["SOGA"], np.nan)
    out["Sit PDO"] = np.where(_ok_pdo, (_sh + _sv) * 100, np.nan)
    # PDOxG = luck NET of expected: (SH% - xSH%) + (SV% - xSV%), SOG-based xG.
    # 0-centred; positive = finishing/goaltending above what xG predicts.
    _xsh = np.where(g["SOGF"] > 0, g["xGFs"] / g["SOGF"], np.nan)
    _xsv = np.where(g["SOGA"] > 0, 1 - g["xGAs"] / g["SOGA"], np.nan)
    out["Sit PDOxG"] = np.where(_ok_pdo, ((_sh - _xsh) + (_sv - _xsv)) * 100, np.nan)
    # raw on-ice counts kept (prefixed, not displayed) for the on/off Rel calc
    for c in ("CF", "CA", "xGF", "xGA"):
        out[f"_sr_{c}"] = g[c].values
    out["_sr_toi"] = toi.values
    # CCG (Chaos Created Goals) — individual: player's shot -> teammate goal in
    # 0-30s. Same ratio-of-sums / situation-bucket flow (per 60 of situation TOI).
    cc = load_player_ccg()
    ccg = np.zeros(len(out))
    if not cc.empty:
        cc = cc[cc["game_type"] == ("playoff" if playoffs else "regular")]
        if seasons is not None:
            cc = cc[cc["season"].isin(seasons)]
        if mats is not None:
            cc = cc[cc["situation"].isin(mats)]
        cser = cc.groupby("player_id")["ccg"].sum()
        ccg = out["player_id"].map(cser).fillna(0.0).to_numpy(dtype=float)
    out["Sit CCG"] = ccg           # total count (non-per-60)
    out["Sit CCG/60"] = np.where(ok, ccg / toi * 60.0, np.nan)
    out["_sr_ccg"] = ccg           # count, for the team-relative leave-one-out
    return out


def _team_situation_raw(scope_key: str, bucket_label: str,
                        playoffs: bool = False) -> pd.DataFrame:
    """Per-team RAW summed on-ice counts for a scope+bucket (for the on/off
    team-without-player baseline). Keyed on 'team'."""
    df = load_team_situation_onice()
    if df.empty:
        return pd.DataFrame()
    df = df[df["game_type"] == ("playoff" if playoffs else "regular")]
    seasons = _situation_seasons(scope_key, playoffs)
    if seasons is not None:
        df = df[df["season"].isin(seasons)]
    mats = SITUATION_BUCKETS.get(bucket_label, ["5v5"])
    if mats is not None:
        df = df[df["situation"].isin(mats)]
    if df.empty:
        return pd.DataFrame()
    g = df.groupby("team")[["CF", "CA", "xGF", "xGA", "toi_min"]].sum().reset_index()
    return g.rename(columns={c: f"_tr_{c}" for c in ("CF", "CA", "xGF", "xGA")}
                    ).rename(columns={"toi_min": "_tr_toi"})


def _add_situation_rel(base: pd.DataFrame, scope_key: str, bucket_label: str,
                       playoffs: bool = False) -> pd.DataFrame:
    """Add per-situation on/off relatives (Sit RelCF% / Sit RelxGF%) =
    player's on-ice share minus the SAME team's share with the player OFF.
    Computed only where the without-player split is clean (single team,
    non-traded); traded players and multi-team pooled scopes -> NaN, since a
    single season-team total can't isolate the player's off-ice context there.
    Mirrors the existing 5v5 RelNFI's on/off definition, per situation.

    Also computes Sit Rel-CCG = the player's CCG/60 minus their TEAMMATES'
    CCG/60 (leave-one-out team environment, same scope+situation) — the same
    team-relative that isolates individual signal from linemate quality on the
    CCG leaderboard. Independent of the on/off CF/xGF rel below."""
    if (not base.empty and "team" in base.columns and "Sit CCG/60" in base.columns
            and "_sr_ccg" in base.columns and "sit_TOI" in base.columns):
        tg = base.groupby("team").agg(_tccg=("_sr_ccg", "sum"),
                                      _ttoi=("sit_TOI", "sum")).reset_index()
        base = base.merge(tg, on="team", how="left")
        wo_ccg = base["_tccg"] - base["_sr_ccg"]
        wo_toi = base["_ttoi"] - base["sit_TOI"]
        env = np.where(wo_toi > 0, 60.0 * wo_ccg / wo_toi, np.nan)   # teammates' /60
        base["Sit Rel-CCG/60"] = np.where(base["sit_TOI"] > 0,
                                          base["Sit CCG/60"] - env, np.nan)
        # count relative: actual CCG minus what a teammate-rate skater would
        # produce in this player's ice time (env/60 * TOI).
        _exp = env / 60.0 * base["sit_TOI"]
        base["Sit Rel-CCG"] = np.where(base["sit_TOI"] > 0, base["_sr_ccg"] - _exp,
                                       np.nan)
        base = base.drop(columns=["_tccg", "_ttoi", "_sr_ccg"], errors="ignore")

    need = [f"_sr_{c}" for c in ("CF", "CA", "xGF", "xGA")] + ["_sr_toi"]
    if base.empty or "team" not in base.columns or not all(c in base.columns for c in need):
        return base.drop(columns=[c for c in base.columns
                                  if c.startswith("_sr_") or c.startswith("_tr_")],
                         errors="ignore")
    tr = _team_situation_raw(scope_key, bucket_label, playoffs)
    if tr.empty:
        return base
    base = base.merge(tr, on="team", how="left")
    wo_cf = base["_tr_CF"] - base["_sr_CF"]
    wo_ca = base["_tr_CA"] - base["_sr_CA"]
    wo_xgf = base["_tr_xGF"] - base["_sr_xGF"]
    wo_xga = base["_tr_xGA"] - base["_sr_xGA"]
    wo_toi = base["_tr_toi"] - base["_sr_toi"]
    valid = ((wo_toi > 1) & (wo_cf >= 0) & (wo_ca >= 0) & (wo_xgf >= 0)
             & (wo_xga >= 0) & (base["_sr_toi"] > 0))

    def _share(f, a):
        d = f + a
        return np.where(d > 0, f / d * 100.0, np.nan)

    p_cf = _share(base["_sr_CF"], base["_sr_CA"])
    p_xgf = _share(base["_sr_xGF"], base["_sr_xGA"])
    w_cf = _share(wo_cf, wo_ca)
    w_xgf = _share(wo_xgf, wo_xga)
    base["Sit RelCF%"] = np.where(valid, p_cf - w_cf, np.nan)
    base["Sit RelxGF%"] = np.where(valid, p_xgf - w_xgf, np.nan)
    return base.drop(columns=[c for c in base.columns
                              if c.startswith("_tr_") or c.startswith("_sr_")])


@st.cache_data(show_spinner=False, ttl=3600)
def load_team_situation_onice() -> pd.DataFrame:
    fp = REPO_ROOT / "Data" / "team_situation_onice.csv"
    if not fp.exists():
        return pd.DataFrame()
    return pd.read_csv(fp, dtype={"season": str})


_TEAM_SIT_COUNTS = ["CF", "FF", "xGF", "GF", "CA", "FA", "xGA", "GA", "toi_min"]


def _team_situation_metrics(scope_key: str, bucket_label: str,
                            playoffs: bool = False) -> pd.DataFrame:
    """Team-level per-situation possession/xG suite (team analog of
    _situation_metrics), keyed on 'Team'. Ratio-of-sums over the scope's
    seasons and the bucket's matchups."""
    df = load_team_situation_onice()
    if df.empty:
        return pd.DataFrame()
    df = df[df["game_type"] == ("playoff" if playoffs else "regular")]
    seasons = _situation_seasons(scope_key, playoffs)
    if seasons is not None:
        df = df[df["season"].isin(seasons)]
    mats = SITUATION_BUCKETS.get(bucket_label, ["5v5"])
    if mats is not None:
        df = df[df["situation"].isin(mats)]
    if df.empty:
        return pd.DataFrame()
    g = df.groupby("team")[_TEAM_SIT_COUNTS].sum().reset_index()
    toi = g["toi_min"]
    ok = toi > 0

    def per60(c):
        return np.where(ok, g[c] / toi * 60.0, np.nan)

    def share(f, a):
        d = g[f] + g[a]
        return np.where(d > 0, g[f] / d * 100.0, np.nan)

    out = pd.DataFrame({"Team": g["team"]})
    out["Sit TOI"] = toi
    out["Sit CF%"], out["Sit xGF%"] = share("CF", "CA"), share("xGF", "xGA")
    out["Sit GF%"] = share("GF", "GA")
    out["Sit xGF/60"], out["Sit xGA/60"] = per60("xGF"), per60("xGA")
    out["Sit CF/60"], out["Sit CA/60"] = per60("CF"), per60("CA")
    out["Sit GF/60"], out["Sit GA/60"] = per60("GF"), per60("GA")
    out["Sit PP xGF+CF/60"] = out["Sit xGF/60"] + out["Sit CF/60"]
    out["Sit PK xGA+CA/60"] = out["Sit xGA/60"] + out["Sit CA/60"]
    # CCG (Chaos Created Goals) — team's shots -> teammate goals in 0-30s, per 60
    # of situation TOI. Rel-CCG here is vs the LEAGUE average (0-centered), the
    # team analog of the player's team-relative.
    tc = load_team_ccg()
    tccg = np.zeros(len(out))
    if not tc.empty:
        tc = tc[tc["game_type"] == ("playoff" if playoffs else "regular")]
        if seasons is not None:
            tc = tc[tc["season"].isin(seasons)]
        if mats is not None:
            tc = tc[tc["situation"].isin(mats)]
        tser = tc.groupby("team")["ccg"].sum()
        tccg = out["Team"].map(tser).fillna(0.0).to_numpy(dtype=float)
    out["Sit CCG"] = tccg          # team total count (non-per-60)
    out["Sit CCG/60"] = np.where(ok, tccg / toi * 60.0, np.nan)
    _lg_toi = toi[ok].sum()
    _lg = 60.0 * tccg[ok.to_numpy()].sum() / _lg_toi if _lg_toi > 0 else np.nan
    out["Sit Rel-CCG/60"] = out["Sit CCG/60"] - _lg          # vs league /60
    out["Sit Rel-CCG"] = np.where(ok, tccg - _lg / 60.0 * toi, np.nan)  # count vs league
    # PDO / PDOxG (Fenwick basis, matching _team_landscape_frame) so the team
    # Advanced Stats family mirrors the player side.
    _sh = np.where(g["FF"] > 0, g["GF"] / g["FF"] * 100.0, np.nan)
    _sv = np.where(g["FA"] > 0, (1 - g["GA"] / g["FA"]) * 100.0, np.nan)
    out["Sit PDO"] = _sh + _sv
    _exp = (np.where(g["FF"] > 0, g["xGF"] / g["FF"] * 100.0, np.nan)
            + np.where(g["FA"] > 0, (1 - g["xGA"] / g["FA"]) * 100.0, np.nan))
    out["Sit PDOxG"] = out["Sit PDO"] - _exp
    return out


NHL_LOGO = "https://assets.nhle.com/logos/nhl/svg/{}_light.svg"


@st.cache_data(show_spinner=False, ttl=86400)
def _team_logos() -> dict:
    """team abbrev -> base64 data-URI SVG logo. Data URIs render reliably in the
    chart's canvas (no external fetch / CORS), unlike a remote URL. Committed at
    Streamlit/team_logos.json (see the fetch in git history)."""
    import json
    fp = APP_DIR / "team_logos.json" if False else REPO_ROOT / "Streamlit" / "team_logos.json"
    try:
        return json.loads(fp.read_text())
    except Exception:
        return {}


def _team_logo_uri(team: str) -> str:
    return _team_logos().get(str(team), NHL_LOGO.format(team))


def _team_landscape_frame(scope_key: str, bucket_label: str,
                          playoffs: bool = False) -> pd.DataFrame:
    """Team-level frame for the Teams-tab scatter landscape: per-60 rates, the
    for/against shares, and PDO, ratio-of-sums over the scope's seasons and the
    Situation bucket — plus each team's logo URL and OZI/DZI from the zone data.
    One row per team."""
    df = load_team_situation_onice()
    if df.empty:
        return pd.DataFrame()
    df = df[df["game_type"] == ("playoff" if playoffs else "regular")]
    seasons = _situation_seasons(scope_key, playoffs)
    if seasons is not None:
        df = df[df["season"].isin(seasons)]
    mats = SITUATION_BUCKETS.get(bucket_label, ["5v5"])
    if mats is not None:
        df = df[df["situation"].isin(mats)]
    if df.empty:
        return pd.DataFrame()
    g = df.groupby("team")[_TEAM_SIT_COUNTS].sum().reset_index()
    toi, ok = g["toi_min"], g["toi_min"] > 0
    p60 = lambda c: np.where(ok, g[c] / toi * 60.0, np.nan)
    shr = lambda f, a: np.where(g[f] + g[a] > 0, g[f] / (g[f] + g[a]) * 100.0, np.nan)
    out = pd.DataFrame({"Team": g["team"]})
    out["xGF/60"], out["xGA/60"] = p60("xGF"), p60("xGA")
    out["CF/60"], out["CA/60"] = p60("CF"), p60("CA")
    out["GF/60"], out["GA/60"] = p60("GF"), p60("GA")
    out["xGF%"], out["CF%"], out["GF%"] = shr("xGF", "xGA"), shr("CF", "CA"), shr("GF", "GA")
    # PDO = on-ice shooting% + save% (Fenwick basis, matching the player PDO).
    sh = np.where(g["FF"] > 0, g["GF"] / g["FF"] * 100.0, np.nan)
    sv = np.where(g["FA"] > 0, (1 - g["GA"] / g["FA"]) * 100.0, np.nan)
    out["PDO"] = sh + sv
    # PDOxG = actual PDO minus xG-expected PDO (expected SH% = xGF/FF,
    # expected SV% = 1 - xGA/FA). The team analog of the player PDOxG.
    exp = np.where(g["FF"] > 0, g["xGF"] / g["FF"] * 100.0, np.nan) \
        + np.where(g["FA"] > 0, (1 - g["xGA"] / g["FA"]) * 100.0, np.nan)
    out["PDOxG"] = out["PDO"] - exp
    out["xG%"] = out["xGF%"]   # alias to match the player scatter column name
    out["logo"] = out["Team"].map(lambda t: NHL_LOGO.format(t))
    # Zone tilt (OZI/DZI) from the pooled team-zone data (window-agnostic here).
    tz = load_team_zone()
    if not tz.empty:
        win = _team_zone_window(scope_key)
        tzw = tz[tz["window"] == win][["team", "OZI", "DZI"]].rename(columns={"team": "Team"})
        out = out.merge(tzw, on="Team", how="left")
    return out


# Team EDGE table family — the columns _team_edge_frame produces (also feed the
# EDGE scatters). OZ% higher / DZ% lower = better tilt; speed & bursts higher.
TEAM_EDGE_COLS = ["EDGE OZ%", "EDGE DZ%", "EDGE Top Speed", "EDGE Bursts/60"]


@st.cache_data(show_spinner=False, ttl=3600)
def _team_edge_frame(scope_key: str = "pooled") -> pd.DataFrame:
    """Team-level NHL EDGE aggregate for the Teams-tab EDGE scatters, following
    the season scope. Zone% is games-weighted; TOP SPEED is the AVERAGE of the
    team's skaters' individual max speeds (speed doesn't sum — a mean of maxes
    is the team's typical top-end); bursts are per-game."""
    e = load_edge_player_season()
    if e.empty or "team" not in e.columns:
        return pd.DataFrame()
    seasons = _situation_seasons(scope_key, playoffs=False)
    if seasons is not None:
        e = e[e["season"].astype(str).isin([str(s) for s in seasons])]
    if e.empty:
        return pd.DataFrame()
    e = e.copy()
    gp = pd.to_numeric(e["games_played"], errors="coerce").fillna(0)
    for c in ("oz_time_pct", "dz_time_pct"):
        e[f"_{c}_num"] = pd.to_numeric(e[c], errors="coerce") * gp
    e["_gp"] = gp
    e["_burst"] = pd.to_numeric(e["speed_bursts_over_20mph"], errors="coerce")
    e["_spd"] = pd.to_numeric(e["top_skating_speed_mph"], errors="coerce")
    # Bursts per 60: join all-situations TOI per (player, SEASON) so bursts and
    # TOI align row-by-row. A per-player pooled TOI (summed over the scope) would
    # be duplicated across a player's season rows AND mis-align when EDGE season
    # coverage differs from TOI coverage — both deflated the pooled rate.
    _sit = load_situation_onice()
    if not _sit.empty:
        _sit = _sit[_sit["game_type"] == "regular"]
        if seasons is not None:
            _sit = _sit[_sit["season"].astype(str).isin([str(s) for s in seasons])]
        _toi = (_sit.groupby(["player_id", "season"])["toi_min"].sum().reset_index()
                    .rename(columns={"toi_min": "_toi"}))
        _toi["season"] = _toi["season"].astype(str)
        e = e.copy()
        e["season"] = e["season"].astype(str)
        e = e.merge(_toi, on=["player_id", "season"], how="left")
    else:
        e = e.assign(_toi=np.nan)
    e["_toi"] = pd.to_numeric(e["_toi"], errors="coerce")
    g = e.groupby("team")
    out = pd.DataFrame({"Team": list(g.groups.keys())})
    out["EDGE OZ%"] = (g["_oz_time_pct_num"].sum() / g["_gp"].sum()).reindex(out["Team"]).values
    out["EDGE DZ%"] = (g["_dz_time_pct_num"].sum() / g["_gp"].sum()).reindex(out["Team"]).values
    out["EDGE Top Speed"] = g["_spd"].mean().reindex(out["Team"]).values   # avg of maxes
    _bt = g["_burst"].sum().reindex(out["Team"]).values
    _tt = g["_toi"].sum().reindex(out["Team"]).values
    out["EDGE Bursts/60"] = np.where((_tt > 0) & np.isfinite(_tt), _bt / _tt * 60.0, np.nan)
    out["logo"] = out["Team"].map(lambda t: NHL_LOGO.format(t))
    return out


@st.cache_data(show_spinner=False, ttl=3600)
def _team_goalie_frame(scope_key: str = "pooled") -> pd.DataFrame:
    """Team-aggregated goaltending for the Teams-tab goalie scatters, following
    the season scope (per-season goalie→team from goalie_nfi_gsax_by_season +
    the per-season consistency files). GSAx summed over ES-TOI (backed out from
    GSAx_per60), rates as quality-games ÷ games. One row per team, with a logo."""
    fp = REPO_ROOT / "NFI" / "output" / "goalie_nfi_gsax_by_season.csv"
    if not fp.exists():
        return pd.DataFrame()
    b = pd.read_csv(fp)
    if "team" not in b.columns:
        return pd.DataFrame()
    seasons = _situation_seasons(scope_key, playoffs=False)
    if seasons is not None:
        b = b[b["season"].isin([int(s) for s in seasons])]
    if b.empty:
        return pd.DataFrame()
    # ES-TOI per goalie-season, backed out of the rate (es_toi = GSAx/per60*60);
    # where the rate is ~0, fall back to games * 50 ES-min as a sane weight.
    per60 = b["GSAx_per60"].replace(0, np.nan)
    b["_es_toi"] = np.where(per60.abs() > 0.01, b["GSAx"] / per60 * 60.0, b["games"] * 50.0)
    b["_sv_num"] = b["NFI_save_pct"] * b["total_faced"]

    def _rd(fp_name, cols, ren):
        p = _QC / fp_name
        if not p.exists():
            return None
        d = pd.read_csv(p)
        d["season"] = d["season"].astype(int)
        return d[["goalie_id", "season"] + cols].rename(columns=ren)

    for extra in (
        _rd("qs_gsax_per_season_2022-2026.csv", ["GP", "quality_games", "GSAx_total"],
            {"GP": "qs_gp", "quality_games": "qs_q"}),
        _rd("qnfs_per_season_2022-2026.csv", ["GP", "quality_games"],
            {"GP": "qn_gp", "quality_games": "qn_q"}),
        _rd("qg_savepct_per_season_2022-2026_allsit.csv", ["GP", "QGs_games"],
            {"GP": "sq_gp", "QGs_games": "sq_q"}),
    ):
        if extra is not None:
            b = b.merge(extra, on=["goalie_id", "season"], how="left")

    g = b.groupby("team").sum(numeric_only=True).reset_index().rename(columns={"team": "Team"})
    out = pd.DataFrame({"Team": g["Team"]})
    p60 = lambda n: np.where(g["_es_toi"] > 0, g[n] / g["_es_toi"] * 60.0, np.nan)
    out["NFI-GSAx/60"] = p60("GSAx")
    out["GSAx/60"] = p60("GSAx_total") if "GSAx_total" in g else np.nan
    out["NFI SV%"] = np.where(g["total_faced"] > 0, g["_sv_num"] / g["total_faced"] * 100, np.nan)
    rate = lambda q, gp: np.where(g.get(gp, 0) > 0, g.get(q, np.nan) / g.get(gp, np.nan) * 100, np.nan)
    out["QNFG%"] = rate("qn_q", "qn_gp")
    out["QG%"] = rate("qs_q", "qs_gp")
    out["sQS%"] = rate("sq_q", "sq_gp")
    out["logo"] = out["Team"].map(lambda t: NHL_LOGO.format(t))
    return out


def _team_logo_scatter(df: pd.DataFrame, xcol: str, ycol: str, xtitle: str,
                       ytitle: str, dl_name: str, caption: str,
                       invert_y: bool = False, invert_x: bool = False) -> None:
    """Scatter with each team drawn as its LOGO (Altair mark_image, NHL CDN)
    instead of a dot. invert_x/invert_y flip an axis so 'better' is always
    up/right (e.g. xGA/60 — fewer is better — gets a reversed axis). A faint
    team-colored point sits under each logo so a team is still identifiable if a
    logo fails to load, and it carries the hover tooltip."""
    import altair as alt
    try:
        import shot_charts as _sc
        _tc = lambda t: _sc.team_color(t)[0]
    except Exception:
        _tc = lambda t: "#4C6EF5"   # neutral fallback if the module isn't on path
    d = df.dropna(subset=[xcol, ycol]).copy()
    if d.empty:
        return
    st.caption(caption)
    xdom = _tight_domain(d[xcol], pad_frac=0.12, min_pad=1e-6)
    ydom = _tight_domain(d[ycol], pad_frac=0.12, min_pad=1e-6)
    if invert_x:
        xdom = xdom[::-1]
    if invert_y:
        ydom = ydom[::-1]
    d["_c"] = d["Team"].map(_tc)
    enc_x = alt.X(f"{xcol}:Q", title=xtitle, scale=alt.Scale(domain=xdom, zero=False))
    enc_y = alt.Y(f"{ycol}:Q", title=ytitle, scale=alt.Scale(domain=ydom, zero=False))
    tip = [alt.Tooltip("Team:N"), alt.Tooltip(f"{xcol}:Q", format=".2f"),
           alt.Tooltip(f"{ycol}:Q", format=".2f")]
    base = alt.Chart(d)
    dots = base.mark_circle(size=120, opacity=0.9).encode(
        x=enc_x, y=enc_y, color=alt.Color("_c:N", scale=None, legend=None), tooltip=tip)
    logos = base.mark_image(width=26, height=26).encode(
        x=enc_x, y=enc_y, url="logo:N", tooltip=tip)
    _show_chart(dots + logos, dl_name=dl_name, keep_tooltip=True)


# Compact team Situation column set shown on the Teams tab (kept tight — the
# team table shows every column at once, no family pills).
TEAM_SIT_COLS = ["Sit TOI", "Sit CCG", "Sit CCG/60", "Sit Rel-CCG",
                 "Sit Rel-CCG/60", "Sit PDO", "Sit PDOxG", "Sit CF%", "Sit xGF%",
                 "Sit GF%", "Sit CF/60", "Sit CA/60", "Sit xGF/60", "Sit xGA/60",
                 "Sit GF/60", "Sit GA/60"]

# Display rename for the team table — drop the internal "Sit " prefix so the
# columns read as plain metric names (the Situation filter already labels the
# scope). PP/PK match the player-side "PP Value"/"PK Value".
_TEAM_SIT_DISP = {
    "Sit TOI": "Situation TOI", "Sit CF%": "CF%", "Sit xGF%": "xGF%", "Sit GF%": "GF%",
    "Sit CF/60": "CF/60", "Sit CA/60": "CA/60", "Sit xGF/60": "xGF/60",
    "Sit xGA/60": "xGA/60", "Sit GF/60": "GF/60", "Sit GA/60": "GA/60",
    "Sit CCG": "CCG", "Sit CCG/60": "CCG/60", "Sit Rel-CCG": "Rel-CCG",
    "Sit Rel-CCG/60": "Rel-CCG/60", "Sit PDO": "PDO", "Sit PDOxG": "PDOxG",
    "Sit PP xGF+CF/60": "PP Value", "Sit PK xGA+CA/60": "PK Value",
}


# The situation-aware values REPLACE the older 5v5-only columns under the plain
# names, so there is ONE xG/PDO column set and the Situation filter drives it.
_SIT_UNIFY = {
    # these REPLACE the older 5v5-only columns of the same concept
    "Sit xGF/60": "xGF/60", "Sit xGA/60": "xGA/60", "Sit xGF%": "xG%",
    "Sit PDO": "PDO", "Sit PDOxG": "PDOxG",
    # these are new (no old equivalent) — just drop the "Sit " prefix
    "Sit CF/60": "CF/60", "Sit CA/60": "CA/60", "Sit CF%": "CF%",
    "Sit FF/60": "FF/60", "Sit FA/60": "FA/60", "Sit FF%": "FF%",
    "Sit GF/60": "GF/60", "Sit GA/60": "GA/60", "Sit GF%": "GF%",
    "Sit iCF/60": "iCF/60", "Sit ixG/60": "ixG/60", "Sit iG/60": "iG/60",
    "Sit ixG": "ixG", "Sit iG": "iG",
    "Sit CCG": "CCG", "Sit CCG/60": "CCG/60", "Sit Rel-CCG": "Rel-CCG",
    "Sit Rel-CCG/60": "Rel-CCG/60",
    "Sit RelCF%": "RelCF%", "Sit RelxGF%": "RelxGF%",
    "Sit PP xGF+CF/60": "PP Value", "Sit PK xGA+CA/60": "PK Value",
}
# "Sit TOI/GP" is dropped — the frame already has a TOI/GP column.
_SIT_DROP = ["Sit TOI/GP"]
# The situation-driven columns, under their final plain names (shown in the xG
# family — there is no separate "Situations" family any more).
_SIT_PLAIN = ["CF/60", "CA/60", "CF%", "FF/60", "FA/60", "FF%",
              "GF/60", "GA/60", "GF%", "iCF/60", "ixG/60", "iG/60", "ixG", "iG",
              "RelCF%", "RelxGF%"]


def _unify_situation_xg(base: pd.DataFrame) -> pd.DataFrame:
    """Collapse the duplicate xG/PDO columns: drop the old 5v5-only versions and
    promote the situation-aware ones to the plain names (xGF/60, xG%, PDO, ...).
    Every downstream consumer keeps working — same names, now filter-driven."""
    if base is None or base.empty:
        return base
    base = base.drop(columns=[c for c in _SIT_DROP if c in base.columns],
                     errors="ignore")
    have = {k: v for k, v in _SIT_UNIFY.items() if k in base.columns}
    if not have:
        return base
    base = base.drop(columns=[v for v in have.values() if v in base.columns],
                     errors="ignore")
    return base.rename(columns=have)


_SIT_SPLIT_BUCKETS = ["5v5", "PP", "PK", "4v4", "3v3"]


def _player_situation_table(pid: int, season_label: str | None = None,
                            playoffs: bool = False) -> pd.DataFrame:
    """One drilled player's key on-ice/individual metrics across every situation
    bucket at once (rows = 5v5/PP/PK/4v4/3v3/5v3), for the current scope."""
    key = SEASON_KEY.get(season_label, "pooled") if season_label else "pooled"
    rows = []
    for bucket in _SIT_SPLIT_BUCKETS:
        m = _situation_metrics(key, bucket, playoffs=playoffs)
        if m.empty:
            continue
        r = m[m["player_id"] == int(pid)]
        if not len(r):
            continue
        r = r.iloc[0]
        if not (r["sit_TOI"] > 0):
            continue
        rows.append({
            "Situation": bucket, "TOI": r["sit_TOI"], "TOI/GP": r["Sit TOI/GP"],
            "CF%": r["Sit CF%"], "xGF%": r["Sit xGF%"],
            "xGF/60": r["Sit xGF/60"], "xGA/60": r["Sit xGA/60"],
            "GF/60": r["Sit GF/60"], "iG": r["Sit iG"], "ixG": r["Sit ixG"],
        })
    return pd.DataFrame(rows)


# PDO shot scope — same 5v5-vs-all-situations pattern as the Goalies sQS%
# toggle. Built together in one pass by build_pdo_sog.py.
PDO_SCOPE_FILE = {"5v5": "player_pdo_5v5_per_season.csv",
                   "All situations": "player_pdo_allsit_per_season.csv"}


def _pdo_toggle_state() -> str:
    """Shared PDO shot-scope toggle state (set by the widget in
    render_players, read here so it applies wherever PDO is computed this
    run — same shared-session-state pattern as _qg_toggle_state)."""
    return st.session_state.get("players_pdo_scope", "5v5")


@st.cache_data(show_spinner=False, ttl=3600)
def load_pdo_counts(scope_label: str = "5v5") -> pd.DataFrame:
    """Per-(player_id, season) SOG/goals building blocks for PDO — raw
    shot-events computation (fresh on-ice attribution pass reusing the
    validated 03_onice_attribution_pillars.py logic; see
    NFI/scripts/build_pdo_sog.py). Descriptive only — not a canonical NFI
    metric, no rel/QG. scope_label: '5v5' or 'All situations'."""
    fn = PDO_SCOPE_FILE.get(scope_label, PDO_SCOPE_FILE["5v5"])
    fp = REPO_ROOT / "NFI" / "output" / fn
    if not fp.exists():
        return pd.DataFrame()
    return pd.read_csv(fp, dtype={"season": str})


@st.cache_data(show_spinner=False, ttl=3600)
def load_pdo_counts_playoffs(scope_label: str = "5v5") -> pd.DataFrame:
    """Playoff counterpart of load_pdo_counts — already pooled across all
    playoff games (see NFI/scripts/build_pdo_sog_playoffs.py), one row per
    qualifying player, so no further season aggregation is needed."""
    fn = ("player_pdo_5v5_playoffs.csv" if scope_label == "5v5"
          else "player_pdo_allsit_playoffs.csv")
    fp = REPO_ROOT / "NFI" / "output" / fn
    if not fp.exists():
        return pd.DataFrame()
    return pd.read_csv(fp)


def _pdo_rate_playoffs() -> pd.DataFrame:
    """PDO/PDOxG for the pooled all-playoffs scope — the file is already one
    row per qualifying player (>=200 min 5v5 TOI pooled across every playoff
    game), so this just picks the columns and renames to display names."""
    g = load_pdo_counts_playoffs(_pdo_toggle_state())
    if g.empty:
        return pd.DataFrame()
    return g[["player_id", "pdo", "pdoxg"]].rename(columns={"pdo": "PDO", "pdoxg": "PDOxG"})


def _pdo_rate(scope_key: str) -> pd.DataFrame:
    """PDO for one scope, by ratio-of-sums on SOG/goals — same pooling
    convention as _as_rates. Regular season only (no playoff PDO computed).
    Raw column — no rel, no QG. Shot scope (5v5/all situations) follows the
    shared toggle in _pdo_toggle_state()."""
    g = load_pdo_counts(_pdo_toggle_state())
    if g.empty:
        return pd.DataFrame()
    if scope_key == "pooled":
        sub = g[g["season"].isin(POOLED_SEASONS)]
    elif scope_key == "pooled_2yr":
        sub = g[g["season"].isin(POOLED_2YR_SEASONS)]
    else:
        sub = g[g["season"] == scope_key]
    if sub.empty:
        return pd.DataFrame()
    _agg_kw = dict(
        sog_for=("sog_for", "sum"), goals_for=("goals_for", "sum"),
        sog_against=("sog_against", "sum"), goals_against=("goals_against", "sum"),
    )
    # xgf/xga building blocks exist only if build_pdo_sog.py was rerun with the
    # xG merge — pool them too when present so PDOxG uses the same ratio-of-sums.
    _has_xg = {"xgf", "xga"}.issubset(g.columns)
    if _has_xg:
        _agg_kw.update(xgf=("xgf", "sum"), xga=("xga", "sum"))
    agg = sub.groupby("player_id").agg(**_agg_kw).reset_index()
    ok = (agg["sog_for"] > 0) & (agg["sog_against"] > 0)
    sh = np.where(ok, agg["goals_for"] / agg["sog_for"], np.nan)
    sv = np.where(ok, 1 - agg["goals_against"] / agg["sog_against"], np.nan)
    agg["PDO"] = np.where(ok, (sh + sv) * 100, np.nan)
    out_cols = ["player_id", "PDO"]
    if _has_xg:
        # PDOxG: SH% & SV% net of expected (xG), 0-centered. Positive = finishing
        # / goaltending luck beyond what shot quality predicts.
        x_sh = np.where(ok, agg["xgf"] / agg["sog_for"], np.nan)
        x_sv = np.where(ok, 1 - agg["xga"] / agg["sog_against"], np.nan)
        agg["PDOxG"] = np.where(ok, ((sh - x_sh) + (sv - x_sv)) * 100, np.nan)
        out_cols.append("PDOxG")
    return agg[out_cols]


@st.cache_data(show_spinner=False, ttl=3600)
def load_edge_player_season() -> pd.DataFrame:
    """NHL EDGE per-player-season tracking stats, regular season only —
    descriptive, source-separate from my zone metrics. See edge/README.md
    for scrape methodology and the basis-mismatch caveat vs TZI/NZI/DZI/OZI."""
    fp = EDGE_DIR / "edge_skater_stats.csv"
    if not fp.exists():
        return pd.DataFrame()
    df = pd.read_csv(fp, dtype={"season": str})
    df["player_id"] = df["player_id"].astype("Int64")
    # The feed labels a season with one club, not always the one he played most for.
    _prim = load_player_season_primary_team()
    if _prim and "team" in df.columns:
        df["team"] = [_prim.get((int(p), sn), t) if pd.notna(p) else t
                      for p, sn, t in zip(df["player_id"], df["season"], df["team"])]
    return df


@st.cache_data(show_spinner=False, ttl=3600)
def load_edge_player_playoffs() -> pd.DataFrame:
    """NHL EDGE per-player-PLAYOFF-season tracking stats — same schema as
    load_edge_player_season, source edge_skater_stats_playoffs.csv (pulled by
    the same edge/scripts/pull_edge_stats.py, game_type=3/playoffs)."""
    fp = EDGE_DIR / "edge_skater_stats_playoffs.csv"
    if not fp.exists():
        return pd.DataFrame()
    df = pd.read_csv(fp, dtype={"season": str})
    df["player_id"] = df["player_id"].astype("Int64")
    return df


_EDGE_COLS = ["oz_time_pct", "oz_time_pct_percentile",
              "nz_time_pct", "nz_time_pct_percentile",
              "dz_time_pct", "dz_time_pct_percentile",
              "top_skating_speed_mph", "top_skating_speed_percentile",
              "speed_bursts_over_20mph", "speed_bursts_over_20mph_percentile",
              "distance_skated_miles", "distance_skated_percentile"]

# Raw EDGE column -> display name. Shared by the Player List leaderboard and
# the per-player drill-in trend, so both stay in sync.
_EDGE_REN = {
    "oz_time_pct": "EDGE OZ%", "oz_time_pct_percentile": "EDGE OZ %ile",
    "nz_time_pct": "EDGE NZ%", "nz_time_pct_percentile": "EDGE NZ %ile",
    "dz_time_pct": "EDGE DZ%", "dz_time_pct_percentile": "EDGE DZ %ile",
    "top_skating_speed_mph": "EDGE Top Speed", "top_skating_speed_percentile": "EDGE Speed %ile",
    "speed_bursts_over_20mph": "EDGE Bursts 20+",
    "speed_bursts_over_20mph_percentile": "EDGE Bursts %ile",
    "distance_skated_miles": "EDGE Distance (mi)", "distance_skated_percentile": "EDGE Distance %ile",
    "edge_distance_per60": "EDGE Distance/60",
    "edge_bursts_per60": "EDGE Bursts/60",
}
# Value-only columns (excludes the raw NHL percentile columns) — displayed with
# a computed (league / team) rank bracket instead, same convention as every
# other ranked column in this table.
_EDGE_VALUE_RAW = [c for c in _EDGE_COLS if "percentile" not in c]
# EZI leads the EDGE family (the headline "did they earn their O-zone time"
# metric), then the raw NHL tracking columns, then the per-60 rates. Speed
# bursts and distance are ALL-SITUATIONS totals; both now divide by the
# all-situations TOI (Data/player_situation_onice.csv, summed over every
# situation) — the correct matching denominator (the old ES-only toi_min
# inflated special-teams players). NHL's raw season burst TOTAL is kept too.
_EDGE_VALUE_DISP = (["EZI"] + [_EDGE_REN[c] for c in _EDGE_VALUE_RAW]
                    + ["EDGE Bursts/60", "EDGE Distance/60"])

# EDGE OZ%-scope toggle — the ONLY EDGE stat with an even-strength split from
# NHL is offensive-zone time; NZ%/DZ% have just the one (all-situations)
# number no matter what, since that's all the API publishes for those two.
_EDGE_OZ_SCOPE_COL = {"Even Strength": ("oz_time_pct_ev", "oz_time_pct_ev_percentile"),
                      "All Situations": ("oz_time_pct", "oz_time_pct_percentile")}


def _edge_toggle_state() -> str:
    """Shared EDGE OZ% scope toggle state (set by the widget in
    render_players, read here so it applies wherever EDGE is computed this
    run — same shared-session-state pattern as _pdo_toggle_state). Defaults to
    Even Strength to match the rest of the page (OZI/DZI/NZI/TZI and OZ Start%
    are all strict 5v5) — and, importantly, so EZI compares EDGE OZ time% to
    OZ Start% on the SAME even-strength basis rather than letting power-play
    O-zone time leak into the residual."""
    return st.session_state.get("players_edge_scope", "Even Strength")


def _edge_rate(scope_key: str) -> pd.DataFrame:
    """EDGE tracking columns for one scope. Single seasons return that
    season's row as-is (value + NHL's own percentile). Pooled/2yr views
    return a games_played-weighted average across the player's available
    EDGE seasons, INCLUDING the percentile columns — NHL doesn't expose
    enough to recompute a true multi-season percentile, so a pooled
    percentile here is a descriptive approximation, not NHL's own number.
    Regular season only (matches the scrape; no playoff EDGE wiring here)."""
    g = load_edge_player_season()
    if g.empty:
        return pd.DataFrame()
    g = g.copy()
    _oz_col, _oz_pct_col = _EDGE_OZ_SCOPE_COL[_edge_toggle_state()]
    g["oz_time_pct"] = g[_oz_col]
    g["oz_time_pct_percentile"] = g[_oz_pct_col]
    if scope_key == "pooled":
        sub = g[g["season"].isin(POOLED_SEASONS)].copy()
    elif scope_key == "pooled_2yr":
        sub = g[g["season"].isin(POOLED_2YR_SEASONS)].copy()
    else:
        sub = g[g["season"] == scope_key].copy()
    if sub.empty:
        return pd.DataFrame()
    if scope_key not in ("pooled", "pooled_2yr"):
        return sub[["player_id"] + _EDGE_COLS].drop_duplicates("player_id")
    sub["_w"] = sub["games_played"].clip(lower=1)
    for c in _EDGE_COLS:
        sub[f"_wx_{c}"] = sub[c] * sub["_w"]
    agg = sub.groupby("player_id").agg(
        **{f"_wsum_{c}": (f"_wx_{c}", "sum") for c in _EDGE_COLS},
        _wtot=("_w", "sum"),
    ).reset_index()
    for c in _EDGE_COLS:
        agg[c] = np.where(agg["_wtot"] > 0, agg[f"_wsum_{c}"] / agg["_wtot"], np.nan)
    return agg[["player_id"] + _EDGE_COLS]


def _edge_rate_playoffs() -> pd.DataFrame:
    """EDGE tracking columns pooled across ALL playoff seasons a player
    appears in — games-played-weighted average, same construction as
    _edge_rate('pooled') but sourced from load_edge_player_playoffs()."""
    g = load_edge_player_playoffs()
    if g.empty:
        return pd.DataFrame()
    g = g.copy()
    _oz_col, _oz_pct_col = _EDGE_OZ_SCOPE_COL[_edge_toggle_state()]
    g["oz_time_pct"] = g[_oz_col]
    g["oz_time_pct_percentile"] = g[_oz_pct_col]
    g["_w"] = g["games_played"].clip(lower=1)
    for c in _EDGE_COLS:
        g[f"_wx_{c}"] = g[c] * g["_w"]
    agg = g.groupby("player_id").agg(
        **{f"_wsum_{c}": (f"_wx_{c}", "sum") for c in _EDGE_COLS},
        _wtot=("_w", "sum"),
    ).reset_index()
    for c in _EDGE_COLS:
        agg[c] = np.where(agg["_wtot"] > 0, agg[f"_wsum_{c}"] / agg["_wtot"], np.nan)
    # Raw distance total, summed across playoff seasons — under a DISTINCT
    # name so it doesn't collide with the games-weighted-average
    # "distance_skated_miles" column above (that's the display total, matching
    # regular-season _edge_rate's convention; this _sum column is only for the
    # ratio-of-sum per-60 rate below). Bursts stay as the games-weighted-average
    # raw total in `agg` above — no per-60 rate (see _EDGE_VALUE_DISP comment).
    raw = g.groupby("player_id").agg(
        _dist_sum=("distance_skated_miles", "sum")).reset_index()
    return agg[["player_id"] + _EDGE_COLS].merge(raw, on="player_id", how="left")


def _edge_distance_rate(scope_key: str) -> pd.DataFrame:
    """EDGE distance skated, normalized to a per-60-minutes rate. Computed as a
    ratio-of-sums (sum distance, sum toi_min across the scope's seasons, then
    divide once) rather than games-weighted-averaging the way _edge_rate
    pools its other columns — distance_skated_miles is a season TOTAL, and
    toi_min elsewhere in this app is a season-summed cumulative figure for
    pooled scopes, so averaging the numerator while the denominator stays
    summed would silently understate the pooled rate by roughly 1/N seasons.
    Both EDGE distance and the TOI denominator are now ALL-SITUATIONS
    (Data/player_situation_onice.csv, summed over every situation), fixing the
    old ES-only-TOI mismatch that inflated special-teams players' rates."""
    edge = load_edge_player_season()
    if edge.empty:
        return pd.DataFrame()
    e = edge[["player_id", "season", "distance_skated_miles"]].dropna()
    if scope_key == "pooled":
        e = e[e["season"].isin(POOLED_SEASONS)]
    elif scope_key == "pooled_2yr":
        e = e[e["season"].isin(POOLED_2YR_SEASONS)]
    else:
        e = e[e["season"] == scope_key]
    if e.empty:
        return pd.DataFrame()
    dist = e.groupby("player_id")["distance_skated_miles"].sum().reset_index()
    toi = _allsit_toi(scope_key)
    if toi.empty:
        return pd.DataFrame()
    g = dist.merge(toi, on="player_id", how="inner")
    ok = g["allsit_toi_min"] > 0
    g["edge_distance_per60"] = np.where(
        ok, g["distance_skated_miles"] / g["allsit_toi_min"] * 60.0, np.nan)
    return g[["player_id", "edge_distance_per60"]]


def _edge_bursts_rate(scope_key: str) -> pd.DataFrame:
    """EDGE 20+ mph speed bursts per 60, all-situations (bursts are an
    all-situations season total; denominator is all-situations TOI). Ratio-of-
    sums across the scope's seasons — restores the per-60 burst rate that was
    reverted when only ES-only TOI was available."""
    edge = load_edge_player_season()
    if edge.empty:
        return pd.DataFrame()
    e = edge[["player_id", "season", "speed_bursts_over_20mph"]].dropna()
    if scope_key == "pooled":
        e = e[e["season"].isin(POOLED_SEASONS)]
    elif scope_key == "pooled_2yr":
        e = e[e["season"].isin(POOLED_2YR_SEASONS)]
    else:
        e = e[e["season"] == scope_key]
    if e.empty:
        return pd.DataFrame()
    b = e.groupby("player_id")["speed_bursts_over_20mph"].sum().reset_index()
    toi = _allsit_toi(scope_key)
    if toi.empty:
        return pd.DataFrame()
    g = b.merge(toi, on="player_id", how="inner")
    ok = g["allsit_toi_min"] > 0
    g["edge_bursts_per60"] = np.where(
        ok, g["speed_bursts_over_20mph"] / g["allsit_toi_min"] * 60.0, np.nan)
    return g[["player_id", "edge_bursts_per60"]]


_EZI_MIN_TOI = 200.0   # stability floor on the position-group AVERAGE only


def _add_ezi(base: pd.DataFrame) -> pd.DataFrame:
    """EZI (EDGE Zone Impact) — a 0-100 index (50 = position-group average)
    measuring how much MORE (or less) EDGE offensive-zone TIME a player earns
    than their O-zone faceoff STARTS predict, ADJUSTED for how weakly starts
    actually predict time.

    A naive raw = OZ time% − OZ Start% implicitly assumes starts predict time
    1-for-1. They don't: OZ Start% has a large deployment-driven spread
    (2025-26 std 10.7 F / 7.1 D) while OZ time% barely moves (std≈1.8). An OLS
    fit of OZ time% on OZ Start% (position-group-specific) has a slope of only
    ≈0.07 F / 0.14 D, so the naive difference correlates −0.97 to −0.99 with
    OZ Start% itself: an inverted deployment metric, not a skill residual.

    Fix: raw = OZ time% − (intercept + slope × OZ Start%), i.e. the actual
    regression RESIDUAL, fit separately per position group (least squares,
    OZ Start% as the sole predictor). By construction this residual is
    exactly uncorrelated with OZ Start% (verified: 0.00), so it isolates
    "time beyond what your own starts predict" rather than restating
    deployment. Positive = converts O-zone time beyond what the starts alone
    would suggest; negative = starts aren't converting into time.

    Recentred exactly like OZI/DZI/NZI/TZI: EZI = clip(50 + (raw − position-
    group average raw), 0, 100) — and since OLS residuals average to 0 within
    each fitted group by construction, this recentring step is a no-op on
    the population used to fit the regression; it only matters for making
    the final scale consistent with the other Zone Impact metrics. Requires
    "oz_time_pct" (raw EDGE fraction, pre-rename), "OZ Start%", "position",
    "toi_min" (>=200 ES-min floor on which rows fit the regression, for
    stability); no-ops if the inputs are missing (e.g. playoffs, which has
    no zone-start data)."""
    if not {"oz_time_pct", "OZ Start%", "position", "toi_min"}.issubset(base.columns):
        return base
    base = base.copy()
    oz_time = base["oz_time_pct"] * 100.0
    oz_start = base["OZ Start%"]
    pos_group = np.where(base["position"] == "D", "D", "F")
    floor_ok = base["toi_min"].fillna(0) >= _EZI_MIN_TOI
    ezi = pd.Series(np.nan, index=base.index)
    for grp in ("F", "D"):
        m = (pos_group == grp) & oz_time.notna() & oz_start.notna()
        if not m.any():
            continue
        fit_m = m & floor_ok
        if fit_m.sum() < 10:   # too few points to fit a stable regression
            fit_m = m
        slope, intercept = np.polyfit(oz_start[fit_m], oz_time[fit_m], 1)
        raw = oz_time[m] - (intercept + slope * oz_start[m])   # indexed like m's True rows
        # raw already averages ~0 over the fitting population by OLS
        # construction, but recentre over the SAME floor-qualified subset
        # (not the full group) so the displayed scale matches every other
        # Zone Impact metric's convention exactly.
        grp_avg = raw[fit_m[m]].mean()
        if pd.isna(grp_avg):
            grp_avg = raw.mean()
        ezi.loc[m] = (50.0 + (raw - grp_avg)).clip(0, 100)
    base["EZI"] = ezi.round(1)
    return base


@st.cache_data(show_spinner=False, ttl=3600)
def _load_xg_game(playoffs: bool = False) -> pd.DataFrame:
    """Per-game on-ice xG For/Against + on-ice TOI, from the HockeyROI-xG-derived
    per_player_game file (regular or playoffs)."""
    fn = "per_player_game_playoffs.csv" if playoffs else "per_player_game.csv"
    fp = REPO_ROOT / "Quality_Games" / "output" / fn
    if not fp.exists():
        return pd.DataFrame()
    df = pd.read_csv(fp, usecols=["player_id", "season", "xG_for", "xG_ag", "TOI_on_sec"])
    df["season"] = df["season"].astype(str)
    return df


def _xg_onice_rates(scope_key: str, playoffs: bool = False) -> pd.DataFrame:
    """On-ice xGF/60 and xGA/60 per player for one scope, by
    ratio-of-sums: sum xG-for, xG-against and on-ice TOI across the scope's seasons,
    then rate = xG / TOI * 3600. scope_key: 'pooled', 'pooled_2yr', or a season."""
    df = _load_xg_game(playoffs)
    if df.empty:
        return pd.DataFrame()
    if playoffs:
        sub = df
    elif scope_key == "pooled":
        sub = df[df["season"].isin([str(s) for s in POOLED_SEASONS])]
    elif scope_key == "pooled_2yr":
        sub = df[df["season"].isin([str(s) for s in POOLED_2YR_SEASONS])]
    else:
        sub = df[df["season"] == str(scope_key)]
    if sub.empty:
        return pd.DataFrame()
    g = sub.groupby("player_id").agg(_xgf=("xG_for", "sum"), _xga=("xG_ag", "sum"),
                                     _toi=("TOI_on_sec", "sum")).reset_index()
    ok = g["_toi"] > 0
    g["xGF/60"] = np.where(ok, g["_xgf"] / g["_toi"] * 3600.0, np.nan)
    g["xGA/60"] = np.where(ok, g["_xga"] / g["_toi"] * 3600.0, np.nan)
    # Raw on-ice xG share (xGF% = xGF / (xGF + xGA)) — NOT RelxG%, which is
    # relative to teammates. This is the plain Corsi%-style share, same
    # pattern as NFI% alongside RelNFI%.
    _tot = g["_xgf"] + g["_xga"]
    g["xG%"] = np.where(_tot > 0, g["_xgf"] / _tot * 100.0, np.nan)
    return g[["player_id", "xGF/60", "xGA/60", "xG%"]]


# Quality-Games For/Against split (built by 03_quality_game_for_against.py): the
# share of a player's games where OFFENSE (For) or DEFENSE (Against) was quality,
# for xG and NFI. Display names → source count/qual_GP column stems.
_QG_FA = {"xG-QG-F%": "xG_QG_F", "xG-QG-A%": "xG_QG_A",
          "NFI-QG-A%": "NFI_QG_F", "NFI-QG-S%": "NFI_QG_A",
          # Relative (on/off, team-without-player) counterparts of the four
          # For/Against splits — same 0-1 Quality-Games scale as the raw splits.
          "RelxG-QG-F%": "RelxG_QG_F", "RelxG-QG-A%": "RelxG_QG_A",
          "RelNFI-QG-A%": "RelNFI_QG_F", "RelNFI-QG-S%": "RelNFI_QG_A"}


@st.cache_data(show_spinner=False, ttl=3600)
def load_qg_fa_player(playoffs: bool = False) -> pd.DataFrame:
    fn = "per_player_qg_fa_playoffs.csv" if playoffs else "per_player_qg_fa.csv"
    fp = REPO_ROOT / "Quality_Games" / "output" / fn
    if not fp.exists():
        return pd.DataFrame()
    df = pd.read_csv(fp)
    df["season"] = df["season"].astype(str)
    return df


@st.cache_data(show_spinner=False, ttl=3600)
def load_qg_fa_team(playoffs: bool = False) -> pd.DataFrame:
    fn = "per_team_qg_fa_playoffs.csv" if playoffs else "per_team_qg_fa.csv"
    fp = REPO_ROOT / "Quality_Games" / "output" / fn
    if not fp.exists():
        return pd.DataFrame()
    df = pd.read_csv(fp)
    df["season"] = df["season"].astype(str)
    df["team_abbrev"] = df["team_abbrev"].replace({"ARI": "UTA"})
    return df


def _qg_fa_rates(scope_key: str, playoffs: bool = False) -> pd.DataFrame:
    """Player QG For/Against rates (0-1) for a scope, pooled by ratio-of-sums
    (sum counts / sum qual_GP across the scope's seasons). Columns are already
    display-named (xG-QG-F%, xG-QG-A%, NFI-QG-A%, NFI-QG-S%)."""
    df = load_qg_fa_player(playoffs)
    if df.empty:
        return pd.DataFrame()
    if playoffs:
        sub = df[df["season"] == PLAYOFF_SCOPE] if (df["season"] == PLAYOFF_SCOPE).any() else df
    elif scope_key == "pooled":
        sub = df[df["season"].isin([str(s) for s in POOLED_SEASONS])]
    elif scope_key == "pooled_2yr":
        sub = df[df["season"].isin([str(s) for s in POOLED_2YR_SEASONS])]
    else:
        sub = df[df["season"] == str(scope_key)]
    if sub.empty:
        return pd.DataFrame()
    agg = {}
    for base in _QG_FA.values():
        agg[f"{base}_count"] = (f"{base}_count", "sum")
        agg[f"{base}_qual_GP"] = (f"{base}_qual_GP", "sum")
    g = sub.groupby("player_id").agg(**agg).reset_index()
    out = g[["player_id"]].copy()
    for disp, base in _QG_FA.items():
        q = g[f"{base}_qual_GP"]
        out[disp] = np.where(q > 0, g[f"{base}_count"] / q, np.nan)
    return out


_TEAM_QG_FA = {"team_xG_QG_F_pct": "xG-QG-F%", "team_xG_QG_A_pct": "xG-QG-A%",
               "team_NFI_QG_F_pct": "NFI-QG-A%", "team_NFI_QG_A_pct": "NFI-QG-S%"}


def _team_qg_fa(scope_key: str) -> pd.DataFrame:
    """Team QG For/Against rates (0-1) for a scope, TOI-weighted across the scope's
    seasons (mirrors render_teams' xG-QG%/NFI-QG% pooling). Keyed on 'team'."""
    df = load_qg_fa_team()
    if df.empty:
        return pd.DataFrame()
    if scope_key == "pooled":
        sub = df[df["season"].isin([str(s) for s in POOLED_SEASONS])]
    elif scope_key == "pooled_2yr":
        sub = df[df["season"].isin([str(s) for s in POOLED_2YR_SEASONS])]
    else:
        sub = df[df["season"] == str(scope_key)]
    if sub.empty:
        return pd.DataFrame()
    rows = []
    for t, g in sub.groupby("team_abbrev"):
        w = pd.to_numeric(g["total_team_TOI_min"], errors="coerce").astype(float)
        row = {"team": t}
        for src, disp in _TEAM_QG_FA.items():
            v = pd.to_numeric(g[src], errors="coerce")
            m = v.notna() & (w > 0)
            row[disp] = float(np.average(v[m], weights=w[m])) if m.any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# --- In-tab profiles (Gate F): per-season trends ----------------------------
PROFILE_SEASONS = ["20222023", "20232024", "20242025", "20252026", "20262027"]  # 4yr, excl 2021-22
SEASON_DISPLAY = {"20222023": "2022-23", "20232024": "2023-24",
                  "20242025": "2024-25", "20252026": "2025-26",
                  "20262027": "2026-27"}


@st.cache_data(show_spinner=False, ttl=3600)
def load_zone_per_season(season: str | None = None) -> pd.DataFrame:
    """Per-season OZI/DZI/NZI/TZI (0–100 index, 50 = position-group average),
    name-keyed on (player_name, _pos_group). Each season's index is recentred on
    that season's own per-position average, so 50 always means league-average.

    season=None → long multi-season frame (season, player_name, _pos_group,
    OZI, DZI, NZI, TZI) used by the per-player trend. season="20252026" → just
    that season's rows keyed on (player_name, _pos_group), season column dropped,
    for a single-season leaderboard join (mirrors load_zone_pooled's shape)."""
    sub = ADJ / "zone_index100"
    out = []
    seasons = [season] if season is not None else PROFILE_SEASONS
    for ssn in seasons:
        label = SEASON_DISPLAY.get(ssn, ssn)   # files are named "2024-25" etc.
        for pos_file, grp in (("forwards", "F"), ("defense", "D")):
            fp = sub / f"{label}_{pos_file}.csv"
            if not fp.exists():
                continue
            d = pd.read_csv(fp)
            keep = [c for c in ("player_name", "OZI", "DZI", "NZI", "TZI")
                    if c in d.columns]
            d = d[keep].copy()
            d = d.drop_duplicates("player_name", keep="first")
            d["season"] = ssn
            d["_pos_group"] = grp
            out.append(d)
    if not out:
        return pd.DataFrame()
    full = pd.concat(out, ignore_index=True)
    if season is not None:
        return full.drop(columns=["season"]).reset_index(drop=True)
    return full


@st.cache_data(show_spinner=False, ttl=3600)
def _ccg_season_rel() -> pd.DataFrame:
    """Per (player_id, season) CCG/60 and team-relative Rel-CCG (all situations,
    regular season) for the per-season trend (drill-in + Trade Analyzer). Raw =
    60*ccg / all-situations TOI; Rel = raw minus the player's TEAMMATES' rate
    (leave-one-out over that season's team). Team from the NFI per-season team."""
    cc, oi = load_player_ccg(), load_situation_onice()
    nfi = load_nfi_player()
    if cc.empty or oi.empty or nfi.empty or "team" not in nfi.columns:
        return pd.DataFrame()
    ccg = (cc[cc["game_type"] == "regular"].groupby(["player_id", "season"])["ccg"]
           .sum().reset_index())
    toi = (oi[oi["game_type"] == "regular"].groupby(["player_id", "season"])["toi_min"]
           .sum().reset_index().rename(columns={"toi_min": "toi"}))
    tm = nfi[["player_id", "season", "team"]].copy()
    tm["season"] = tm["season"].astype(str)
    m = toi.merge(ccg, on=["player_id", "season"], how="left").fillna({"ccg": 0})
    m = m.merge(tm, on=["player_id", "season"], how="left")
    m = m[m["toi"] > 0].copy()
    m["CCG"] = m["ccg"]                       # total count (non-per-60)
    m["CCG/60"] = 60.0 * m["ccg"] / m["toi"]
    env = (m.dropna(subset=["team"]).groupby(["season", "team"])
           .agg(_tc=("ccg", "sum"), _tt=("toi", "sum")).reset_index())
    m = m.merge(env, on=["season", "team"], how="left")
    _wo = m["_tt"] - m["toi"]
    _envr = np.where(_wo > 0, 60.0 * (m["_tc"] - m["ccg"]) / _wo, np.nan)  # /60 env
    m["Rel-CCG/60"] = np.where(_wo > 0, m["CCG/60"] - _envr, np.nan)
    m["Rel-CCG"] = np.where(_wo > 0, m["ccg"] - _envr / 60.0 * m["toi"], np.nan)
    return m[["player_id", "season", "CCG", "CCG/60", "Rel-CCG", "Rel-CCG/60"]]


# Leaderboard storage → display names (shared by render_players and the drill-in
# parity pass). RelNFI_F (attack / for) displays as "RelNFI-A%", RelNFI_A
# (suppress / against) as "RelNFI-S%" — labels only, no sign flip.
_PLAYER_DISP_REN = {
    "player_name": "Player", "position": "Pos", "team": "Team", "toi_min": "TOI",
    "NFI_pct": "NFI%", "RelNFI_pct": "RelNFI%",
    "RelNFI_F_pct": "RelNFI-A%", "RelNFI_A_pct": "RelNFI-S%",
    "NFI_A_rate": "NFI-A/60", "NFI_S_rate": "NFI-S/60",
    "xG_QG_pct": "xG-QG%", "NFI_QG_pct": "NFI-QG%",
    "RelNFI_QG_pct": "RelNFI-QG%", "RelxG_QG_pct": "RelxG-QG%",
    "RelxG_pct": "RelxG%", "RelxG_F_pct": "RelxG-F%", "RelxG_A_pct": "RelxG-A%",
}

# Leaderboard columns that rank (#1 = best) and the ones where lower = better.
# Shared by the leaderboard and the drill-in so both rank the same way.
_PLAYER_RANK_COLS = ["NFI%", "RelNFI%", "RelNFI-A%", "RelNFI-S%", "NFI-A/60",
                     "NFI-S/60", "OZI", "DZI", "NZI", "TZI", "Elite Rating", "PP Rating",
                     "Elite Exposure F%", "Elite Exposure D%", "Elite Exposure%",
                     "Elite Support%", "Elite xGF%", "Mid xGF%", "Easy xGF%", *XG_CTX_COLS,
                     "Elite ixG", "Mid ixG", "Easy ixG",
                     "DZ Start%", "NZ FO%", "OZ Start%",
                     "RelNFI-QG%", "NFI-QG%", "RelxG%", "RelxG-QG%", "xG-QG%",
                     "xGF/60", "xGA/60", "RelxG-F%", "RelxG-A%",
                     "xG-QG-F%", "xG-QG-A%", "NFI-QG-A%", "NFI-QG-S%",
                     "CCG", "CCG/60", "Rel-CCG", "Rel-CCG/60"]
# Every column the leaderboard annotates with a rank (box included).
def _lb_ranked_cols() -> list[str]:
    return _PLAYER_RANK_COLS + list(_EDGE_VALUE_DISP) + list(BOX_FAMILY_COLS)


_PLAYER_LOWER = {"NFI-S/60", "xGA/60", "RelxG-A%",
                 "GV", "Hits Taken", "Min Pen", "Maj Pen", "PIM", "FO L"}

# RAPM display columns (net/A/S + the adjacent "… CI" strings) — one pooled value.
_RAPM_DISP_COLS = [c for _n, _a, _s, _raw in RAPM_FAMILIES
                   for c in (_n, f"{_n} CI", _a, f"{_a} CI", _s, f"{_s} CI")]


def _add_rapm_display(df: pd.DataFrame) -> pd.DataFrame:
    """Add the RAPM display columns to a frame carrying the raw rapm export
    columns: numeric net/A/S (2 dp) + an adjacent '… CI' string with the 95%
    interval and markers (● = interval clears zero, ⚠ = collinearity-flagged —
    shares >=65% of 5v5 ice with one teammate; less certain, not lower)."""
    if "nfi_rapm" not in df.columns:
        return df
    df = df.copy()
    _collin = (df["collinearity_flag"].fillna(False).to_numpy()
               if "collinearity_flag" in df.columns else np.zeros(len(df), bool))

    def _rapm_ci(lo, hi, clears, fmt, flag):
        if pd.isna(lo) or pd.isna(hi):
            return ""
        s = f"{'● ' if bool(clears) else ''}{lo:{fmt}}–{hi:{fmt}}"
        return s + (" ⚠" if flag else "")

    for _net, _a, _s, _raw in RAPM_FAMILIES:
        if _raw not in df.columns:
            continue
        for _disp, _rc, _markflag in ((_net, _raw, True), (_a, f"{_raw}_a", False),
                                      (_s, f"{_raw}_s", False)):
            _fmt = ".1f" if _raw == "iti" or _rc == "xg_rapm" else ".2f"
            df[_disp] = pd.to_numeric(df[_rc], errors="coerce").round(2)
            _lo, _hi = df[f"{_rc}_lo"].to_numpy(), df[f"{_rc}_hi"].to_numpy()
            _cz = df[f"{_rc}_clears_zero"].to_numpy()
            df[f"{_disp} CI"] = [
                _rapm_ci(l, h, c, _fmt, bool(fl) and _markflag)
                for l, h, c, fl in zip(_lo, _hi, _cz, _collin)]
    return df


# Per-run memo of the leaderboard frame (display-named) by season + the toggles
# it reads from session state. Module globals reset on every Streamlit rerun, so
# this only dedupes the several per-season builds the drill-in does in one run.
_PFD_MEMO: dict = {}


def _players_frame_disp(season_label: str) -> pd.DataFrame:
    """The leaderboard's own per-player frame for a single-season scope, renamed
    to display names — the source of truth the drill-in mirrors."""
    _k = (season_label, _situation_toggle_state(), _pdo_toggle_state(),
          _edge_toggle_state())
    if _k not in _PFD_MEMO:
        f, _ = _build_players_frame(season_label)
        _PFD_MEMO[_k] = f.rename(columns={**_PLAYER_DISP_REN, **_EDGE_REN}) if not f.empty else f
    return _PFD_MEMO[_k]


def _lb_rank_floor(season_key: str) -> tuple[int, int]:
    """Default leaderboard ranking floor (Min ES TOI, Min GP) for a single season —
    the same defaults the Player List sliders start at."""
    return (200, 20) if season_key == "20262027" else (500, 25)


def _frame_season_ranks(pid: int, same_pos: bool = False, own_team: bool = False) -> dict:
    """Per-season ranks computed exactly like the leaderboard: over the season's
    leaderboard frame, cohort = skaters clearing the default Min TOI / Min GP floor
    (optionally the player's position group, or his own team). A player below the
    floor gets no rank (→ "(UR)"). Returns {col: {season: rank}}."""
    pid = int(pid)
    out: dict = {}
    for ssn in PROFILE_SEASONS:
        f = _players_frame_disp(SEASON_DISPLAY.get(ssn, ssn))
        if f.empty or not (f["player_id"] == pid).any():
            continue
        me = f[f["player_id"] == pid].iloc[0]
        f = f[f["Pos"].isin(["F", "D"])]
        _toi, _gp = _lb_rank_floor(ssn)
        coh = f[(pd.to_numeric(f["TOI"], errors="coerce").fillna(0) >= _toi)
                & (pd.to_numeric(f["GP"], errors="coerce").fillna(0) >= _gp)]
        if same_pos:
            coh = coh[coh["Pos"] == me["Pos"]]
        if own_team:
            coh = coh[coh["Team"] == me["Team"]]
        if not (coh["player_id"] == pid).any():
            for c in _lb_ranked_cols():
                if c in f.columns:
                    out.setdefault(c, {})[ssn] = None
            continue
        for c in _lb_ranked_cols():
            if c not in coh.columns:
                continue
            s = pd.to_numeric(coh[c], errors="coerce")
            r = s.rank(ascending=(c in _PLAYER_LOWER), method="min")
            rv = r[coh["player_id"] == pid]
            out.setdefault(c, {})[ssn] = int(rv.iloc[0]) if len(rv) and pd.notna(rv.iloc[0]) else None
    return out


def _player_trend(pid: int) -> pd.DataFrame:
    """Per-season (2022-23..2025-26, excl 2021-22) metric trend for one
    player_id. CRITICAL: every source's season is normalized to an 8-digit
    STRING before merging (player_fully_adjusted is str, load_as_counts is str,
    QG is str) — a str/int mismatch would silently empty the merge. Ordered
    ascending by season."""
    pid = int(pid)
    nfi = load_nfi_player()
    if nfi.empty:
        return pd.DataFrame()
    p = nfi[nfi["player_id"] == pid].copy()
    if p.empty:
        return pd.DataFrame()
    p["season"] = p["season"].astype(str)
    p = p[p["season"].isin(PROFILE_SEASONS)].copy()
    # Team per season in chronological play order ("EDM / COL" for traded players),
    # falling back to the single NFI team if the order map lacks that season.
    _order = load_player_season_team_order()

    def _team_disp(r):
        teams = _order.get((pid, r["season"]))
        if teams:
            return " / ".join(teams)
        return r["team"] if isinstance(r["team"], str) and r["team"] else None

    p["Team"] = p.apply(_team_disp, axis=1)
    trend = p[["season", "Team", "NFI_pct", "RelNFI_pct", "RelNFI_F_pct", "RelNFI_A_pct"]].rename(
        columns={"NFI_pct": "NFI%", "RelNFI_pct": "RelNFI%",
                 "RelNFI_F_pct": "RelNFI-A%", "RelNFI_A_pct": "RelNFI-S%"})

    # Raw attack/suppress per-60 (ES CNFI+MNFI on-ice for/against) per season.
    g = load_as_counts()
    if not g.empty:
        a = g[g["player_id"] == pid].copy()
        a["season"] = a["season"].astype(str)
        a = a[a["season"].isin(PROFILE_SEASONS)]
        ok = a["es_toi_min"] > 0
        a["NFI-A/60"] = np.where(ok, a["for_att"] / a["es_toi_min"] * 60.0, np.nan)
        a["NFI-S/60"] = np.where(ok, a["ag_att"] / a["es_toi_min"] * 60.0, np.nan)
        trend = trend.merge(a[["season", "NFI-A/60", "NFI-S/60"]], on="season", how="outer")

    # Zone (name-keyed) — resolve this player's (name, pos-group) from the NFI
    # row; Pettersson/Aho split by pos-group, no same-name same-position dupes.
    name = p["player_name"].iloc[0]
    pos_group = "D" if str(p["position"].iloc[0]) == "D" else "F"
    z = load_zone_per_season()
    if not z.empty:
        zz = z[(z["player_name"] == name) & (z["_pos_group"] == pos_group)]
        if not zz.empty:
            zcols = ["season"] + [c for c in ("OZI", "DZI", "NZI", "TZI")
                                  if c in zz.columns]
            trend = trend.merge(zz[zcols], on="season", how="outer")

    # Player Ratings (Rating + Rating Tier), name-keyed per season.
    rat = load_ratings_all_seasons()
    if not rat.empty:
        rr = rat[(rat["player_name"] == name) & (rat["_pos_group"] == pos_group)]
        if not rr.empty:
            rcols = ["season"] + [c for c in ("Elite Rating", "Elite Rating Tier") if c in rr.columns]
            trend = trend.merge(rr[rcols], on="season", how="outer")

    # Special-teams ratings (PP Rating + PK liability), name-keyed per season.
    pppk = load_pppk_all_seasons()
    if not pppk.empty:
        pk = pppk[(pppk["player_name"] == name) & (pppk["_pos_group"] == pos_group)]
        if not pk.empty:
            pcols = ["season"] + [c for c in ("PP Rating", "PP Tier", "PK Rating",
                     "PK ci_low", "PK ci_high", "PK Flag") if c in pk.columns]
            trend = trend.merge(pk[pcols], on="season", how="outer")

    # Advanced Stats — the per-situation possession/individual suite (CF/60, FF%,
    # GF%, ixG, RelCF%, …). The leaderboard has these (via _build_players_frame's
    # situation merge) but the drill-in trend didn't, so they only showed at team
    # level. Reuse the same builder per season (it renames Sit->plain and adds the
    # rel/xG-unify columns) so the drill-in matches the leaderboard. It follows the
    # Situation toggle just like the leaderboard; underlying data is cached (~0.1s).
    _sit_rows = []
    for _sk in PROFILE_SEASONS:
        _bf = _players_frame_disp(SEASON_DISPLAY.get(_sk, _sk))
        if _bf.empty:
            continue
        _r = _bf[_bf["player_id"] == pid]
        if _r.empty:
            continue
        _row = {"season": _sk}
        for _c in _SIT_PLAIN:
            if _c in _r.columns and pd.notna(_r[_c].iloc[0]):
                _row[_c] = _r[_c].iloc[0]
        if len(_row) > 1:
            _sit_rows.append(_row)
    if _sit_rows:
        trend = trend.merge(pd.DataFrame(_sit_rows), on="season", how="outer")

    # Elite Context (name-keyed, same as zone) per season.
    ctx = load_ctx_all_seasons()
    if not ctx.empty:
        cc2 = ctx[(ctx["player_name"] == name) & (ctx["_pos_group"] == pos_group)]
        if not cc2.empty:
            ccols = ["season"] + [c for c in ("Elite Exposure F%", "Elite Exposure D%", "Elite Exposure%",
                     "Elite Support%", "Elite xGF%", "Mid xGF%", "Easy xGF%",
                     "Elite ixG", "Mid ixG", "Easy ixG")
                     if c in cc2.columns]
            trend = trend.merge(cc2[ccols], on="season", how="outer")

    # Quality Games per season.
    qg = load_qg_player_season()
    if not qg.empty:
        q = qg[qg["player_id"] == pid].copy()
        q["season"] = q["season"].astype(str)
        q = q[q["season"].isin(PROFILE_SEASONS)]
        keep = ["season"] + [c for c in ("GP", "NFI_QG_pct", "xG_QG_pct",
                "RelNFI_QG_pct", "RelxG_QG_pct", "RelxG_pct",
                "RelxG_F_pct", "RelxG_A_pct") if c in q.columns]
        q = q[keep].rename(columns={"NFI_QG_pct": "NFI-QG%", "xG_QG_pct": "xG-QG%",
                "RelNFI_QG_pct": "RelNFI-QG%", "RelxG_QG_pct": "RelxG-QG%",
                "RelxG_pct": "RelxG%", "RelxG_F_pct": "RelxG-F%",
                "RelxG_A_pct": "RelxG-A%"})
        trend = trend.merge(q, on="season", how="outer")

    # Quality-Games For/Against per season (xG-QG-F/A%, NFI-QG-F/A%).
    qgfa = load_qg_fa_player()
    if not qgfa.empty:
        qf = qgfa[qgfa["player_id"] == pid].copy()
        qf["season"] = qf["season"].astype(str)
        qf = qf[qf["season"].isin(PROFILE_SEASONS)]
        _fa_ren = {f"{b}_pct": disp for disp, b in _QG_FA.items()}
        _fk = ["season"] + [c for c in _fa_ren if c in qf.columns]
        if len(_fk) > 1:
            trend = trend.merge(qf[_fk].rename(columns=_fa_ren), on="season", how="outer")

    # On-ice xGF/60 and xGA/60 per season.
    xgame = _load_xg_game()
    if not xgame.empty:
        xa = xgame[(xgame["player_id"] == pid)
                   & (xgame["season"].isin(PROFILE_SEASONS))].copy()
        if not xa.empty:
            xg = xa.groupby("season").agg(_xgf=("xG_for", "sum"),
                                          _xga=("xG_ag", "sum"),
                                          _toi=("TOI_on_sec", "sum")).reset_index()
            _ok = xg["_toi"] > 0
            xg["xGF/60"] = np.where(_ok, xg["_xgf"] / xg["_toi"] * 3600.0, np.nan)
            xg["xGA/60"] = np.where(_ok, xg["_xga"] / xg["_toi"] * 3600.0, np.nan)
            _tot = xg["_xgf"] + xg["_xga"]
            xg["xG%"] = np.where(_tot > 0, xg["_xgf"] / _tot * 100.0, np.nan)
            trend = trend.merge(xg[["season", "xGF/60", "xGA/60", "xG%"]],
                                on="season", how="outer")

    # PDO (SOG-based; scope follows the shared 5v5/all-situations toggle) per season.
    pdo_counts = load_pdo_counts(_pdo_toggle_state())
    if not pdo_counts.empty:
        pc = pdo_counts[(pdo_counts["player_id"] == pid)
                         & (pdo_counts["season"].isin(PROFILE_SEASONS))].copy()
        if not pc.empty:
            _pcols = ["season", "pdo"] + (["pdoxg"] if "pdoxg" in pc.columns else [])
            trend = trend.merge(
                pc[_pcols].rename(columns={"pdo": "PDO", "pdoxg": "PDOxG"}),
                on="season", how="outer")

    # CCG / Rel-CCG per season (all situations, regular) for the drill-in + Trade.
    _ccg = _ccg_season_rel()
    if not _ccg.empty:
        _ca = _ccg[_ccg["player_id"] == pid]
        if not _ca.empty:
            trend = trend.merge(
                _ca[["season", "CCG", "CCG/60", "Rel-CCG", "Rel-CCG/60"]],
                on="season", how="outer")

    # NHL EDGE tracking per season (regular season only; see edge/README.md).
    edge_season = load_edge_player_season()
    if not edge_season.empty:
        ea = edge_season[(edge_season["player_id"] == pid)
                          & (edge_season["season"].isin(PROFILE_SEASONS))].copy()
        if not ea.empty:
            _oz_col, _oz_pct_col = _EDGE_OZ_SCOPE_COL[_edge_toggle_state()]
            ea["oz_time_pct"] = ea[_oz_col]
            ea["oz_time_pct_percentile"] = ea[_oz_pct_col]
            # Per-60 EDGE distance rate BEFORE the rename below — same ratio
            # (this player's own season rows) that the league-wide
            # _edge_distance_rate function uses, so the per-season and pooled
            # 2yr-avg rows land on an identical basis. Bursts stay as NHL's
            # raw season total (see _EDGE_VALUE_DISP comment) — no rate here.
            _rate_src = ea[["season", "distance_skated_miles"]].merge(
                p[["season", "toi_min"]], on="season", how="left")
            _ok_toi = _rate_src["toi_min"] > 0
            _rate_src["EDGE Distance/60"] = np.where(
                _ok_toi, _rate_src["distance_skated_miles"] / _rate_src["toi_min"] * 60.0, np.nan)
            ea = ea[["season"] + _EDGE_VALUE_RAW].rename(columns=_EDGE_REN)
            trend = trend.merge(ea, on="season", how="outer")
            trend = trend.merge(
                _rate_src[["season", "EDGE Distance/60"]],
                on="season", how="outer")

    # OZ/DZ Start% — real per-season data (Zones/output/zone_start_per_season.csv).
    _zs = load_zone_start_per_season_raw()
    if not _zs.empty:
        _zsp = _zs[_zs["player_id"] == pid].copy()
        if not _zsp.empty:
            _zsp = _add_zone_start_shares(_zsp)
            trend = trend.merge(_zsp[["season", "OZ Start%", "DZ Start%", "NZ FO%"]],
                                on="season", how="outer")
    for _c in ("DZ Start%", "NZ FO%", "OZ Start%"):
        if _c not in trend.columns:
            trend[_c] = np.nan

    trend = trend[trend["season"].isin(PROFILE_SEASONS)].copy()
    # The raw per-60s (NFI-A/60, NFI-S/60) come from an UNfloored count file, so a
    # season below the NFI build's TOI floor would otherwise show them alone with
    # everything else blank. Blank them too when the season has no NFI data, so a
    # row is all-or-nothing rather than per-60-only.
    if "NFI%" in trend.columns:
        _no_nfi = trend["NFI%"].isna()
        for _c in ("NFI-A/60", "NFI-S/60"):
            if _c in trend.columns:
                trend.loc[_no_nfi, _c] = np.nan
    # Box-score counting stats per season (Box Score family on the drill-in — the
    # per-season counterpart of the leaderboard's box columns). Counts summed,
    # rates recomputed from the sums; PrimP = G + primary assists.
    _bx = load_box_score()
    if not _bx.empty:
        _bx = _bx[(_bx["player_id"] == pid) & (_bx["game_type"] == "regular")].copy()
        _bx["season"] = _bx["season"].astype(str)
        _bx = _bx[_bx["season"].isin(PROFILE_SEASONS)]
        if not _bx.empty:
            _bsum = {c: (c, "sum") for c in _BOX_SUMS if c in _bx.columns and c != "GP"}
            _bg = _bx.groupby("season").agg(**_bsum).reset_index().rename(columns=_BOX_REN)
            if {"G", "Shots"}.issubset(_bg.columns):
                _bg["Shot%"] = np.where(_bg["Shots"] > 0, _bg["G"] / _bg["Shots"] * 100, np.nan)
            if {"FO W", "FO L"}.issubset(_bg.columns):
                _d = _bg["FO W"] + _bg["FO L"]
                _bg["FO%"] = np.where(_d > 0, _bg["FO W"] / _d * 100, np.nan)
            if {"SO G", "SO Att"}.issubset(_bg.columns):
                _bg["SO%"] = np.where(_bg["SO Att"] > 0, _bg["SO G"] / _bg["SO Att"] * 100, np.nan)
            if {"ppGoals", "G"}.issubset(_bg.columns):
                _bg["PPG Share%"] = np.where(_bg["G"] > 0, _bg["ppGoals"] / _bg["G"] * 100, np.nan)
            if {"PPP", "ppGoals", "A"}.issubset(_bg.columns):
                _ppa = _bg["PPP"] - _bg["ppGoals"]
                _bg["PPA Share%"] = np.where(_bg["A"] > 0, _ppa / _bg["A"] * 100, np.nan)
            if {"G", "A1"}.issubset(_bg.columns):
                _bg["PrimP"] = _bg["G"] + _bg["A1"]
            _bkeep = ["season"] + [c for c in BOX_FAMILY_COLS if c in _bg.columns]
            trend = trend.merge(_bg[_bkeep], on="season", how="outer")

    # Leaderboard parity: the per-family sources above can differ from what the
    # leaderboard shows (situation-aware xG/CCG vs 5v5-only per-game sums, EDGE
    # rates/EZI only built there, …). Each season's row is overwritten with that
    # season's LEADERBOARD values for every family column the leaderboard frame
    # carries, so clicking a player shows exactly the numbers in the list. RAPM
    # columns are excluded — they're one pooled value, shown in their own table.
    _lb_rows = []
    for _sk in PROFILE_SEASONS:
        _bf = _players_frame_disp(SEASON_DISPLAY.get(_sk, _sk))
        if _bf.empty or not (_bf["player_id"] == pid).any():
            continue
        _r = _bf[_bf["player_id"] == pid].iloc[0]
        _row = {"season": _sk}
        for _c in _LB_PARITY_COLS:
            if _c in _bf.columns:
                _row[_c] = _r[_c]
        _lb_rows.append(_row)
    if _lb_rows:
        _lb = pd.DataFrame(_lb_rows).set_index("season")
        trend = trend.set_index("season")
        trend = trend.reindex(trend.index.union(_lb.index))
        for _c in _lb.columns:
            if _c not in trend.columns:
                trend[_c] = np.nan
            if not (pd.api.types.is_numeric_dtype(_lb[_c])
                    and pd.api.types.is_numeric_dtype(trend[_c])):
                trend[_c] = trend[_c].astype(object)
            trend.loc[_lb.index, _c] = _lb[_c]
        trend = trend.rename_axis("season").reset_index()

    # RAPM / ITI — one 3-season-pooled estimate, shown on every season row the
    # player played (same value each row, like the leaderboard in every scope).
    _rp = load_rapm_5v5()
    if not _rp.empty and (_rp["player_id"] == pid).any():
        _me = _add_rapm_display(_rp[_rp["player_id"] == pid]).iloc[0]
        _played = trend["GP"].notna() if "GP" in trend.columns else pd.Series(True, index=trend.index)
        for _c in _RAPM_DISP_COLS:
            trend[_c] = np.where(_played, _me[_c], None) if _c.endswith(" CI") \
                else np.where(_played, _me[_c], np.nan)

    # Always show every season 2022-23 → 2025-26 as a row, even ones before the
    # player debuted (blank cells), so the trend table has a consistent shape.
    missing = [s for s in PROFILE_SEASONS if s not in set(trend["season"])]
    if missing:
        trend = pd.concat([trend, pd.DataFrame({"season": missing})], ignore_index=True)
    trend["Season"] = trend["season"].map(SEASON_DISPLAY).fillna(trend["season"])
    return trend.sort_values("season").reset_index(drop=True)


def _league_rank(series, value, lower=False):
    """Competition rank of `value` within the full-league `series` (#1 = best,
    ties share a rank). lower=True → lowest value is best. None if no value."""
    s = pd.to_numeric(series, errors="coerce").dropna()
    if pd.isna(value) or s.empty:
        return None
    better = int((s < value).sum()) if lower else int((s > value).sum())
    return better + 1


def _player_season_ranks(pid: int, same_pos: bool = False, team=None) -> dict:
    """For one player, the per-season rank of each display metric (#1 = best;
    NFI-S/60 lowest = #1). Cohort is all skaters by default, or the player's own
    position group (F or D) when same_pos=True. If `team` is given, the cohort is
    further restricted to that team's roster each season (within-team rank).
    Returns {display_col: {season_str: rank}}."""
    pid = int(pid)
    out = {}
    nfi = load_nfi_player()
    # Player's position group + a player_id→F/D map for sources lacking position.
    pos_group, pos_map = None, {}
    if not nfi.empty:
        _n = nfi.dropna(subset=["player_id"]).copy()
        _pg = np.where(_n["position"].astype(str) == "D", "D", "F")
        pos_map = dict(zip(_n["player_id"].astype(int), _pg))
        pos_group = pos_map.get(pid)
    restrict = same_pos and pos_group is not None

    # Per-season team roster (player_ids + names) for within-team ranks. `team`
    # may be a specific abbrev, or "__own__" to use the player's OWN team(s) that
    # season (union of rosters across teams in a traded season).
    team_pids, team_names = {}, {}
    if team and not nfi.empty:
        _rosters = load_team_rosters()
        _nm = nfi.dropna(subset=["player_id"]).copy()
        _nm["season"] = _nm["season"].astype(str)
        _order = load_player_season_team_order() if team == "__own__" else {}
        _nfi_team = (dict(zip(zip(_nm["player_id"].astype(int), _nm["season"]), _nm["team"]))
                     if team == "__own__" else {})
        for ssn in PROFILE_SEASONS:
            if team == "__own__":
                _ts = _order.get((pid, ssn)) or []
                if not _ts:
                    _t = _nfi_team.get((pid, ssn))
                    _ts = [_t] if isinstance(_t, str) and _t else []
                pids = set().union(*[_rosters.get((ssn, t), set()) for t in _ts]) if _ts else set()
            else:
                pids = _rosters.get((ssn, team), set())
            team_pids[ssn] = pids
            team_names[ssn] = set(
                _nm[(_nm["season"] == ssn)
                    & (_nm["player_id"].astype(int).isin(pids))]["player_name"])

    def _byid(sub, ssn):  # restrict a player_id-keyed cohort to position / team
        if restrict:
            sub = sub[sub["player_id"].astype(int).map(pos_map) == pos_group]
        if team:
            sub = sub[sub["player_id"].astype(int).isin(team_pids.get(ssn, set()))]
        return sub

    if not nfi.empty:
        nfi = nfi.copy()
        nfi["season"] = nfi["season"].astype(str)
        for disp_c, src in (("NFI%", "NFI_pct"), ("RelNFI%", "RelNFI_pct"),
                            ("RelNFI-A%", "RelNFI_F_pct"), ("RelNFI-S%", "RelNFI_A_pct")):
            if src not in nfi.columns:
                continue
            d = {}
            for ssn in PROFILE_SEASONS:
                sub = _byid(nfi[nfi["season"] == ssn], ssn)
                pv = sub.loc[sub["player_id"] == pid, src]
                if len(pv):
                    d[ssn] = _league_rank(sub[src], pv.iloc[0])
            out[disp_c] = d
    g = load_as_counts()
    if not g.empty:
        g = g.copy()
        g["season"] = g["season"].astype(str)
        ok = g["es_toi_min"] > 0
        g["NFI-A/60"] = np.where(ok, g["for_att"] / g["es_toi_min"] * 60.0, np.nan)
        g["NFI-S/60"] = np.where(ok, g["ag_att"] / g["es_toi_min"] * 60.0, np.nan)
        for disp_c, low in (("NFI-A/60", False), ("NFI-S/60", True)):
            d = {}
            for ssn in PROFILE_SEASONS:
                sub = _byid(g[g["season"] == ssn], ssn)
                pv = sub.loc[sub["player_id"] == pid, disp_c]
                if len(pv):
                    d[ssn] = _league_rank(sub[disp_c], pv.iloc[0], lower=low)
            out[disp_c] = d
    z = load_zone_per_season()
    if not z.empty and pos_group is not None:
        prow = nfi[nfi["player_id"] == pid]
        if len(prow):
            name = prow["player_name"].iloc[0]
            for m in ("OZI", "DZI", "NZI", "TZI"):   # kept in the per-season drill-in
                if m not in z.columns:
                    continue
                d = {}
                for ssn in PROFILE_SEASONS:
                    sub = z[z["season"] == ssn]  # all skaters that season
                    if restrict:
                        sub = sub[sub["_pos_group"] == pos_group]
                    if team:
                        sub = sub[sub["player_name"].isin(team_names.get(ssn, set()))]
                    pv = sub.loc[(sub["player_name"] == name)
                                 & (sub["_pos_group"] == pos_group), m]
                    if len(pv) and pd.notna(pv.iloc[0]):
                        d[ssn] = _league_rank(sub[m], pv.iloc[0])
                out[m] = d
    zs = load_zone_start_per_season_raw()
    if not zs.empty:
        zs = _add_zone_start_shares(zs)
        for m in ("OZ Start%", "DZ Start%", "NZ FO%"):
            d = {}
            for ssn in PROFILE_SEASONS:
                sub = _byid(zs[zs["season"] == ssn], ssn)
                pv = sub.loc[sub["player_id"] == pid, m]
                if len(pv) and pd.notna(pv.iloc[0]):
                    d[ssn] = _league_rank(sub[m], pv.iloc[0])
            out[m] = d
    qg = load_qg_player_season()
    if not qg.empty:
        qg = qg.copy()
        qg["season"] = qg["season"].astype(str)
        for disp_c, src in (("NFI-QG%", "NFI_QG_pct"), ("xG-QG%", "xG_QG_pct"),
                            ("RelNFI-QG%", "RelNFI_QG_pct"), ("RelxG-QG%", "RelxG_QG_pct"),
                            ("RelxG%", "RelxG_pct")):
            if src not in qg.columns:
                continue
            d = {}
            for ssn in PROFILE_SEASONS:
                sub = _byid(qg[qg["season"] == ssn], ssn)
                pv = sub.loc[sub["player_id"] == pid, src]
                if len(pv) and pd.notna(pv.iloc[0]):
                    d[ssn] = _league_rank(sub[src], pv.iloc[0])
            out[disp_c] = d
    # Player Ratings family (Elite Rating, Elite Exposure, PP Rating) — name-keyed
    # and ranked within position like Zone Impact. PK Rating is intentionally NOT
    # ranked (asymmetric: the good side is a deployment artifact — see methodology).
    if pos_group is not None:
        _prow = nfi[nfi["player_id"] == pid]
        _nm = _prow["player_name"].iloc[0] if len(_prow) else None
        if _nm:
            for _loader, _mets in (
                    (load_ratings_all_seasons, ["Elite Rating"]),
                    (load_ctx_all_seasons, ["Elite Exposure F%", "Elite Exposure D%", "Elite Exposure%",
                                            "Elite Support%", "Elite xGF%", "Mid xGF%", "Easy xGF%",
                                            "Elite ixG", "Mid ixG", "Easy ixG"]),
                    (load_pppk_all_seasons, ["PP Rating"])):
                _fr = _loader()
                if _fr.empty:
                    continue
                for m in _mets:
                    if m not in _fr.columns:
                        continue
                    d = {}
                    for ssn in PROFILE_SEASONS:
                        sub = _fr[_fr["season"] == ssn]
                        if restrict:
                            sub = sub[sub["_pos_group"] == pos_group]
                        if team:
                            sub = sub[sub["player_name"].isin(team_names.get(ssn, set()))]
                        pv = sub.loc[(sub["player_name"] == _nm)
                                     & (sub["_pos_group"] == pos_group), m]
                        if len(pv) and pd.notna(pv.iloc[0]):
                            d[ssn] = _league_rank(sub[m], pv.iloc[0])
                    out[m] = d

    pdo = load_pdo_counts(_pdo_toggle_state())
    if not pdo.empty:
        pdo = pdo.copy()
        pdo["season"] = pdo["season"].astype(str)
        d = {}
        for ssn in PROFILE_SEASONS:
            sub = _byid(pdo[pdo["season"] == ssn], ssn)
            pv = sub.loc[sub["player_id"] == pid, "pdo"]
            if len(pv) and pd.notna(pv.iloc[0]):
                d[ssn] = _league_rank(sub["pdo"], pv.iloc[0])
        out["PDO"] = d
        if "pdoxg" in pdo.columns:
            dx = {}
            for ssn in PROFILE_SEASONS:
                sub = _byid(pdo[pdo["season"] == ssn], ssn)
                pv = sub.loc[sub["player_id"] == pid, "pdoxg"]
                if len(pv) and pd.notna(pv.iloc[0]):
                    dx[ssn] = _league_rank(sub["pdoxg"], pv.iloc[0])
            out["PDOxG"] = dx
    edge = load_edge_player_season()
    if not edge.empty:
        edge = edge.copy()
        edge["season"] = edge["season"].astype(str)
        _oz_col, _oz_pct_col = _EDGE_OZ_SCOPE_COL[_edge_toggle_state()]
        edge["oz_time_pct"] = edge[_oz_col]
        edge["oz_time_pct_percentile"] = edge[_oz_pct_col]
        for raw_c in _EDGE_VALUE_RAW:
            disp_c = _EDGE_REN[raw_c]
            if raw_c not in edge.columns:
                continue
            d = {}
            for ssn in PROFILE_SEASONS:
                sub = _byid(edge[edge["season"] == ssn], ssn)
                pv = sub.loc[sub["player_id"] == pid, raw_c]
                if len(pv) and pd.notna(pv.iloc[0]):
                    d[ssn] = _league_rank(sub[raw_c], pv.iloc[0])
            out[disp_c] = d
    cc = _ccg_season_rel()   # per (player_id, season): CCG / CCG/60 / rel forms
    if not cc.empty:
        cc = cc.copy()
        cc["season"] = cc["season"].astype(str)
        for m in ("CCG", "CCG/60", "Rel-CCG", "Rel-CCG/60"):
            if m not in cc.columns:
                continue
            d = {}
            for ssn in PROFILE_SEASONS:
                sub = _byid(cc[cc["season"] == ssn], ssn)
                pv = sub.loc[sub["player_id"] == pid, m]
                if len(pv) and pd.notna(pv.iloc[0]):
                    d[ssn] = _league_rank(sub[m], pv.iloc[0])
            out[m] = d
    return out


# Storage→display column map for the appended 2yr pooled row.
_P2YR_MAP = {"NFI%": "NFI_pct", "RelNFI%": "RelNFI_pct", "RelNFI-A%": "RelNFI_F_pct",
             "RelNFI-S%": "RelNFI_A_pct", "NFI-A/60": "NFI_A_rate", "NFI-S/60": "NFI_S_rate",
             "NZI": "NZI", "DZI": "DZI", "OZI": "OZI", "TZI": "TZI",
             "NFI-QG%": "NFI_QG_pct",
             "xG-QG%": "xG_QG_pct", "RelNFI-QG%": "RelNFI_QG_pct",
             "RelxG-QG%": "RelxG_QG_pct", "RelxG%": "RelxG_pct",
             # xG family + QG For/Against — the 2yr frame carries these under their
             # display names (or storage names for RelxG-F/A).
             "RelxG-F%": "RelxG_F_pct", "RelxG-A%": "RelxG_A_pct",
             "xGF/60": "xGF/60", "xGA/60": "xGA/60", "xG%": "xG%",
             "xG-QG-F%": "xG-QG-F%", "xG-QG-A%": "xG-QG-A%",
             "NFI-QG-A%": "NFI-QG-A%", "NFI-QG-S%": "NFI-QG-S%",
             # Relative QG For/Against splits (2yr frame carries display names).
             "RelxG-QG-F%": "RelxG-QG-F%", "RelxG-QG-A%": "RelxG-QG-A%",
             "RelNFI-QG-A%": "RelNFI-QG-A%", "RelNFI-QG-S%": "RelNFI-QG-S%",
             **{c: c for c in XG_CTX_COLS},
             "PDO": "PDO", "PDOxG": "PDOxG",
             "DZ Start%": "DZ Start%", "NZ FO%": "NZ FO%", "OZ Start%": "OZ Start%",
             # EDGE — the 2yr frame carries these under their RAW column names
             # (the display rename only happens in render_players' own table).
             **{disp: raw for raw, disp in _EDGE_REN.items()}}


@st.cache_data(show_spinner=False, ttl=3600)
def _players_2yr_frame() -> pd.DataFrame:
    """The 2-year (2024-26) denominator-based pooled player frame — reused to
    append a '2yr avg' row to the detail/trade trend."""
    f, _ = _build_players_frame("2yr (2024–2026)")
    return f


# RAPM display columns per family (net, CI, A, CI, S, CI) — one pooled value.
_RAPM_COLS_OF = {_raw: [_n, f"{_n} CI", _a, f"{_a} CI", _s, f"{_s} CI"]
                 for _n, _a, _s, _raw in RAPM_FAMILIES}


def _drill_order() -> list[str]:
    """Column order of the per-season drill-in table (and the game log, which
    mirrors it family by family)."""
    share_cols = _RAPM_COLS_OF["nfi_rapm"] + ["RelNFI%", "RelNFI-A%", "RelNFI-S%", "NFI%"]
    rate_cols = ["NFI-A/60", "NFI-S/60"]
    # ITI replaces OZI/DZI/NZI/TZI on the MAIN rankings table, but the per-season
    # drill-in keeps the zone indices as a detailed breakdown (they're per-season;
    # ITI is a single 3-season-pooled number) alongside the faceoff-start shares.
    # ITI (pooled zone-time RAPM) sits right after the faceoff-start shares, then
    # the per-season zone indices as the detailed breakdown.
    zone_cols = (["DZ Start%", "NZ FO%", "OZ Start%"] + _RAPM_COLS_OF["iti"]
                 + ["OZI", "DZI", "NZI", "TZI"])
    # Grouped raw+rel so the table above the charts mirrors the paired bars:
    # each Quality-Games metric sits next to its relative (on/off) counterpart.
    qg_cols = ["NFI-QG%", "RelNFI-QG%", "NFI-QG-A%", "RelNFI-QG-A%",
               "NFI-QG-S%", "RelNFI-QG-S%",
               "xG-QG%", "xG RAPM-QG%", "RelxG-QG%", "xG-QG-F%", "xG RAPM-QG-F%", "RelxG-QG-F%",
               "xG-QG-A%", "xG RAPM-QG-A%", "RelxG-QG-A%"]
    xg_cols = ["xGF/60", "xGA/60", "xG%"] + _RAPM_COLS_OF["xg_rapm"] + ["RelxG%", "RelxG-F%", "RelxG-A%", "PDO", "PDOxG"]
    adv_cols = ["CCG", "CCG/60", "Rel-CCG", "Rel-CCG/60"] + _RAPM_COLS_OF["cg_rapm"]
    rating_cols = ["Elite Rating", "Elite Rating Tier"]   # Player Ratings, lead
    ctx_cols = ["Elite Exposure%", "Elite Exposure F%", "Elite Exposure D%", "Elite Support%",
                "Elite xGF%", "Mid xGF%", "Easy xGF%", *XG_CTX_TIER,
                "Elite ixG", "Mid ixG", "Easy ixG"]
    pppk_cols = ["PP Rating", "PP Tier", "PK Rating", "PK Flag"]   # end of section
    sit_cols = list(_SIT_PLAIN)          # Advanced Stats (situation possession suite)
    edge_cols = _EDGE_VALUE_DISP
    box_cols = list(BOX_FAMILY_COLS)     # Box Score family (per-season counting stats)
    return (rating_cols + qg_cols + adv_cols + xg_cols + share_cols + rate_cols
            + zone_cols + ctx_cols + pppk_cols + sit_cols + edge_cols + box_cols)


def _drill_formats() -> dict:
    """Value formatters for the drill-in table / game log, by display column."""
    _b = {}
    for c in ("NFI%", "NFI-QG%", "xG-QG%", "RelNFI-QG%", "RelxG-QG%",
              "xG-QG-F%", "xG-QG-A%", "NFI-QG-A%", "NFI-QG-S%",
              "RelxG-QG-F%", "RelxG-QG-A%", "RelNFI-QG-A%", "RelNFI-QG-S%", *XG_CTX_QG):
        _b[c] = lambda v: f"{v * 100:.1f}%"
    for c in ("RelNFI%", "RelNFI-A%", "RelNFI-S%", "RelxG%", "RelxG-F%", "RelxG-A%"):
        _b[c] = lambda v: f"{v:+.2f}"
    for c in ("NFI-A/60", "NFI-S/60", "OZI", "DZI", "NZI", "TZI"):
        _b[c] = lambda v: f"{v:.1f}"
    for c in ("DZ Start%", "NZ FO%", "OZ Start%"):
        _b[c] = lambda v: f"{v:.1f}%"
    for c in ("Elite Exposure F%", "Elite Exposure D%", "Elite Exposure%", "Elite Support%",
              "Elite xGF%", "Mid xGF%", "Easy xGF%"):
        _b[c] = lambda v: f"{v:.1f}%"
    for c in ("Elite ixG", "Mid ixG", "Easy ixG"):
        _b[c] = lambda v: f"{v:.2f}"
    _b["Elite Rating"] = lambda v: f"{v:.1f}"
    _b["Elite Rating Tier"] = lambda v: f"{v}"          # string label (Elite/Middle/Poor)
    _b["PP Rating"] = lambda v: f"{v:.1f}"
    _b["PP Tier"] = lambda v: f"{v}"
    _b["PK Rating"] = lambda v: f"{v:+.2f}"
    _b["PK Flag"] = lambda v: f"{v}"
    for c in ("xGF/60", "xGA/60"):
        _b[c] = lambda v: f"{v:.2f}"
    for c in ("xG%", "xG RAPM%", *XG_CTX_TIER):
        _b[c] = lambda v: f"{v:.1f}%"
    _b["PDO"] = lambda v: f"{v:.1f}"
    _b["PDOxG"] = lambda v: f"{v:+.1f}"
    _b["CCG"] = lambda v: f"{v:,.0f}"
    _b["CCG/60"] = lambda v: f"{v:.2f}"
    _b["Rel-CCG"] = lambda v: f"{v:+.1f}"
    _b["Rel-CCG/60"] = lambda v: f"{v:+.2f}"
    # Advanced Stats (situation suite) + EDGE extras — same formats as the leaderboard.
    for c in ("CF/60", "CA/60", "FF/60", "FA/60", "GF/60", "GA/60", "iCF/60", "iG/60"):
        _b[c] = lambda v: f"{v:.1f}"
    for c in ("ixG/60", "ixG"):
        _b[c] = lambda v: f"{v:.2f}"
    for c in ("CF%", "FF%", "GF%"):
        _b[c] = lambda v: f"{v:.1f}%"
    for c in ("RelCF%", "RelxGF%"):
        _b[c] = lambda v: f"{v:+.1f}"
    _b["iG"] = lambda v: f"{v:.0f}"
    _b["EZI"] = lambda v: f"{v:.1f}"
    _b["EDGE Bursts/60"] = lambda v: f"{v:.2f}"
    for c in ("EDGE OZ%", "EDGE OZ% (EV)", "EDGE NZ%", "EDGE DZ%"):
        _b[c] = lambda v: f"{v * 100:.1f}%"
    _b["EDGE Top Speed"] = lambda v: f"{v:.1f} mph"
    _b["EDGE Bursts 20+"] = lambda v: f"{v:.0f}"
    _b["EDGE Distance (mi)"] = lambda v: f"{v:.1f} mi"
    _b["EDGE Distance/60"] = lambda v: f"{v:.2f} mi/60"
    # Box-score counting stats — integers; box-score rates — 1 decimal %. Without
    # these, counts printed as "26.0" and rates (Sh%/FO%/…) printed raw floats with
    # many decimals in the drill-in table.
    for c in ("G", "A1", "A2", "A", "Pts", "PrimP", "PPP", "SHP", "Shots", "GWG",
              "Reb Created", "TK", "GV", "Hits", "Hits Taken", "Blocks", "Min Pen",
              "Maj Pen", "PIM", "Pen Drawn", "SO G", "SO Att", "FO W", "FO L"):
        _b[c] = lambda v: f"{v:,.0f}"
    for c in ("Shot%", "FO%", "SO%", "PPG Share%", "PPA Share%"):
        _b[c] = lambda v: f"{v:.1f}%"
    for c in ("NFI RAPM", "NFI RAPM-A", "NFI RAPM-S", "cG RAPM", "cG RAPM-A", "cG RAPM-S",
              "xG RAPM-A", "xG RAPM-S"):
        _b[c] = lambda v: f"{v:+.2f}"
    for c in ("ITI", "ITI-A", "ITI-S"):
        _b[c] = lambda v: f"{v:+.1f}"
    for c in _RAPM_DISP_COLS:
        if c.endswith(" CI"):
            _b[c] = lambda v: f"{v}"
    return _b


def _player_profile_table(pid: int, same_pos: bool = False, families=None,
                          team=None) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Rank-annotated per-season trend table for a player. Returns
    (display_df, trend, metric_cols): display_df has string cells (value + rank);
    trend is the numeric frame (for charts). Empty display_df if no data.
    same_pos ranks within the player's position group instead of all skaters.
    families: optional list of metric families to show (None/empty = all).
    team: when set, each cell also shows the within-team rank as (league / team)."""
    trend = _player_trend(pid)
    if trend.empty:
        return pd.DataFrame(), trend, []
    metric_cols = [c for c in _drill_order() if c in trend.columns]
    # families is None  -> show every metric (callers that don't filter, e.g.
    #                      the Trade Analyzer).
    # families is []    -> show NO metric columns (nothing selected on the
    #                      Player List: the drill-in stays identity-only).
    if families is not None:
                   # narrow to the selected metric families (a column may belong
                   # to more than one family, e.g. OZ/DZ Start% under both Zone
                   # Impact and EDGE — show it if ANY selected family claims it)
        _fam_of = {}
        for fam, fcols in PLAYER_FAMILY_COLS.items():
            for col in fcols:
                _fam_of.setdefault(col, set()).add(fam)
        _wanted = set(families)
        metric_cols = [c for c in metric_cols if _fam_of.get(c) and _fam_of[c] & _wanted]

    # Per-season rank (cohort per same_pos) appended to each cell. When a team is
    # given, also compute the within-team rank → cells read "(league / team)".
    ranks = _player_season_ranks(pid, same_pos=same_pos)
    team_ranks = _player_season_ranks(pid, same_pos=same_pos, team=team) if team else {}
    # Leaderboard-ranked columns take the leaderboard's own ranks (same frame,
    # same default floor), so the drill-in's (league / team) brackets match it.
    ranks.update(_frame_season_ranks(pid, same_pos=same_pos))
    if team == "__own__":
        team_ranks.update(_frame_season_ranks(pid, same_pos=same_pos, own_team=True))
    _b = _drill_formats()
    _lb_ranked = set(_lb_ranked_cols())
    has_team = "Team" in trend.columns
    has_gp = "GP" in trend.columns
    rows = []
    for _, r in trend.iterrows():
        ssn = r["season"]
        row = {"Season": r["Season"]}
        if has_team:
            row["Team"] = r["Team"] if pd.notna(r["Team"]) else "—"
        if has_gp:
            row["GP"] = f"{int(r['GP'])}" if pd.notna(r["GP"]) else "—"
        for c in metric_cols:
            v = r[c]
            if pd.isna(v):
                row[c] = "—"
            elif c not in _lb_ranked:
                # the leaderboard shows these unranked (labels, PK, PDO, RAPM, …)
                row[c] = _b.get(c, lambda v: f"{v}")(v)
            else:
                txt = _b.get(c, lambda v: f"{v}")(v)
                rk = ranks.get(c, {}).get(ssn)
                if c not in ranks:
                    # Not a ranked metric (the leaderboard shows it unranked too).
                    row[c] = txt
                elif rk is None:
                    # Below that metric's OWN qualifying floor that season (not a
                    # missing value) — mark it explicitly rather than showing a
                    # bare number with no indication it's unranked.
                    row[c] = f"{txt} (UR)"
                elif team:
                    trk = team_ranks.get(c, {}).get(ssn)
                    row[c] = f"{txt} ({rk} / {trk})" if trk is not None else f"{txt} ({rk})"
                else:
                    row[c] = f"{txt} ({rk})"
        rows.append(row)

    # Append a "2yr avg (24-26)" row — the denominator-based 2-season pool, with
    # the same (league / team) rank brackets, ranked within the 2yr cohort.
    _f2 = _players_2yr_frame()
    if not _f2.empty and (_f2["player_id"] == pid).any():
        _pr = _f2[_f2["player_id"] == pid].iloc[0]
        _pos = str(_pr.get("position"))
        _coh = (_f2[_f2["position"] == _pos] if same_pos
                else _f2[_f2["position"].isin(["F", "D"])])
        _t2 = _pr.get("team")
        _tcoh = (_coh[_coh["team"] == _t2] if (team and isinstance(_t2, str)) else None)
        _lower = {"NFI-S/60"}
        r2 = {"Season": "2yr avg (24-26)"}
        if has_team:
            r2["Team"] = _t2 if isinstance(_t2, str) and _t2 else "—"
        if has_gp:
            r2["GP"] = f"{int(_pr['GP'])}" if pd.notna(_pr.get("GP")) else "—"
        for c in metric_cols:
            if c in _RAPM_DISP_COLS:          # pooled — same as every season row
                r2[c] = next((rw[c] for rw in rows if rw.get(c) not in (None, "—")), "—")
                continue
            sc = _P2YR_MAP.get(c)
            v = _pr.get(sc) if sc else None
            if sc is None or pd.isna(v):
                r2[c] = "—"
                continue
            txt = _b.get(c, lambda v: f"{v}")(v)
            if c not in _lb_ranked:
                r2[c] = txt
                continue

            def _rk(fr, _v=v, _c=c, _sc=sc):
                s = pd.to_numeric(fr[_sc], errors="coerce")
                better = (s < _v).sum() if _c in _lower else (s > _v).sum()
                return int(better) + 1
            lg = _rk(_coh)
            if team and _tcoh is not None and len(_tcoh):
                r2[c] = f"{txt} ({lg} / {_rk(_tcoh)})"
            else:
                r2[c] = f"{txt} ({lg})"
        rows.append(r2)

    lead = ["Season"] + (["Team"] if has_team else []) + (["GP"] if has_gp else [])
    return pd.DataFrame(rows, columns=lead + metric_cols), trend, metric_cols


_QG_BAR_METRICS = ["NFI-QG%", "NFI-QG-A%", "NFI-QG-S%", "RelNFI-QG%",
                   "RelNFI-QG-A%", "RelNFI-QG-S%",
                   "xG-QG%", "xG-QG-F%", "xG-QG-A%", "RelxG-QG%",
                   "RelxG-QG-F%", "RelxG-QG-A%"]

# The two paired-bar panels: (concept label, raw QG metric, relative QG metric).
# Each concept renders a Raw+Rel pair grouped together, spaced from the next
# concept. NFI panel and xG panel go side by side.
_QG_PAIR_PANELS = {
    "NFI": [("Attack", "NFI-QG-A%", "RelNFI-QG-A%"),
            ("Suppress", "NFI-QG-S%", "RelNFI-QG-S%"),
            ("Overall", "NFI-QG%", "RelNFI-QG%")],
    "xG": [("For", "xG-QG-F%", "RelxG-QG-F%"),
           ("Against", "xG-QG-A%", "RelxG-QG-A%"),
           ("Overall", "xG-QG%", "RelxG-QG%")],
}
# Flat Raw+Rel-paired metric order per family — used by the Trade Analyzer's
# faceted per-player bar compare so it carries the SAME 12 metrics (incl. the
# relative QG splits) and the same Attack/Suppress/Overall order as the
# single-player drill-in's paired panels.
_QG_BAR_ORDER_NFI = [m for _c, raw, rel in _QG_PAIR_PANELS["NFI"] for m in (raw, rel)]
_QG_BAR_ORDER_XG = [m for _c, raw, rel in _QG_PAIR_PANELS["xG"] for m in (raw, rel)]
_ZONE_BAR_METRICS_ORDER = ["OZI", "DZI", "NZI", "TZI", "EZI"]
_BRAND_DEEP = "#0A1A2F"          # "Hockey" — deeper than the chart navy
_BRAND_ROI = PALETTE["orange"]   # "ROI" — brand orange (#FF6B35)


_BRAND_URL = "hockeyroi.streamlit.app"


# Set by drill-in views so a downloaded chart carries whose data it is (rendered as
# an in-chart title so it's part of the browser's native Save-as-PNG). Reset to None
# on leaderboard views.
_CHART_TITLE = None


def _set_dl_title(name) -> None:
    global _CHART_TITLE
    _CHART_TITLE = str(name) if name else None


def _brand_row(width_px: int = None):
    """A standalone one-row chart carrying the two-colour HockeyROI wordmark + URL,
    right-aligned. vconcat'd beneath multi-panel (faceted/concat) charts so the brand
    is part of the Vega spec — and therefore part of the browser's native Save-as-PNG
    export — the same way single-panel charts get it from the in-plot _brand_layer.
    (Faceted charts can't embed the in-plot version: value-positioned marks don't
    resolve to a panel's coordinates.)"""
    import altair as alt
    W = int(width_px) if width_px else 720
    b = alt.Chart(pd.DataFrame([{"_": 0}]))
    _y_mark = alt.value(16)      # wordmark line
    _y_url = alt.value(31)       # URL line, just beneath

    def _word(text, xpx, align, color, size, yv):
        return b.mark_text(align=align, baseline="bottom", fontSize=size,
                           fontWeight="bold", color=color).encode(
            x=alt.value(xpx), y=yv, text=alt.value(text))

    # Literal pixel x (the row's width is known) — the "width" signal doesn't resolve
    # in a standalone value-only layer, so the wordmark is anchored to W directly.
    h = _word("Hockey", W - 27, "right", _BRAND_DEEP, 12, _y_mark)
    r = _word("ROI", W - 27, "left", _BRAND_ROI, 12, _y_mark)
    u = _word(_BRAND_URL, W, "right", "#7A8694", 10, _y_url)
    return alt.layer(h, r, u).properties(width=W, height=34)


def _brand_layer(lift: int = 6):
    """The HockeyROI footer drawn INSIDE the plot, bottom-right, just ABOVE the
    x-axis, as two stacked right-aligned lines: the two-colour 'HockeyROI' wordmark
    on top, the site URL beneath it. Staying within the plot bounds (y < height)
    means it never distorts the axes (Streamlit's 'fit' autosize only shrinks the
    plot for marks placed BELOW it) and is never clipped — and it's part of the
    Save-as-PNG image. Each glyph gets a white halo (a white-outlined copy drawn
    behind) so it stays legible over dark bars as well as on the white background.
    The wordmark's two words abut at a shared anchor (Hockey right-aligned, ROI
    left-aligned) so 'HockeyROI' has no gap whatever its width. lift: pixels the
    URL (bottom line) sits above the x-axis; the wordmark rides one line higher.
    (Faceted charts can't embed this — value-positioned marks don't resolve to a
    panel's coordinates — so they get the vconcat'd _brand_row instead.)"""
    import altair as alt
    b = alt.Chart(pd.DataFrame([{"_": 0}]))
    _y_url = alt.value(alt.ExprRef(f"height - {int(lift)}"))        # bottom line: URL
    _y_mark = alt.value(alt.ExprRef(f"height - {int(lift) + 14}"))  # line above: wordmark

    def _word(text, x_expr, align, color, size, yv):
        x = alt.value(alt.ExprRef(x_expr))
        halo = b.mark_text(align=align, baseline="bottom", fontSize=size, fontWeight="bold",
                           color="white", stroke="white", strokeWidth=3, opacity=0.9).encode(
            x=x, y=yv, text=alt.value(text))
        fg = b.mark_text(align=align, baseline="bottom", fontSize=size, fontWeight="bold",
                         color=color).encode(x=x, y=yv, text=alt.value(text))
        return halo, fg

    h_h, h_f = _word("Hockey", "width - 27", "right", _BRAND_DEEP, 12, _y_mark)
    r_h, r_f = _word("ROI", "width - 27", "left", _BRAND_ROI, 12, _y_mark)
    u_h, u_f = _word(_BRAND_URL, "width", "right", "#7A8694", 10, _y_url)  # under the mark
    # All halos first (behind), then the crisp coloured glyphs on top.
    return alt.layer(u_h, h_h, r_h, u_f, h_f, r_f)


def _strip_tooltips(obj) -> None:
    """Recursively drop 'tooltip' from every encoding block so charts don't show a
    hover popup (not needed — the Save button is right below)."""
    if isinstance(obj, dict):
        enc = obj.get("encoding")
        if isinstance(enc, dict):
            enc.pop("tooltip", None)
        for v in obj.values():
            _strip_tooltips(v)
    elif isinstance(obj, list):
        for v in obj:
            _strip_tooltips(v)


def _show_chart(chart, dl_name: str, brand_width: int = None, brand_lift: int = 6,
                keep_tooltip: bool = False, brand_embedded: bool = False) -> None:
    """Render a chart with the HockeyROI brand baked INTO the Vega spec, so the
    browser's native "Save as PNG" (the chart's ··· hover menu) carries the brand
    with zero server-side rendering. Non-faceted charts get the two-colour wordmark
    + URL layered inside the plot (bottom-right, just above the x-axis) — it shows
    on-screen AND in a saved PNG without distorting the axes. Faceted/multi-panel
    charts can't embed it that way (value-positioned marks don't resolve to a
    panel's coordinates), so a _brand_row() wordmark is vconcat'd beneath them —
    UNLESS brand_embedded=True, meaning the caller already layered _brand_layer()
    onto one of its own sub-panels, so the footer is skipped to avoid a duplicate.
    brand_lift raises the embedded footer when data crowds the bottom. brand_width
    sizes the vconcat brand row to sit under a fixed-width faceted chart's right
    edge. _CHART_TITLE (set by drill-ins) becomes an in-chart title so a saved
    image names whose data it is. keep_tooltip: most charts strip on-screen
    tooltips, but a chart with no other way to identify a point (e.g. a league-wide
    scatter of unlabeled dots) sets this True so hovering still reveals which is
    which. dl_name is retained as a stable per-chart key hint (no download button
    is rendered — the native menu handles saving)."""
    import altair as alt
    _cd = chart.to_dict()
    _multi = any(k in _cd for k in ("facet", "hconcat", "vconcat", "concat", "repeat"))
    if _multi and not brand_embedded:
        # Can't embed the in-plot wordmark in a faceted/concat chart, so append a
        # brand row beneath the whole thing — still part of the spec, so a native
        # Save-as-PNG includes it. Transparent view stroke drops the border box
        # around the brand row (and matches the panels to the single-chart look).
        disp = alt.vconcat(chart, _brand_row(brand_width),
                           spacing=4).configure_view(stroke=None)
    elif brand_embedded:
        disp = chart                       # caller already layered the wordmark in
    else:
        disp = alt.layer(chart, _brand_layer(brand_lift))
    _on_screen = disp.to_dict()
    # On-screen (and in the native export): strip hover tooltips unless this chart
    # needs them to identify an otherwise-unlabeled point.
    if not keep_tooltip:
        _strip_tooltips(_on_screen)
    # Name whose data it is, as a top-level title (valid on any spec shape) so the
    # saved PNG is self-labeled. Only drill-in views set _CHART_TITLE.
    if _CHART_TITLE:
        _on_screen["title"] = {"text": _CHART_TITLE, "anchor": "start",
                               "fontSize": 15, "color": PALETTE["text"],
                               "fontWeight": "bold", "offset": 8}
    if not _multi:
        # Vega-Lite's default top padding isn't enough room for a titled chart's
        # ascenders at this font size — the SVG renders with overflow:hidden, so
        # without extra padding the top few px of the title's tallest characters
        # get clipped (confirmed via the rendered DOM: title top sat ~7px above
        # the SVG's own top edge).
        _on_screen["padding"] = {"left": 10, "top": 15, "right": 10, "bottom": 10}
    # Render the native "Save as PNG" at 2× so downloads are crisp (not the 1× screen
    # resolution vega-embed defaults to). vega-embed reads export options from the
    # spec's usermeta.embedOptions, so this needs no Streamlit API support and still
    # renders entirely in the browser (zero server cost). Save-as-SVG stays vector.
    _on_screen.setdefault("usermeta", {}).setdefault(
        "embedOptions", {})["scaleFactor"] = 2
    st.vega_lite_chart(_on_screen, width="stretch")


# Diverging gradient: a light tint near the 50% midline → the FULL brand colour
# further out (blue navy above 50%, brand orange below) — same colours as the
# solid version, just softened toward the middle.
_BAR_BLUE_LIGHT, _BAR_BLUE_STRONG = "#BCD0E2", PALETTE["text"]      # → #1B3A5C navy
_BAR_ORG_LIGHT, _BAR_ORG_STRONG = "#FF9D6B", PALETTE["orange"]      # → #FF6B35 orange


def _hex_lerp(c1: str, c2: str, t: float) -> str:
    t = max(0.0, min(1.0, t))
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(a[k] + (b[k] - a[k]) * t):02X}" for k in range(3))


def _bar_color(value: float) -> str:
    """Gradient: closer to the 50% midline → lighter, further → darker; blue above
    50%, orange below. Full saturation at ±20 points (i.e. 30%/70%)."""
    inten = min(1.0, abs(value - 50.0) / 20.0)
    return (_hex_lerp(_BAR_BLUE_LIGHT, _BAR_BLUE_STRONG, inten) if value >= 50
            else _hex_lerp(_BAR_ORG_LIGHT, _BAR_ORG_STRONG, inten))


def _qg_axis_domain(values) -> list:
    vv = [v for v in values if pd.notna(v)]
    if not vv:
        return [30, 70]
    return [min(30, int(np.floor(min(vv))) - 2), max(70, int(np.ceil(max(vv))) + 2)]


def _player_qg_vals(pid: int, trend: pd.DataFrame, label: str) -> dict:
    """The 5 bar metrics (0-100) for one player at a season label or the 2yr row."""
    if label == "2yr avg (24-26)":
        _p2 = _players_2yr_frame()
        _pr = _p2[_p2["player_id"] == int(pid)] if not _p2.empty else _p2
        return {m: (float(_pr[_P2YR_MAP[m]].iloc[0]) * 100
                    if len(_pr) and _P2YR_MAP.get(m) in _pr.columns
                    and pd.notna(_pr[_P2YR_MAP[m]].iloc[0]) else np.nan)
                for m in _QG_BAR_METRICS}
    _tr = trend[trend["Season"].astype(str) == str(label)]
    return {m: (float(_tr[m].iloc[0]) * 100 if len(_tr) and m in _tr.columns
                and pd.notna(_tr[m].iloc[0]) else np.nan) for m in _QG_BAR_METRICS}


# Elite Rating + PP Rating (0-100, 50 = positional average) — already on a
# 0-100 basis in the trend/leaderboard (no ×100 rescale, unlike the QG metrics).
_RATING_BAR_METRICS = ["Elite Rating", "PP Rating"]


def _player_rating_vals(pid: int, trend: pd.DataFrame, label: str) -> dict:
    """Elite Rating + PP Rating for one player at a season label or the 2yr row.
    PP Rating is per-season only, so it comes back NaN on the pooled 2yr row."""
    if label == "2yr avg (24-26)":
        _p2 = _players_2yr_frame()
        _pr = _p2[_p2["player_id"] == int(pid)] if not _p2.empty else _p2
        return {m: (float(_pr[m].iloc[0]) if len(_pr) and m in _pr.columns
                    and pd.notna(_pr[m].iloc[0]) else np.nan)
                for m in _RATING_BAR_METRICS}
    _tr = trend[trend["Season"].astype(str) == str(label)]
    return {m: (float(_tr[m].iloc[0]) if len(_tr) and m in _tr.columns
                and pd.notna(_tr[m].iloc[0]) else np.nan)
            for m in _RATING_BAR_METRICS}


# xGF% by matchup difficulty — the current-year bar (50 = even).
_CTX_XGF_METRICS = ["Easy xGF%", "Mid xGF%", "Elite xGF%"]


def _player_ctx_xgf_vals(pid: int, trend: pd.DataFrame, label: str) -> dict:
    """Easy/Mid/Elite xGF% for one player at a season label (per-season trend);
    the 2yr row isn't in the trend, so it returns NaNs there."""
    _tr = trend[trend["Season"].astype(str) == str(label)]
    return {m: (float(_tr[m].iloc[0]) if len(_tr) and m in _tr.columns
                and pd.notna(_tr[m].iloc[0]) else np.nan)
            for m in _CTX_XGF_METRICS}


# The Zone-Impact-family index metrics for the hard-locked zone bar (0-100
# scale, 50 = position-group average). OZI/DZI/NZI/TZI are already on a 0-100
# basis (unlike the QG metrics, which are stored as 0-1 fractions), so they're
# read straight through with NO ×100 rescale. EZI joins them here too — it's
# the same 0-100/50-avg scale, just EDGE-time-vs-starts instead of PBP-time
# share, so it belongs alongside the others as a 5th lens.
# Zone-bar lenses for the per-season drill-in: the zone indices + EZI. (The MAIN
# rankings table uses ITI instead; these stay in the drill-in as a breakdown.)
_ZONE_BAR_METRICS = ["OZI", "DZI", "NZI", "TZI", "EZI"]


def _player_zone_vals(pid: int, trend: pd.DataFrame, label: str) -> dict:
    """The Zone-Impact-family index values (OZI/DZI/NZI/TZI + EZI, 0-100) for
    one player at a season label or the 2yr row. 50 = league-average for that
    position group. EZI isn't in the per-season trend table (its position-group
    regression fit needs the WHOLE cohort, not a single player's row), so it's
    looked up fresh from the leaderboard frame (_build_players_frame) for the
    matching scope instead — cached, so repeat lookups are cheap. Comes back
    NaN wherever EZI isn't computed (e.g. playoffs — no zone-start data)."""
    if label == "2yr avg (24-26)":
        _p2 = _players_2yr_frame()
        _pr = _p2[_p2["player_id"] == int(pid)] if not _p2.empty else _p2
        return {m: (float(_pr[m].iloc[0])
                    if len(_pr) and m in _pr.columns
                    and pd.notna(_pr[m].iloc[0]) else np.nan)
                for m in _ZONE_BAR_METRICS}
    _tr = trend[trend["Season"].astype(str) == str(label)]
    out = {m: (float(_tr[m].iloc[0]) if len(_tr) and m in _tr.columns
                and pd.notna(_tr[m].iloc[0]) else np.nan)
           for m in _ZONE_BAR_METRICS if m != "EZI"}
    out["EZI"] = np.nan
    if label in SEASON_KEY:
        _b, _ = _build_players_frame(label)
        if not _b.empty and "EZI" in _b.columns:
            _r = _b[_b["player_id"] == int(pid)]
            if len(_r) and pd.notna(_r["EZI"].iloc[0]):
                out["EZI"] = float(_r["EZI"].iloc[0])
    return out


def _pk_line_chart(trend: pd.DataFrame) -> None:
    """Penalty-kill liability over time: PK Rating (signed) per season as a plain
    line vs a 0 baseline. Negative = liability. PK is asymmetric — the positive
    side is a deployment artifact, so it is shown but not graded."""
    import altair as alt
    if "PK Rating" not in trend.columns:
        return
    d = trend[["Season", "PK Rating"]].dropna(subset=["PK Rating"]).copy()
    if d.empty:
        return
    st.caption("**PK liability** — PK Rating (signed) per season. **Negative = "
               "liability**; the positive side is an unreliable deployment artifact, "
               "so it isn't graded.")
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(
        strokeDash=[4, 4], color=PALETTE["text_secondary"]).encode(y="y:Q")
    _c = _CHART_COLORS.get("PK Rating", _CHART_PRIMARY)
    # Fixed -4..+4 axis (not auto-scaled per player) so the size of a season's
    # swing is comparable across players; clip anything beyond the band.
    line = alt.Chart(d).mark_line(
        point=alt.OverlayMarkDef(color=_c), strokeWidth=2.5, color=_c,
        clip=True).encode(
        x=alt.X("Season:N", title=None),
        y=alt.Y("PK Rating:Q", title=None, scale=alt.Scale(domain=[-4, 4])),
        tooltip=["Season:N", alt.Tooltip("PK Rating:Q", format="+.2f")])
    _show_chart(zero + line, dl_name="PK-liability")


def _ctx_scatter_frame(season_label: str) -> pd.DataFrame:
    """Raw Elite Context rows (both positions) for the scope matching the season
    filter — read straight from the files so the scatter has ixG60 + EliteSupport
    regardless of the leaderboard merge."""
    k = SEASON_KEY.get(season_label)
    scope = {"pooled": "pooled", "pooled_2yr": "2yr"}.get(k) or SEASON_DISPLAY.get(k)
    if not scope:
        return pd.DataFrame()
    frames = []
    for pos_file, grp in (("forwards", "F"), ("defense", "D")):
        fp = ELITE_CTX_DIR / f"{scope}_{pos_file}.csv"
        if not fp.exists():
            continue
        d = pd.read_csv(fp)
        d["pos_group"] = grp
        frames.append(d)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    return _assign_scope_team(out, season_label)   # traded -> most-games team


_RAPM_ADJ_NOTE = (" **RAPM-adjusted:** xG corrected for teammates, opponents, score, home ice "
                  "and zone starts.")
_RAPM_NOTE = (f" **xG RAPM%** is 5v5, three seasons pooled ({RAPM_WINDOW}), so it is the same "
              "number in every season view.")


def _rapm_twin(fn, title: str, df: pd.DataFrame, need: tuple, *args, **kw) -> None:
    """The xG RAPM version of an xG scatter, drawn right below the raw one. Skipped
    when the frame has no RAPM values (playoffs)."""
    if not set(need).issubset(df.columns) or df[list(need)].dropna().empty:
        return
    st.markdown(f"<h4 style='color:{PALETTE['text']}; margin-top:1rem;'>{title}</h4>",
                unsafe_allow_html=True)
    fn(df, *args, rapm=True, **kw)


# Per-tier column + label config for the exposure scatters (elite / mid / easy).
_CTX_TIERS = {
    "elite": {"y": "vsElite", "x": "xGFvsElite", "yt": "Elite Exposure %",
              "xt": "Elite xGF%", "word": "elite (≥1 elite, 0 poor)",
              "dl": "Elite-Exposure-scatter"},
    "mid":   {"y": "vsMid", "x": "xGFvsMid", "yt": "Mid Exposure %",
              "xt": "Mid xGF%", "word": "mid (all-middle, or a mix)",
              "dl": "Mid-Exposure-scatter"},
    "easy":  {"y": "vsEasy", "x": "xGFvsEasy", "yt": "Easy Exposure %",
              "xt": "Easy xGF%", "word": "easy (≥1 poor, 0 elite)",
              "dl": "Easy-Exposure-scatter"},
}


def _ctx_scatter(season_label: str, pos_filter: str = "All", team: str = None,
                 only_pids: list = None, eligible_ids: set = None,
                 highlight_name: str = None, tier: str = "elite",
                 rapm: bool = False) -> None:
    """Exposure% (y) × on-ice xGF% (x) for one matchup-difficulty tier
    (elite / mid / easy; 50 = even, so right of the dashed line = winning those
    minutes), coloured by elite teammate support (darker = LESS support).
    League-wide by default; `team` switches to a team-level view (that team's
    players, labelled); `only_pids` (Trade Analyzer) plots just those players but
    with axes scaled to the whole league. Sized to match the app's other scatters."""
    import altair as alt
    cfg = _CTX_TIERS.get(tier, _CTX_TIERS["elite"])
    ycol, xcol = cfg["y"], cfg["x"]
    d_all = _ctx_scatter_frame(season_label)
    if rapm:                # same chart on the RAPM-adjusted xG share
        _rc = f"{cfg['xt'].split()[0]} RAPM xGF%"
        _xr = _xg_ctx_rates(SEASON_KEY.get(season_label, "pooled"))
        if d_all.empty or _xr.empty:
            return
        cfg = {**cfg, "xt": _rc, "dl": cfg["dl"] + "-rapm"}
        xcol = f"{xcol}_rapm"
        d_all = d_all.merge(_xr[["player_id", _rc]].rename(columns={_rc: xcol}),
                            on="player_id", how="left")
    if d_all.empty or not {ycol, xcol, "EliteSupport"}.issubset(d_all.columns):
        return
    if pos_filter in ("F", "D"):
        d_all = d_all[d_all["pos_group"] == pos_filter]
    # League-average exposure% for the horizontal reference line — computed over
    # the WHOLE (position-filtered) season population, before the slider / team
    # filter, so it stays the league mean rather than the shown cohort's.
    _league_exp = (float(d_all[ycol].dropna().mean())
                   if d_all[ycol].notna().any() else None)
    # Respect the leaderboard's Min ES TOI / Min GP sliders: the caller passes the
    # already-filtered cohort's player_ids so the scatter shows the same set of
    # players as the table above it (the ctx file has GP but no ES-TOI, so we
    # can't re-derive the TOI floor here — hence filtering by id).
    if eligible_ids is not None:
        d_all = d_all[d_all["player_id"].isin(eligible_ids)]
    _team_view = bool(team) and team != "All"
    _trade_view = only_pids is not None
    if _trade_view:
        d = d_all[d_all["player_id"].isin([int(p) for p in only_pids])]
    elif _team_view:
        d = d_all[d_all["team"] == team]
    else:
        d = d_all
    d = d.dropna(subset=[ycol, xcol, "EliteSupport"])
    if d.empty:
        return
    _scope = (f"{team} · {season_label}" if _team_view else season_label)
    _avg_txt = (f" Horizontal dashed line = **league-average exposure "
                f"({_league_exp:.0f}%)**." if _league_exp is not None else "")
    st.caption(f"One point per player. y = **{cfg['yt']}** (share of 5v5 ice in "
               f"{cfg['word']} matchups), x = **{cfg['xt']}** (on-ice xG share in those "
               "shifts; **50 = even**, right of the dashed line = winning them)."
               f"{_avg_txt} **Darker = less elite teammate support.** {_scope}."
               + (_RAPM_ADJ_NOTE if rapm else ""))
    # Trade view keeps league-scaled axes (like the other trade scatters); team /
    # league views tighten to what's shown.
    _ddom = d_all if _trade_view else d
    _xdom = _tight_domain(_ddom[xcol].dropna(), pad_frac=0.15, min_pad=1e-6)
    _ydom = _tight_domain(_ddom[ycol].dropna(), pad_frac=0.15, min_pad=1e-6)
    # Keep the league-average line inside the y-axis so it always shows.
    if _league_exp is not None:
        _ydom = [min(_ydom[0], _league_exp), max(_ydom[1], _league_exp)]
    base = alt.Chart(d).encode(
        x=alt.X(f"{xcol}:Q", title=cfg["xt"], scale=alt.Scale(domain=_xdom, zero=False)),
        y=alt.Y(f"{ycol}:Q", title=cfg["yt"], scale=alt.Scale(domain=_ydom, zero=False)))
    pts = base.mark_circle(size=90, opacity=0.75).encode(
        color=alt.Color("EliteSupport:Q",
                        scale=alt.Scale(scheme="blues", reverse=True,
                                        domain=[0, 100]),
                        legend=None),   # caption already says darker = less support
        tooltip=[alt.Tooltip("player_name:N", title="Player"),
                 alt.Tooltip("team:N", title="Team"),
                 alt.Tooltip("pos:N", title="Pos"),
                 alt.Tooltip(f"{ycol}:Q", title=cfg["yt"], format=".1f"),
                 alt.Tooltip(f"{xcol}:Q", title=cfg["xt"], format=".1f"),
                 alt.Tooltip("EliteSupport:Q", title="Elite Support%", format=".1f")])
    # 50 = even xG share (winning to the right); only drawn when it falls inside
    # the tightened x-domain so it never blows the axis out.
    ch = pts
    if _xdom[0] <= 50.0 <= _xdom[1]:
        ch = ch + alt.Chart(pd.DataFrame({"x": [50.0]})).mark_rule(
            strokeDash=[4, 4], color=PALETTE["text_secondary"]).encode(x="x:Q")
    # Horizontal dashed line at league-average exposure% (y-domain was extended
    # above so it's always in view).
    if _league_exp is not None:
        ch = ch + alt.Chart(pd.DataFrame({"y": [_league_exp]})).mark_rule(
            strokeDash=[4, 4], color=PALETTE["text_secondary"]).encode(y="y:Q")
    _hl_on = bool(highlight_name) and (d["player_name"] == highlight_name).any()
    if _team_view or _trade_view or _hl_on:   # few points / a highlight -> label
        d = d.assign(_label=d["player_name"].astype(str).str.split().str[-1])
        _encx = alt.X(f"{xcol}:Q", scale=alt.Scale(domain=_xdom, zero=False))
        _ency = alt.Y(f"{ycol}:Q", scale=alt.Scale(domain=_ydom, zero=False))
        # In a league view we don't label everyone (unreadable) — only the
        # highlighted player. In team/trade views label everyone, and if one is
        # highlighted render their label bold (no ring), like the other scatters.
        _rest = d[d["player_name"] != highlight_name] if _hl_on else d
        if _team_view or _trade_view:
            ch = ch + alt.Chart(_rest).mark_text(align="left", dx=6, dy=-6, fontSize=10,
                                                 color=PALETTE["orange"]).encode(
                x=_encx, y=_ency, text="_label:N")
        if _hl_on:
            _hl = d[d["player_name"] == highlight_name]
            ch = (ch
                  + alt.Chart(_hl).mark_text(align="left", dx=7, dy=-7, fontSize=13,
                                             fontWeight="bold", color=PALETTE["orange"]).encode(
                        x=_encx, y=_ency, text="_label:N"))
    _show_chart(ch, dl_name=cfg["dl"], keep_tooltip=True)


# CCG bar metrics — the two per-60 rate forms (count metrics don't share a
# y-axis with rates). Both plotted as diverging bars vs a 0 baseline: CCG/60 is
# a magnitude (always ≥0, bar up); Rel-CCG/60 diverges (+ = beats linemates).
_CCG_BAR_METRICS = ["CCG/60", "Rel-CCG/60"]


def _player_ccg_vals(pid: int, trend: pd.DataFrame, label: str) -> dict:
    """CCG/60 + Rel-CCG/60 (raw per-60, not rescaled) for one player at a season
    label or the 2yr row — same shape as _player_zone_vals."""
    if label == "2yr avg (24-26)":
        _p2 = _players_2yr_frame()
        _pr = _p2[_p2["player_id"] == int(pid)] if not _p2.empty else _p2
        return {m: (float(_pr[m].iloc[0]) if len(_pr) and m in _pr.columns
                    and pd.notna(_pr[m].iloc[0]) else np.nan)
                for m in _CCG_BAR_METRICS}
    _tr = trend[trend["Season"].astype(str) == str(label)]
    return {m: (float(_tr[m].iloc[0]) if len(_tr) and m in _tr.columns
                and pd.notna(_tr[m].iloc[0]) else np.nan)
            for m in _CCG_BAR_METRICS}


def _default_qg_year(season_label, seasons) -> str:
    """Row label to default the bar to, from the global Season filter."""
    key = SEASON_KEY.get(season_label) if season_label else None
    if key == "pooled_2yr" and "2yr avg (24-26)" in seasons:
        return "2yr avg (24-26)"
    if season_label in seasons:
        return season_label
    _non2 = [s for s in seasons if s != "2yr avg (24-26)"]
    return _non2[-1] if _non2 else (seasons[-1] if seasons else None)


# Fixed y-axis range for every bar chart on the player-profile page (QG pairs +
# Zone Impact) so they're visually comparable at a glance instead of each
# auto-zooming to its own data.
_PROFILE_BAR_YDOM = [30, 75]


def _qg_bar_chart(vals: dict, label: str, caption: str = None,
                  dl_prefix: str = "QG-bars", ydomain: list = None,
                  title: str = None) -> None:
    """Diverging bar of metric %s vs a 50% baseline (50% = league-median: bar up
    when above, down when below). vals maps display-metric → value on a 0-100
    scale. caption overrides the default (player NFI%+QG) caption; dl_prefix names
    the download file. ydomain fixes the y-axis range (defaults to auto-fit).
    title: chart description (e.g. "Zone Impact Index") — the filtered year/scope
    (label) is appended automatically so the baked-in chart image is self-labeled."""
    import altair as alt
    rows = [{"Metric": m, "value": float(v), "base": 50.0, "color": _bar_color(v)}
            for m, v in vals.items() if pd.notna(v)]
    if not rows:
        st.caption("No values for this selection.")
        return
    d = pd.DataFrame(rows)
    _dom = ydomain or _qg_axis_domain([r["value"] for r in rows])
    st.caption(caption or (f"**{label}** — Quality-Games % vs the **50% "
               "baseline** (bar up = above 50%, down = below; darker = further from 50%). "
               "**NFI** family in blue, **xG** family in orange."))
    # Colour labels by metric family (xG-* orange, NFI-* blue) rather than fixed
    # index positions — scales to any bar count instead of assuming exactly 5.
    _orange_lbls = "[" + ",".join(f"'{r['Metric']}'" for r in rows
                                  if r["Metric"].startswith("xG")) + "]"
    _label_color = {"expr": f"indexof({_orange_lbls}, datum.value) >= 0 "
                            f"? '{PALETTE['orange']}' : '{PALETTE['text']}'"}
    bars = alt.Chart(d).mark_bar(size=30, clip=True).encode(
        x=alt.X("Metric:N", sort=[r["Metric"] for r in rows],
                axis=alt.Axis(labelAngle=0, title=None, labelFontWeight="bold",
                              labelFontSize=12, labelColor=_label_color)),
        y=alt.Y("base:Q", scale=alt.Scale(domain=_dom), title="%"),
        y2="value:Q",
        color=alt.Color("color:N", scale=None, legend=None),
        tooltip=[alt.Tooltip("Metric:N"), alt.Tooltip("value:Q", format=".1f", title="%")])
    rule = alt.Chart(pd.DataFrame({"y": [50.0]})).mark_rule(
        strokeDash=[4, 4], color=PALETTE["text_secondary"]).encode(y="y:Q")
    chart = bars + rule
    if title:
        chart = chart.properties(title=alt.TitleParams(
            text=f"{title} — {label}", color=PALETTE["text"], fontSize=13))
    _show_chart(chart, dl_name=f"{dl_prefix}-{label}")


def _qg_panel_chart(panels: list[tuple], vals: dict, title: str, embed_brand: bool = False):
    """Build (not render) one panel's diverging-bar Altair chart: each concept's
    Raw bar sits directly next to its Rel bar, groups spaced apart via blank
    spacer categories on the x-axis. Every bar keeps its OWN x-axis tick label
    (the metric's display name) — no opacity/legend distinction between Raw and
    Rel; colour is purely the original distance-from-50 diverging scale (darker
    = further from 50, blue above / orange below). embed_brand=True layers the
    HockeyROI wordmark into THIS panel's own bottom-right corner (used on the
    rightmost panel of a combined hconcat, so the logo reads as "bottom-right of
    the graph" rather than a separate footer below the whole combined chart).
    Returns an Altair chart object (caller combines panels + calls _show_chart
    once)."""
    import altair as alt
    order: list[str] = []
    rows = []
    for i, (_concept, raw_m, rel_m) in enumerate(panels):
        for m in (raw_m, rel_m):
            order.append(m)
            v = vals.get(m)
            if pd.notna(v):
                rows.append({"Metric": m, "value": float(v), "base": 50.0,
                            "color": _bar_color(v)})
        if i < len(panels) - 1:
            order.append(f"__spacer_{i}__")   # blank slot, no bar, no label
    d = pd.DataFrame(rows) if rows else pd.DataFrame(
        {"Metric": [], "value": [], "base": [], "color": []})
    bars = alt.Chart(d).mark_bar(size=30, clip=True).encode(
        x=alt.X("Metric:N", sort=order, scale=alt.Scale(domain=order),
                axis=alt.Axis(title=None, labelAngle=-40, labelFontSize=10,
                              labelFontWeight="bold", labelOverlap=False,
                              labelExpr="test('^__spacer', datum.value) ? '' : datum.value")),
        y=alt.Y("base:Q", scale=alt.Scale(domain=_PROFILE_BAR_YDOM), title="%"),
        y2="value:Q",
        color=alt.Color("color:N", scale=None, legend=None),
        tooltip=[alt.Tooltip("Metric:N"), alt.Tooltip("value:Q", format=".1f", title="%")])
    rule = alt.Chart(pd.DataFrame({"y": [50.0]})).mark_rule(
        strokeDash=[4, 4], color=PALETTE["text_secondary"]).encode(y="y:Q")
    layers = bars + rule
    if embed_brand:
        layers = layers + _brand_layer(6)
    # Widened so the two panels together spread toward the page's full content
    # width (near the brand watermark), not a cramped narrow chart.
    return layers.properties(
        width=max(340, 66 * len(order)), height=300,
        title=alt.TitleParams(text=title, color=PALETTE["text"], fontSize=13))


def _qg_paired_bar_chart(vals: dict, label: str, caption: str, dl_prefix: str) -> None:
    """Two SEPARATE Quality-Games bar charts — NFI and xG — each its
    own downloadable image so either can be posted on its own without the other
    crowding it. Each shows Raw+Rel bars paired per concept, spaced between
    concepts, on the same fixed y-axis; the brand wordmark is embedded in each
    chart's own bottom-right corner."""
    st.caption(caption)
    for fam, title in (("NFI", "NFI Quality Games %"),
                       ("xG", "xG Quality Games %")):
        ch = _qg_panel_chart(_QG_PAIR_PANELS[fam], vals, f"{title} — {label}",
                             embed_brand=True)
        _show_chart(ch, dl_name=f"{dl_prefix}-{fam}-{label}", brand_embedded=True)


def _qg_bar_chart_compare(players_vals: dict, label: str, metrics: list[str] = None,
                          caption: str = None, dl_name: str = "Trade-QG-bars",
                          title: str = None, ydomain: list = None) -> None:
    """Side-by-side small-multiple bar charts (one panel per player) of the QG
    metrics vs the 50% baseline. players_vals: {player_name: {metric: 0-100}}.
    metrics restricts to a subset (e.g. NFI-only or xG-only) so the NFI and xG
    families render as two separate charts instead of mixed in one. title: chart
    description — the filtered year/scope (label) is appended automatically."""
    import altair as alt
    _metrics = metrics or _QG_BAR_METRICS
    rows, allv = [], []
    for pname, vals in players_vals.items():
        for m, v in vals.items():
            if m in _metrics and pd.notna(v):
                rows.append({"Player": pname, "Metric": m, "value": float(v),
                             "base": 50.0, "color": _bar_color(v)})
                allv.append(float(v))
    if not rows:
        st.caption("No values to compare for this selection.")
        return
    d = pd.DataFrame(rows)
    _dom = ydomain or _qg_axis_domain(allv)
    st.caption(caption or (f"**{label}** — Quality-Games % vs the **50% baseline**, "
               "one panel per player (bar up = above 50%; darker = further from 50%)."))
    # Width per panel so the panels together fill a wide layout (faceted charts
    # ignore use_container_width, so size the panels up explicitly).
    _n = max(1, len(players_vals))
    _w = int(max(200, 1040 / _n))
    _ch = alt.Chart(d)   # shared data so a layered chart can be faceted
    bars = _ch.mark_bar(size=34).encode(
        x=alt.X("Metric:N", sort=_metrics,
                axis=alt.Axis(labelAngle=-30, title=None, labelFontWeight="bold",
                              labelFontSize=11, labelColor=PALETTE["text"])),
        y=alt.Y("base:Q", scale=alt.Scale(domain=_dom), title="%"),
        y2="value:Q",
        color=alt.Color("color:N", scale=None, legend=None),
        tooltip=[alt.Tooltip("Player:N"), alt.Tooltip("Metric:N"),
                 alt.Tooltip("value:Q", format=".1f", title="%")])
    rule = _ch.mark_rule(strokeDash=[4, 4],
                         color=PALETTE["text_secondary"]).encode(y=alt.datum(50))
    chart = alt.layer(bars, rule).properties(width=_w, height=300).facet(
        column=alt.Column("Player:N", title=None,
                          header=alt.Header(labelFontWeight="bold", labelFontSize=13)))
    if title:
        chart = chart.properties(title=alt.TitleParams(
            text=f"{title} — {label}", color=PALETTE["text"], fontSize=13))
    _show_chart(chart, dl_name=dl_name,
                brand_width=_w * _n + 24 * (_n - 1) + 55)


def _ccg_bar_chart(vals: dict, label: str, caption: str = None,
                   dl_prefix: str = "CCG-bars", ydomain: list = None,
                   title: str = None) -> None:
    """Diverging bar of CCG per-60 metrics vs a 0 baseline. CCG/60 is a magnitude
    (bar up); Rel-CCG/60 diverges (+ = beats teammates). vals maps metric → per-60
    value. Colour reuses the app's blue-above / orange-below scale, centred at 0."""
    import altair as alt
    rows = [{"Metric": m, "value": float(v), "base": 0.0,
             "color": _bar_color(50 + v * 50)}
            for m, v in vals.items() if pd.notna(v)]
    if not rows:
        st.caption("No CCG values for this selection.")
        return
    d = pd.DataFrame(rows)
    _vv = [r["value"] for r in rows]
    _lo, _hi = min(0.0, min(_vv)), max(0.0, max(_vv))
    _pad = max(0.05, (_hi - _lo) * 0.15)
    _dom = ydomain or [_lo - _pad, _hi + _pad]
    st.caption(caption or (f"**{label}** — Chaos Created Goals per 60 vs a **0** "
               "baseline. CCG/60 = rate; Rel-CCG/60 = vs teammates (bar up = beats "
               "their linemates)."))
    bars = alt.Chart(d).mark_bar(size=44, clip=True).encode(
        x=alt.X("Metric:N", sort=[r["Metric"] for r in rows],
                axis=alt.Axis(labelAngle=0, title=None, labelFontWeight="bold",
                              labelFontSize=12)),
        y=alt.Y("base:Q", scale=alt.Scale(domain=_dom), title="per 60"),
        y2="value:Q",
        color=alt.Color("color:N", scale=None, legend=None),
        tooltip=[alt.Tooltip("Metric:N"),
                 alt.Tooltip("value:Q", format="+.3f", title="per 60")])
    rule = alt.Chart(pd.DataFrame({"y": [0.0]})).mark_rule(
        strokeDash=[4, 4], color=PALETTE["text_secondary"]).encode(y="y:Q")
    chart = bars + rule
    if title:
        chart = chart.properties(title=alt.TitleParams(
            text=f"{title} — {label}", color=PALETTE["text"], fontSize=13))
    _show_chart(chart, dl_name=f"{dl_prefix}-{label}")


def _ccg_bar_chart_compare(players_vals: dict, label: str, caption: str = None,
                           dl_name: str = "Trade-CCG-bars", title: str = None) -> None:
    """Faceted CCG per-60 bars (one panel per player) vs a 0 baseline — the Trade
    Analyzer analogue of _ccg_bar_chart."""
    import altair as alt
    rows, allv = [], []
    for pname, vals in players_vals.items():
        for m, v in vals.items():
            if m in _CCG_BAR_METRICS and pd.notna(v):
                rows.append({"Player": pname, "Metric": m, "value": float(v),
                             "base": 0.0, "color": _bar_color(50 + v * 50)})
                allv.append(float(v))
    if not rows:
        st.caption("No CCG values to compare for this selection.")
        return
    d = pd.DataFrame(rows)
    _lo, _hi = min(0.0, min(allv)), max(0.0, max(allv))
    _pad = max(0.05, (_hi - _lo) * 0.15)
    _dom = [_lo - _pad, _hi + _pad]
    st.caption(caption or (f"**{label}** — CCG per 60 vs a **0** baseline, one panel "
               "per player (CCG/60 = rate; Rel-CCG/60 = vs teammates)."))
    _n = max(1, len(players_vals))
    _w = int(max(200, 1040 / _n))
    _ch = alt.Chart(d)
    bars = _ch.mark_bar(size=40).encode(
        x=alt.X("Metric:N", sort=_CCG_BAR_METRICS,
                axis=alt.Axis(labelAngle=0, title=None, labelFontWeight="bold",
                              labelFontSize=11, labelColor=PALETTE["text"])),
        y=alt.Y("base:Q", scale=alt.Scale(domain=_dom), title="per 60"),
        y2="value:Q",
        color=alt.Color("color:N", scale=None, legend=None),
        tooltip=[alt.Tooltip("Player:N"), alt.Tooltip("Metric:N"),
                 alt.Tooltip("value:Q", format="+.3f", title="per 60")])
    rule = _ch.mark_rule(strokeDash=[4, 4],
                         color=PALETTE["text_secondary"]).encode(y=alt.datum(0))
    chart = alt.layer(bars, rule).properties(width=_w, height=300).facet(
        column=alt.Column("Player:N", title=None,
                          header=alt.Header(labelFontWeight="bold", labelFontSize=13)))
    if title:
        chart = chart.properties(title=alt.TitleParams(
            text=f"{title} — {label}", color=PALETTE["text"], fontSize=13))
    _show_chart(chart, dl_name=dl_name,
                brand_width=_w * _n + 24 * (_n - 1) + 55)


# Quality-Games line series: display name, colour, and dash per metric. NFI
# family orange / xG family blue; relative versions dashed.
# All 8 QG metrics on one chart. COLOUR = aspect (overall / offense / defense /
# relative); LINE STYLE = model (NFI solid, xG dashed) — so every (colour, dash)
# pair is unique. NFI offense/defense use Attack/Suppress labels; xG uses For/Against.
_QG_LINE_ORDER = ["NFI-QG%", "xG-QG%", "NFI-QG-A%", "xG-QG-F%",
                  "NFI-QG-S%", "xG-QG-A%", "RelNFI-QG%", "RelxG-QG%"]
_QG_SERIES = {"NFI-QG%": "NFI-QG%", "xG-QG%": "xG-QG%",
              "NFI-QG-A%": "NFI-QG-A%", "xG-QG-F%": "xG-QG-F%",
              "NFI-QG-S%": "NFI-QG-S%", "xG-QG-A%": "xG-QG-A%",
              "RelNFI-QG%": "Rel NFI-QG%", "RelxG-QG%": "Rel xG-QG%"}
_QG_SERIES_COLOR = {  # by aspect
    "NFI-QG%": _CHART_PRIMARY, "xG-QG%": _CHART_PRIMARY,          # overall — orange
    "NFI-QG-A%": _CHART_SECOND, "xG-QG-F%": _CHART_SECOND,        # offense — light blue
    "NFI-QG-S%": _CHART_THIRD, "xG-QG-A%": _CHART_THIRD,          # defense — blue
    "Rel NFI-QG%": _CHART_FOURTH, "Rel xG-QG%": _CHART_FOURTH}    # relative — purple
_QG_SERIES_DASH = {  # by model: NFI solid, xG dashed
    "NFI-QG%": [1, 0], "NFI-QG-A%": [1, 0], "NFI-QG-S%": [1, 0], "Rel NFI-QG%": [1, 0],
    "xG-QG%": [6, 4], "xG-QG-F%": [6, 4], "xG-QG-A%": [6, 4], "Rel xG-QG%": [6, 4]}


def _qg_line_long(trend: pd.DataFrame):
    cols = [c for c in _QG_LINE_ORDER if c in trend.columns and trend[c].notna().any()]
    if not cols:
        return None, []
    long = (trend[["Season"] + cols].melt("Season", var_name="Metric",
            value_name="value").dropna(subset=["value"]))
    long["Series"] = long["Metric"].map(_QG_SERIES)
    return long, [_QG_SERIES[c] for c in cols]


def _qg_line_encodings(series):
    """color + strokeDash both keyed on Series (same legend) so Altair merges them
    into ONE bottom legend whose symbols are coloured solid/dashed LINES (not the
    point marker)."""
    import altair as alt
    _leg = alt.Legend(title=None, orient="bottom", direction="horizontal",
                      symbolType="stroke", symbolStrokeWidth=2.5, symbolSize=260)
    return dict(
        color=alt.Color("Series:N", sort=series, legend=_leg,
                        scale=alt.Scale(domain=series,
                                        range=[_QG_SERIES_COLOR[s] for s in series])),
        strokeDash=alt.StrokeDash("Series:N", sort=series, legend=_leg,
                                  scale=alt.Scale(domain=series,
                                                  range=[_QG_SERIES_DASH[s] for s in series])))


def _qg_line_ydomain(values) -> list:
    """Zoom the QG line y-axis tightly to the data (with ~15% padding, min ±0.02) so
    season-to-season movement is visible rather than flattened by a wide band."""
    vv = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
    if vv.empty:
        return [0.35, 0.75]
    lo, hi = float(vv.min()), float(vv.max())
    pad = max(0.02, (hi - lo) * 0.15)
    return [lo - pad, hi + pad]


_QG_LINE_ORDER_NFI = ["NFI-QG%", "NFI-QG-A%", "NFI-QG-S%", "RelNFI-QG%"]
_QG_LINE_ORDER_XG = ["xG-QG%", "xG-QG-F%", "xG-QG-A%", "RelxG-QG%"]


def _qg_line_long_subset(trend: pd.DataFrame, cols: list[str]):
    cols = [c for c in cols if c in trend.columns and trend[c].notna().any()]
    if not cols:
        return None, []
    long = (trend[["Season"] + cols].melt("Season", var_name="Metric",
            value_name="value").dropna(subset=["value"]))
    long["Series"] = long["Metric"].map(_QG_SERIES)
    return long, [_QG_SERIES[c] for c in cols]


def _qg_split_line_chart(trend: pd.DataFrame, cols: list[str], caption: str,
                         dl_name: str) -> None:
    import altair as alt
    long, series = _qg_line_long_subset(trend, cols)
    if long is None:
        return
    st.caption(caption)
    _leg = alt.Legend(title=None, orient="bottom", direction="horizontal",
                      symbolType="stroke", symbolStrokeWidth=2.5, symbolSize=260)
    chart = alt.Chart(long).mark_line(point=True, strokeWidth=2.5).encode(
        x=alt.X("Season:N", title=None),
        y=alt.Y("value:Q", title=None,
                scale=alt.Scale(domain=_qg_line_ydomain(long["value"]))),
        color=alt.Color("Series:N", sort=series, legend=_leg,
                        scale=alt.Scale(domain=series,
                                        range=[_QG_SERIES_COLOR[s] for s in series])),
        tooltip=["Season:N", "Series:N", alt.Tooltip("value:Q", format=".3f")],
    ).properties(height=300)
    _show_chart(chart, dl_name=dl_name, brand_lift=33)


def _qg_combined_line(trend: pd.DataFrame) -> None:
    """Two line charts — NFI Quality-Games % and xG Quality-Games %,
    split by model so each is readable on its own. Colour = aspect (overall
    orange, offense light-blue, defense blue, relative purple)."""
    _qg_split_line_chart(
        trend, _QG_LINE_ORDER_NFI,
        "**NFI** Quality Games % — colour = aspect (**overall** orange, "
        "**offense** light-blue, **defense** blue, **relative** purple).",
        "Quality-Games-line-NFI")
    _qg_split_line_chart(
        trend, _QG_LINE_ORDER_XG,
        "**xG** Quality Games % — colour = aspect (**overall** orange, "
        "**offense** light-blue, **defense** blue, **relative** purple).",
        "Quality-Games-line-xG")


def _qg_line_chart_compare(players: dict, cols: list[str] = None, caption: str = None,
                           dl_name: str = "Trade-QG-line") -> None:
    """Side-by-side QG % line charts, one panel per player. players: {name: trend}.
    cols restricts to a subset (e.g. NFI-only or xG-only) so the two model
    families render as two separate charts instead of mixed in one."""
    import altair as alt
    parts, series = [], []
    for name, tr in players.items():
        long, ser = _qg_line_long_subset(tr, cols) if cols else _qg_line_long(tr)
        if long is None:
            continue
        long["Player"] = name
        parts.append(long)
        series = series or ser
    if not parts:
        return
    d = pd.concat(parts, ignore_index=True)
    _n = max(1, len(players))
    _w = int(max(200, 1040 / _n))
    st.caption(caption or ("Quality Games % over time, per player — **NFI** (orange) vs "
               "**xG** (blue); relative (**Rel**) versions **dashed**."))
    base = alt.Chart(d).mark_line(point=True, strokeWidth=2).encode(
        x=alt.X("Season:N", title=None, axis=alt.Axis(labelAngle=-30)),
        y=alt.Y("value:Q", title=None,
                scale=alt.Scale(domain=_qg_line_ydomain(d["value"]))),
        tooltip=["Player:N", "Season:N", "Series:N", alt.Tooltip("value:Q", format=".3f")],
        **_qg_line_encodings(series)).properties(width=_w, height=280)
    chart = base.facet(column=alt.Column("Player:N", title=None,
                       header=alt.Header(labelFontWeight="bold", labelFontSize=13)))
    _show_chart(chart, dl_name=dl_name,
                brand_width=_w * _n + 24 * (_n - 1) + 55)


def _zone_line_chart_compare(players: dict) -> None:
    """Side-by-side Zone Impact index (OZI/DZI/NZI/TZI, 0-100, 50 = average) line
    charts, one panel per player. players: {name: trend}. Mirrors the QG line
    comparison."""
    import altair as alt
    zcols = ["OZI", "DZI", "NZI", "TZI"]   # kept in the drill-in / trade compare
    parts = []
    for name, tr in players.items():
        cols = [c for c in zcols if c in tr.columns and tr[c].notna().any()]
        if not cols:
            continue
        long = (tr[["Season"] + cols].melt("Season", var_name="Metric",
                value_name="value").dropna(subset=["value"]))
        long["Player"] = name
        parts.append(long)
    if not parts:
        return
    d = pd.concat(parts, ignore_index=True)
    ys = [c for c in zcols if c in set(d["Metric"])]
    _n = max(1, len(players))
    _w = int(max(200, 1040 / _n))
    st.caption("Zone Impact index 0–100 over time, per player — **OZI** / **DZI** / "
               "**NZI** / **TZI** (50 = league-average for the position).")
    base = alt.Chart(d).mark_line(point=True, strokeWidth=2).encode(
        x=alt.X("Season:N", title=None, axis=alt.Axis(labelAngle=-30)),
        y=alt.Y("value:Q", title=None, scale=alt.Scale(domain=[30, 70])),
        color=alt.Color("Metric:N", sort=ys, legend=alt.Legend(
            orient="bottom", title=None, symbolType="stroke", symbolStrokeWidth=2.5),
            scale=alt.Scale(domain=ys,
                            range=[_CHART_COLORS.get(c, _CHART_SECOND) for c in ys])),
        tooltip=["Player:N", "Season:N", "Metric:N", alt.Tooltip("value:Q", format=".2f")]
        ).properties(width=_w, height=280)
    chart = base.facet(column=alt.Column("Player:N", title=None,
                       header=alt.Header(labelFontWeight="bold", labelFontSize=13)))
    _show_chart(chart, dl_name="Trade-Zone-line",
                brand_width=_w * _n + 24 * (_n - 1) + 55)


def _trade_line_compare(players: dict, cols: list[str], caption: str,
                        dl_name: str) -> None:
    """Generic faceted (one panel per player) year-over-year line chart for a set
    of trend columns — the multi-player analogue of the drill-in's inner _chart().
    players: {name: trend_df}. Colours follow _CHART_COLORS; y-domain is tightened
    to the data (shared across panels) so season-to-season movement is visible."""
    import altair as alt
    parts = []
    for name, tr in players.items():
        use = [c for c in cols if c in tr.columns and tr[c].notna().any()]
        if not use:
            continue
        long = (tr[["Season"] + use].melt("Season", var_name="Metric",
                value_name="value").dropna(subset=["value"]))
        long["Player"] = name
        parts.append(long)
    if not parts:
        return
    d = pd.concat(parts, ignore_index=True)
    ys = [c for c in cols if c in set(d["Metric"])]
    _n = max(1, len(players))
    _w = int(max(200, 1040 / _n))
    st.caption(caption)
    base = alt.Chart(d).mark_line(point=True, strokeWidth=2).encode(
        x=alt.X("Season:N", title=None, axis=alt.Axis(labelAngle=-30)),
        y=alt.Y("value:Q", title=None, scale=alt.Scale(domain=_tight_domain(d["value"]))),
        color=alt.Color("Metric:N", sort=ys, legend=alt.Legend(
            orient="bottom", title=None, symbolType="stroke", symbolStrokeWidth=2.5),
            scale=alt.Scale(domain=ys,
                            range=[_CHART_COLORS.get(c, _CHART_SECOND) for c in ys])),
        tooltip=["Player:N", "Season:N", "Metric:N", alt.Tooltip("value:Q", format=".2f")]
        ).properties(width=_w, height=280)
    chart = base.facet(column=alt.Column("Player:N", title=None,
                       header=alt.Header(labelFontWeight="bold", labelFontSize=13)))
    _show_chart(chart, dl_name=dl_name, brand_width=_w * _n + 24 * (_n - 1) + 55)


# How wide the shot map renders on screen, in px — one dial for its size.
# ~560 puts it on roughly the same footprint as the Quality-Games charts.
SHOT_MAP_WIDTH_PX = 560


def _shot_chart_seasons(season_label: str | None, playoffs: bool):
    """Map the app scope to a list of season strings for the shot parquets
    (None = all seasons, used for the pooled playoff view).

    Accepts BOTH the global Season filter's labels and a drill-in trend-table
    row label — the map follows the year you click inside a player's/goalie's
    profile, which is the year the rest of that page is showing."""
    if playoffs:
        return None
    if season_label == "2yr avg (24-26)":         # drill-in pooled row
        return list(POOLED_2YR_SEASONS)
    key = SEASON_KEY.get(season_label, "pooled")
    if key == "pooled":
        return list(POOLED_SEASONS)
    if key == "pooled_2yr":
        return list(POOLED_2YR_SEASONS)
    if key == "ref_pooled":               # 3yr referee pool -> its real seasons
        return ["20232024", "20242025", "20252026"]   # no "ref_pooled.parquet"
    return [key]


# NOTE: st.cache_data hashes THIS function's code, not shot_charts.load_shots'.
# When load_shots gains columns (empty_net, situation, ...) this body is
# unchanged, so the old frame would keep being served. Bump _schema to force
# a fresh load whenever load_shots' output schema changes.
@st.cache_data(show_spinner=False, ttl=3600)
def _load_shots_cached(seasons_tuple, game_type: str, _schema: int = 3) -> pd.DataFrame:
    import shot_charts as _sc
    return _sc.load_shots(list(seasons_tuple) if seasons_tuple else None, game_type)


def _render_shot_chart(kind: str, ident, name: str, team: str | None,
                       season_label: str | None, playoffs: bool) -> None:
    """Shot chart for a player (shots taken), goalie (shots faced), or team
    (shots taken). Reads the committable per-season parquets."""
    try:
        import shot_charts as _sc
    except Exception:
        return
    seasons = _shot_chart_seasons(season_label, playoffs)
    shots = _load_shots_cached(tuple(seasons) if seasons else None,
                               "playoff" if playoffs else "regular")
    if shots.empty:
        return
    # Safety net: if a stale cache ever hands back a frame without the newer
    # columns, rebuild it directly rather than silently losing the empty-net
    # exclusion / situation filter.
    if "empty_net" not in shots.columns or "situation" not in shots.columns:
        shots = _sc.load_shots(list(seasons) if seasons else None,
                               "playoff" if playoffs else "regular")
        if shots.empty:
            return
    if kind == "player":
        shots, gv = shots[shots["shooter_player_id"] == ident], False
    elif kind == "goalie":
        shots, gv = shots[shots["goalie_id"] == ident], True
    else:
        shots, gv = shots[shots["shooting_team_abbrev"] == str(ident)], False
    # Honour the global Situation filter (5v5 shows only 5v5 shots, etc.).
    _sit = _situation_toggle_state()
    _mats = SITUATION_BUCKETS.get(_sit)
    if _mats is not None and "situation" in shots.columns:
        # goalie view: the filter is from the SHOOTER's perspective, so mirror it
        if kind == "goalie":
            _mats = [f"{b}v{a}" for a, b in (m.split("v") for m in _mats)]
        shots = shots[shots["situation"].isin(_mats)]
    if shots.empty:
        st.caption(f"No {_sit} shots in this scope.")
        return
    lbl = season_label or ("Playoffs" if playoffs else "")
    nm = name + (" (shots faced)" if kind == "goalie" else "")
    # Default to "All shots" (not goals-only); the situation label comes from the
    # global Situation toggle and is drawn onto the image.
    _mode = st.radio("Show", ["All shots", "Goals only"], horizontal=True,
                     key=f"shotgoals_{kind}_{ident}", label_visibility="collapsed")
    _goals_only = _mode == "Goals only"
    # Pass `situation` only if the (possibly stale, mid-redeploy) shot_charts
    # module already supports it — otherwise skip the label rather than crash.
    import inspect as _inspect
    _sit_kw = ({"situation": _sit}
               if "situation" in _inspect.signature(_sc.shot_chart).parameters else {})
    fig = _sc.shot_chart(shots, nm, season=str(lbl), team=team,
                         goalie_view=gv, goals_only=_goals_only, **_sit_kw)
    if fig is not None:
        import io
        import matplotlib.pyplot as _plt
        _buf = io.BytesIO()
        # dpi 640 => the PNG is ~3x the on-screen width, so it stays crisp on
        # HiDPI/Retina (which renders a 560px-wide image at ~1120 real pixels).
        # dpi scales every element uniformly, so the layout is unchanged.
        fig.savefig(_buf, format="png", dpi=640, bbox_inches="tight",
                    facecolor="white")
        _plt.close(fig)
        # No download button by design — unlike the Altair charts (which get
        # Save-as-PNG free from Vega's "..." menu), a matplotlib image would
        # need its own button, and we'd rather not have one.
        st.image(_buf.getvalue(), width=SHOT_MAP_WIDTH_PX)


# Scope options for the shot-chart views — 2yr average first (the default).
_SHOT_SCOPE_OPTS = ["2yr avg (24-26)", "2026-27", "2025-26", "2024-25", "2023-24",
                    "2022-23", "4yr (2022-2026)"]


def _render_team_shot_grid(team: str, frame: pd.DataFrame) -> None:
    """The 'Shot Charts' family, team-scoped: per-player shot charts for every
    skater on `team`, shown ONE PER ROW (not side by side), ordered from the
    highest goal scorer down. Defaults to the 2-year average, all shots (not goals-
    only), and the global Situation toggle (5v5 by default); each image is labeled
    with its scope + situation."""
    try:
        import shot_charts as _sc
    except Exception:
        st.info("Shot-chart module unavailable.")
        return
    import io
    import matplotlib.pyplot as _plt
    ros = frame.copy()
    if "_teams" in ros.columns:
        ros = ros[ros["_teams"].apply(lambda ts: team in (ts or []))]
    elif "team" in ros.columns:
        ros = ros[ros["team"] == team]
    ros = ros.dropna(subset=["player_id"]).drop_duplicates("player_id")
    if ros.empty:
        st.info(f"No players found for {team} in this scope.")
        return

    c1, c2 = st.columns([1.2, 1.0])
    with c1:
        _scope = st.selectbox("Shot-chart scope", _SHOT_SCOPE_OPTS, index=0,
                              key="teamgrid_scope",
                              help="Season scope for the shot charts. Defaults to the "
                                   "2-year average.")
    with c2:
        _mode = st.radio("Show", ["All shots", "Goals only"], horizontal=True,
                         key="teamgrid_mode")
    _goals_only = _mode == "Goals only"
    _sit = _situation_toggle_state()

    seasons = _shot_chart_seasons(_scope, playoffs=False)
    shots = _load_shots_cached(tuple(seasons) if seasons else None, "regular")
    if shots.empty or "situation" not in shots.columns:
        shots = _sc.load_shots(list(seasons) if seasons else None, "regular")
    if shots.empty:
        st.info("No shot data available for this scope.")
        return
    _mats = SITUATION_BUCKETS.get(_sit)
    if _mats is not None and "situation" in shots.columns:
        shots = shots[shots["situation"].isin(_mats)]

    # Order by goals scored in the SHOWN scope/situation (excluding empty-net, to
    # match the chart), highest scorer first.
    _gmask = shots["is_goal"].astype(int) == 1
    if "empty_net" in shots.columns:
        _gmask &= ~shots["empty_net"].astype(bool)
    _goals_by_pid = shots[_gmask].groupby("shooter_player_id").size()
    ros["_goals"] = ros["player_id"].astype(int).map(_goals_by_pid).fillna(0).astype(int)
    ros = ros.sort_values(["_goals", "toi_min"], ascending=[False, False])

    st.caption(f"**{team}** — every skater's shot chart · **{_scope}** · **{_sit}** · "
               f"{'goals only' if _goals_only else 'all shots'}. Ordered by goals "
               "(highest first). Empty-net shots excluded; each image is labeled with "
               "its scope + situation.")
    import inspect as _inspect
    _sit_kw = ({"situation": _sit}
               if "situation" in _inspect.signature(_sc.shot_chart).parameters else {})
    for r in ros.itertuples():
        pid = int(r.player_id)
        _pos = getattr(r, "position", None)
        nm = str(r.player_name) + (f" ({_pos})" if isinstance(_pos, str) and _pos else "")
        psh = shots[shots["shooter_player_id"] == pid]
        fig = _sc.shot_chart(psh, nm, season=str(_scope), team=team,
                             goalie_view=False, goals_only=_goals_only, **_sit_kw)
        if fig is None:
            st.caption(f"{nm}: no {_sit} shots in scope")
            continue
        _buf = io.BytesIO()
        fig.savefig(_buf, format="png", dpi=640, bbox_inches="tight", facecolor="white")
        _plt.close(fig)
        st.image(_buf.getvalue(), width=SHOT_MAP_WIDTH_PX)


@st.cache_data(show_spinner=False, ttl=3600)
def load_per_player_game() -> pd.DataFrame:
    """Per-player, per-game 5v5 on-ice counts (Quality_Games/01_build_per_player_game).
    season, game_id, player_id, team_abbrev, position, TOI_on_sec, attempts_for/ag,
    xG_for/ag, NFI_for/ag — the basis for the game-by-game log."""
    fp = REPO_ROOT / "Quality_Games" / "output" / "per_player_game.csv"
    return pd.read_csv(fp) if fp.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False, ttl=3600)
def load_game_meta() -> pd.DataFrame:
    """game_id → date + home/away team, for labeling the game log."""
    fp = REPO_ROOT / "Data" / "game_ids.csv"
    if not fp.exists():
        return pd.DataFrame()
    return pd.read_csv(fp, usecols=["game_id", "game_date", "home_abbrev", "away_abbrev"])


@st.cache_data(show_spinner=False, ttl=3600)
def load_zone_start_per_game() -> pd.DataFrame:
    """Per-(player, game) 5v5 zone-start shares (compute_zone_start_per_season
    → zone_start_per_game.csv)."""
    fp = ZONES / "output" / "zone_start_per_game.csv"
    return pd.read_csv(fp) if fp.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False, ttl=3600)
def load_zone_index_by_game(season: int) -> pd.DataFrame:
    """Per-(player, game) OZI / DZI / NZI / TZI on that season's 0-100 scale
    (build_zone_index_per_game.py) — same method + season average as the season
    index, from one game's faceoff-started shifts (small samples per game)."""
    fp = ZONES / "output" / "zone_index_by_game" / f"{season}.parquet"
    return pd.read_parquet(fp) if fp.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False, ttl=3600)
def load_box_pbp_per_game(season: int) -> pd.DataFrame:
    """Per-(player, game) ALL-SITUATIONS box counting stats from the PBP
    (build_box_pbp_per_game.py) — the per-game counterpart of the season box."""
    fp = REPO_ROOT / "Data" / "box_pbp_by_game" / f"{season}.parquet"
    if not fp.exists():
        return pd.DataFrame()
    return pd.read_parquet(fp)


@st.cache_data(show_spinner=False, ttl=3600)
def load_situation_onice_by_game(season: int) -> pd.DataFrame:
    """Per-(player, game, situation) on-ice + individual counts — the per-game
    rows of the situation engine (build_situation_onice.py), so the game log
    computes the Advanced Stats / xG / PDO suite exactly like the season view."""
    fp = REPO_ROOT / "Data" / "situation_onice_by_game" / f"{season}.parquet"
    return pd.read_parquet(fp) if fp.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False, ttl=3600)
def load_elite_ctx_by_game(season: int) -> pd.DataFrame:
    """Per-(player, game) Elite Context ingredients (build_elite_context.py):
    5v5 seconds by matchup tier, elite support, tier xGF/xGA and tier ixG."""
    fp = REPO_ROOT / "Elites" / "Output" / "elite_context_by_game" / f"{season}.parquet"
    return pd.read_parquet(fp) if fp.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False, ttl=3600)
def load_qg_medians() -> tuple[dict, dict]:
    """Quality-Games per-game thresholds: position medians of the game xG% /
    NFI% share ({(pos, 'xG'|'NFI'): 0-1}) and of the For/Against per-60 rates
    ({(pos, 'xG_QG_F'|…): per60})."""
    qg = REPO_ROOT / "Quality_Games" / "output"
    m1, m2 = {}, {}
    if (qg / "position_medians.csv").exists():
        d = pd.read_csv(qg / "position_medians.csv")
        m1 = {(r.position, r.metric): float(r.median) for r in d.itertuples()}
    if (qg / "position_medians_fa.csv").exists():
        d = pd.read_csv(qg / "position_medians_fa.csv")
        m2 = {(r.position, r.metric): float(r.median_per60) for r in d.itertuples()}
    return m1, m2


@st.cache_data(show_spinner=False, ttl=3600)
def _per_game_ccg_season(season: int) -> pd.DataFrame:
    """Per-(player, game, situation) CCG for one season, from the CCG event
    parquet with the SAME rule as build_ccg_by_season.py: a shot (SOG / miss /
    block) followed by a TEAMMATE's goal within 0-30s, never crossing a whistle.
    Situation is the shot's own-v-opp label, like the season file."""
    fp = REPO_ROOT / "Data" / "ccg_events_by_season" / f"{season}.parquet"
    cols = ["player_id", "game_id", "situation", "team", "CCG"]
    if not fp.exists():
        return pd.DataFrame(columns=cols)
    ev = pd.read_parquet(fp, columns=["game_id", "abs", "sort", "type", "team_id",
                                      "team_abbrev", "shooter", "situation", "game_type"])
    ev = ev[ev["game_type"] == "regular"].sort_values(["game_id", "abs", "sort"])
    shots = {"shot-on-goal", "missed-shot", "blocked-shot"}
    stop = {"faceoff", "stoppage", "period-start", "period-end", "game-end",
            "penalty", "delayed-penalty"}
    out = {}
    for gid, g in ev.groupby("game_id", sort=False):
        types, absl = g["type"].to_numpy(), g["abs"].to_numpy()
        team, shooter = g["team_id"].to_numpy(), g["shooter"].to_numpy()
        sitc, abbr = g["situation"].to_numpy(), g["team_abbrev"].to_numpy()
        n = len(g)
        for i in range(n):
            if types[i] not in shots or pd.isna(team[i]) or pd.isna(shooter[i]):
                continue
            j = i + 1
            while j < n and types[j] not in stop and absl[j] - absl[i] <= 30:
                if types[j] == "goal":
                    if team[j] == team[i] and shooter[j] != shooter[i]:
                        sit = sitc[i] if isinstance(sitc[i], str) and sitc[i] else "other"
                        k = (int(shooter[i]), int(gid), sit, abbr[i])
                        out[k] = out.get(k, 0) + 1
                    break
                j += 1
    return pd.DataFrame([(*k, c) for k, c in out.items()], columns=cols)


def _own_skaters(label) -> float:
    """Own-side skater count from a situation label ('5v4' → 5); NaN for 'other'."""
    s = str(label)
    return float(s[0]) if len(s) == 3 and s[1] == "v" and s[0].isdigit() else np.nan


def _qg_mark(v) -> str:
    return {1.0: "✓", 0.5: "½", 0.0: "✗"}.get(v, "—") if pd.notna(v) else "—"


def _game_log_frame(pid: int, season: int, bucket: str) -> pd.DataFrame:
    """One row per game for one player with EVERY per-game metric the season
    drill-in shows (display names; numeric except the QG ✓/✗ marks). Season-only
    constructs (Elite Rating, PP/PK ratings, OZI…TZI, RAPM/ITI, EDGE) are absent —
    the caller shows them on the Season row. Built from:
      situation_onice_by_game  Advanced Stats, xG rates/share, PDO/PDOxG, TOI
      per_player_game (5v5)    NFI, RelNFI/RelxG on/off, all 12 QG flags
      elite_context_by_game    Elite Exposure/Support, Elite/Mid/Easy xGF% & ixG
      ccg_events_by_season     CCG (+ teammates' rate for Rel-CCG)
      box_pbp_by_game          the full box score
      zone_start_per_game      OZ/DZ Start%"""
    mats = SITUATION_BUCKETS.get(bucket, ["5v5"])
    frames = []

    # ---- situation engine: per-game on-ice/individual counts in the bucket ----
    so = load_situation_onice_by_game(season)
    sit_games, team_of = set(), {}
    if not so.empty:
        so = so[so["game_type"] == "regular"]
        team_of = dict(so[so["player_id"] == pid].groupby("game_id")["team"].first())
        sit_games = set(so.loc[so["player_id"] == pid, "game_id"])
        sb = so if mats is None else so[so["situation"].isin(mats)]
        cnt = ["toi_min", "CF", "FF", "xGF", "GF", "CA", "FA", "xGA", "GA",
               "SOGF", "SOGA", "xGFs", "xGAs", "iCF", "iFF", "ixG", "iG"]
        me = sb[sb["player_id"] == pid].groupby("game_id")[cnt].sum()
        # team totals per game: each skater row counts the event once per skater on
        # ice, so divide by the label's own-skater count ('other' can't be split).
        tb = sb[sb["game_id"].isin(me.index)].copy()
        tb["_n"] = tb["situation"].map(_own_skaters)
        tb = tb.dropna(subset=["_n"])
        for c in ("toi_min", "CF", "CA", "xGF", "xGA"):
            tb[c] = tb[c] / tb["_n"]
        tt = tb.groupby(["game_id", "team"])[["toi_min", "CF", "CA", "xGF", "xGA"]].sum()
        f = pd.DataFrame(index=me.index)
        toi = me["toi_min"]; ok = toi > 0
        p60 = lambda c: (me[c] / toi * 60.0).where(ok)
        shr = lambda a, b: (100 * me[a] / (me[a] + me[b])).where((me[a] + me[b]) > 0)
        f["TOI"] = toi
        f["CF/60"], f["CA/60"] = p60("CF"), p60("CA")
        f["FF/60"], f["FA/60"] = p60("FF"), p60("FA")
        f["GF/60"], f["GA/60"] = p60("GF"), p60("GA")
        f["xGF/60"], f["xGA/60"] = p60("xGF"), p60("xGA")
        f["CF%"], f["FF%"] = shr("CF", "CA"), shr("FF", "FA")
        f["GF%"], f["xG%"] = shr("GF", "GA"), shr("xGF", "xGA")
        f["iCF/60"], f["ixG/60"], f["iG/60"] = p60("iCF"), p60("ixG"), p60("iG")
        f["ixG"], f["iG"] = me["ixG"], me["iG"]
        okp = (me["SOGF"] > 0) & (me["SOGA"] > 0)
        sh = me["GF"] / me["SOGF"].where(me["SOGF"] > 0)
        sv = 1 - me["GA"] / me["SOGA"].where(me["SOGA"] > 0)
        xsh = me["xGFs"] / me["SOGF"].where(me["SOGF"] > 0)
        xsv = 1 - me["xGAs"] / me["SOGA"].where(me["SOGA"] > 0)
        f["PDO"] = ((sh + sv) * 100).where(okp)
        f["PDOxG"] = (((sh - xsh) + (sv - xsv)) * 100).where(okp)
        # on/off relatives: player's share minus his team's share with him OFF
        key = [(gid, team_of.get(gid)) for gid in me.index]
        tv = tt.reindex(key)
        tv.index = me.index
        wo = {c: tv[c] - me[c] for c in ("CF", "CA", "xGF", "xGA")}
        wo_toi = tv["toi_min"] - toi
        valid = (wo_toi > 1) & ok & (wo["CF"] >= 0) & (wo["CA"] >= 0)
        _s = lambda a, b: 100 * a / (a + b).where((a + b) > 0)
        f["RelCF%"] = (f["CF%"] - _s(wo["CF"], wo["CA"])).where(valid)
        f["RelxGF%"] = (f["xG%"] - _s(wo["xGF"], wo["xGA"])).where(valid)
        f["_toi_sum_team"] = (sb[sb["game_id"].isin(me.index)]
                              .groupby(["game_id", "team"])["toi_min"].sum()
                              .reindex(key).to_numpy())
        frames.append(f)

        # ---- CCG (same bucket), with teammates' rate for the Rel forms ----
        cg = _per_game_ccg_season(season)
        if mats is not None:
            cg = cg[cg["situation"].isin(mats)]
        my_c = cg[cg["player_id"] == pid].groupby("game_id")["CCG"].sum()
        tm_c = cg.groupby(["game_id", "team"])["CCG"].sum()
        c = pd.DataFrame(index=me.index)
        c["CCG"] = my_c.reindex(me.index).fillna(0.0)
        c["CCG/60"] = (c["CCG"] / toi * 60.0).where(ok)
        t_c = tm_c.reindex(key).fillna(0.0).to_numpy()
        w_toi = f["_toi_sum_team"] - toi
        env = (60.0 * (t_c - c["CCG"]) / w_toi).where(w_toi > 0)
        c["Rel-CCG/60"] = (c["CCG/60"] - env).where(ok)
        c["Rel-CCG"] = (c["CCG"] - env / 60.0 * toi).where(ok)
        frames.append(c)

    # ---- 5v5 per_player_game: NFI, RelNFI / RelxG on/off, Quality-Game flags ----
    ppg = load_per_player_game()
    if not ppg.empty:
        ps = ppg[ppg["season"] == season]
        me5 = ps[ps["player_id"] == pid].set_index("game_id")
        if not me5.empty:
            tg = ps.groupby(["game_id", "team_abbrev"])[
                ["NFI_for", "NFI_ag", "xG_for", "xG_ag", "TOI_on_sec"]].sum() / 5.0
            tv = tg.reindex(list(zip(me5.index, me5["team_abbrev"])))
            tv.index = me5.index
            sec = me5["TOI_on_sec"].astype(float)
            wsec = tv["TOI_on_sec"] - sec
            on = lambda c: (me5[c] / sec * 3600.0).where(sec > 0)
            off = lambda c: ((tv[c] - me5[c]) / wsec * 3600.0).where(wsec > 0)
            q = pd.DataFrame(index=me5.index)
            nd = me5["NFI_for"] + me5["NFI_ag"]
            q["NFI%"] = (me5["NFI_for"] / nd).where(nd > 0)          # 0-1, like season
            q["NFI-A/60"], q["NFI-S/60"] = on("NFI_for"), on("NFI_ag")
            q["RelNFI-A%"] = on("NFI_for") - off("NFI_for")
            q["RelNFI-S%"] = off("NFI_ag") - on("NFI_ag")
            q["RelNFI%"] = q["RelNFI-A%"] + q["RelNFI-S%"]
            q["RelxG-F%"] = on("xG_for") - off("xG_for")
            q["RelxG-A%"] = off("xG_ag") - on("xG_ag")
            q["RelxG%"] = q["RelxG-F%"] + q["RelxG-A%"]
            # Quality-Game flags (02/03_quality_game_*): qualifying game = TOI >= 8 min
            # and >= 5 attempts; vs position medians; Rel vs team-without-player.
            m1, m2 = load_qg_medians()
            pos = me5["position"].map(lambda p: "D" if p == "D" else "F")
            qual = (sec >= 480) & ((me5["attempts_for"] + me5["attempts_ag"]) >= 5)
            xd = me5["xG_for"] + me5["xG_ag"]
            xs = (me5["xG_for"] / xd).where(xd > 0)
            ns = q["NFI%"]
            wsh = lambda a, b: (tv[a] - me5[a]) / ((tv[a] - me5[a]) + (tv[b] - me5[b]))

            def flag(v, thr, higher=True, half=False):
                if half:
                    r = np.where(v > thr, 1.0, np.where(v == thr, 0.5, 0.0)) if higher \
                        else np.where(v < thr, 1.0, np.where(v == thr, 0.5, 0.0))
                else:
                    r = (v >= thr if higher else v <= thr).astype(float)
                return pd.Series(np.where(qual & pd.notna(v) & pd.notna(thr), r, np.nan),
                                 index=me5.index)
            thr = lambda k: pos.map(lambda p: m1.get((p, k), np.nan))
            thr_fa = lambda k: pos.map(lambda p: m2.get((p, k), np.nan))
            q["xG-QG%"] = flag(xs, thr("xG"))
            q["NFI-QG%"] = flag(ns, thr("NFI"), half=True)
            _rx = xs - wsh("xG_for", "xG_ag")        # strict > 0, like the season
            q["RelxG-QG%"] = pd.Series(np.where(qual & _rx.notna(), (_rx > 0).astype(float),
                                                np.nan), index=me5.index)
            q["RelNFI-QG%"] = flag(ns - wsh("NFI_for", "NFI_ag"), 0.0, half=True)
            q["xG-QG-F%"] = flag(on("xG_for"), thr_fa("xG_QG_F"))
            q["xG-QG-A%"] = flag(on("xG_ag"), thr_fa("xG_QG_A"), higher=False)
            q["NFI-QG-A%"] = flag(on("NFI_for"), thr_fa("NFI_QG_F"), half=True)
            q["NFI-QG-S%"] = flag(on("NFI_ag"), thr_fa("NFI_QG_A"), higher=False, half=True)
            q["RelxG-QG-F%"] = flag(on("xG_for"), off("xG_for"))
            q["RelxG-QG-A%"] = flag(on("xG_ag"), off("xG_ag"), higher=False)
            q["RelNFI-QG-A%"] = flag(on("NFI_for"), off("NFI_for"), half=True)
            q["RelNFI-QG-S%"] = flag(on("NFI_ag"), off("NFI_ag"), higher=False, half=True)
            q["_team5"] = me5["team_abbrev"]
            frames.append(q)

    # ---- Elite Context per game ----
    cx = load_elite_ctx_by_game(season)
    if not cx.empty:
        m = cx[cx["player_id"] == pid].set_index("game_id")
        if not m.empty:
            e = pd.DataFrame(index=m.index)
            ev_ = m["ev"].where(m["ev"] > 0)
            e["Elite Exposure%"] = 100 * m["fse"] / ev_
            e["Elite Exposure F%"] = 100 * m["fse_f"] / ev_
            e["Elite Exposure D%"] = 100 * m["fse_d"] / ev_
            e["Elite Support%"] = 100 * m["sup"] / ev_
            for lbl, f_, a_, sec_, ix in (("Elite", "fxgf", "fxga", "fse", "ixg_e"),
                                          ("Mid", "mxgf", "mxga", "mse", "ixg_m"),
                                          ("Easy", "exgf", "exga", "ese", "ixg_x")):
                d = m[f_] + m[a_]
                e[f"{lbl} xGF%"] = (100 * m[f_] / d).where(d > 0)
                e[f"{lbl} ixG"] = (m[ix] / m[sec_] * 3600.0).where(m[sec_] > 0)
            frames.append(e)

    # ---- box score (all situations) ----
    bx = load_box_pbp_per_game(season)
    box_games = set()
    if not bx.empty:
        bx = bx[bx["game_type"] == "regular"]
        box_games = set(bx["game_id"])
        mb = bx[bx["player_id"] == pid].set_index("game_id")
        if not mb.empty:
            b = pd.DataFrame(index=mb.index)
            g_ = lambda c: mb[c] if c in mb.columns else 0
            b["G"], b["A1"], b["A2"] = g_("G"), g_("A1"), g_("A2")
            b["A"] = b["A1"] + b["A2"]
            b["Pts"] = b["G"] + b["A"]
            b["PrimP"] = b["G"] + b["A1"]
            b["PPP"] = g_("PPG") + g_("PPA")
            b["SHP"] = g_("SHG") + g_("SHA")
            b["PPG Share%"] = (100 * g_("PPG") / b["G"]).where(b["G"] > 0)
            b["PPA Share%"] = (100 * g_("PPA") / b["A"]).where(b["A"] > 0)
            b["Shots"] = g_("SOG")
            b["Shot%"] = (100 * b["G"] / b["Shots"]).where(b["Shots"] > 0)
            for disp, src in (("GWG", "GWG"), ("Reb Created", "RebC"), ("TK", "TK"),
                              ("GV", "GV"), ("Hits", "Hits"), ("Hits Taken", "HitsTaken"),
                              ("Blocks", "Blocks"), ("Min Pen", "MinPen"),
                              ("Maj Pen", "MajPen"), ("PIM", "PIM"),
                              ("Pen Drawn", "PenDrawn"), ("SO G", "SOG_SO"),
                              ("SO Att", "SOA"), ("FO W", "FOW"), ("FO L", "FOL")):
                b[disp] = g_(src)
            b["SO%"] = (100 * b["SO G"] / b["SO Att"]).where(b["SO Att"] > 0)
            fo = b["FO W"] + b["FO L"]
            b["FO%"] = (100 * b["FO W"] / fo).where(fo > 0)
            frames.append(b)

    # ---- zone indices per game (season scale) ----
    zi = load_zone_index_by_game(season)
    if not zi.empty:
        zg = zi[zi["player_id"] == pid].set_index("game_id")
        if not zg.empty:
            frames.append(zg[["OZI", "DZI", "NZI", "TZI"]])

    # ---- faceoff-start shares ----
    zs = load_zone_start_per_game()
    if not zs.empty:
        z = zs[(zs["player_id"] == pid) & (zs["season"] == season)].set_index("game_id")
        if not z.empty:
            frames.append(z[["OZ Start%", "DZ Start%", "NZ FO%"]])

    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, axis=1)
    out.index.name = "game_id"
    out = out.reset_index()
    # regular-season games only (some per-game files also carry playoff games)
    out = out[out["game_id"].astype(str).str[4:6] == "02"].copy()
    # Box columns: 0 for games the box source has processed (the player simply had
    # none), blank for games it hasn't reached yet.
    out["_team"] = out["game_id"].map(team_of)
    if "_team5" in out.columns:
        out["_team"] = out["_team"].fillna(out["_team5"])
    # games only the box source has reached yet: use the player's latest team
    _known = out.dropna(subset=["_team"]).sort_values("game_id")["_team"]
    if len(_known):
        out["_team"] = out["_team"].fillna(_known.iloc[-1])
    out["_box_ok"] = out["game_id"].isin(box_games)
    for c in ("G", "A1", "A2", "A", "Pts", "PrimP", "PPP", "SHP", "Shots", "GWG",
              "Reb Created", "TK", "GV", "Hits", "Hits Taken", "Blocks", "Min Pen",
              "Maj Pen", "PIM", "Pen Drawn", "SO G", "SO Att", "FO W", "FO L"):
        if c in out.columns:
            out.loc[out["_box_ok"] & out[c].isna(), c] = 0
    out["_onice_ok"] = out["game_id"].isin(sit_games)
    return out.drop(columns=[c for c in ("_toi_sum_team", "_team5") if c in out.columns])


# Columns that only exist as a season / pooled construct — shown on the game
# log's Season row (exact season value), "—" on the game rows.
_SEASON_ONLY_COLS = (["Elite Rating", "Elite Rating Tier", "PP Rating", "PP Tier",
                      "PK Rating", "PK Flag"]
                     + _RAPM_DISP_COLS + XG_CTX_COLS + list(_EDGE_VALUE_DISP))
_QG_GAME_COLS = ["xG-QG%", "xG-QG-F%", "xG-QG-A%", "RelxG-QG%", "RelxG-QG-F%",
                 "RelxG-QG-A%", "NFI-QG%", "NFI-QG-A%", "NFI-QG-S%", "RelNFI-QG%",
                 "RelNFI-QG-A%", "RelNFI-QG-S%"]


def _render_game_log(pid: int, name: str, season_label: str, families=None) -> None:
    """Per-game log for one player: the SAME columns as the season table for the
    selected metric families (all families when none is picked), one row per game,
    newest first, under a Season row that repeats the season table's values.
    Per-game values use the season formulas on that game's events; season-only
    constructs (ratings, zone indices, RAPM/ITI, EDGE) appear on the Season row."""
    g = load_per_player_game()
    gpl = g[g["player_id"] == pid] if not g.empty else g
    _key = SEASON_KEY.get(season_label)
    if _key and str(_key).isdigit():
        season = int(_key)
    elif not gpl.empty:
        season = int(gpl["season"].max())
    else:
        st.info(f"No per-game data for {name}."); return
    _lbl = SEASON_DISPLAY.get(str(season), str(season))
    bucket = _situation_toggle_state()
    gp = _game_log_frame(pid, season, bucket)
    if gp.empty:
        st.info(f"No per-game data for {name} in {_lbl}."); return

    meta = load_game_meta()
    gp = gp.merge(meta, on="game_id", how="left") if not meta.empty else gp.assign(
        game_date=gp["game_id"], home_abbrev="", away_abbrev="")
    gp["_home"] = gp["_team"] == gp["home_abbrev"]
    gp["Game"] = (np.where(gp["_home"], "vs ", "@ ")
                  + np.where(gp["_home"], gp["away_abbrev"], gp["home_abbrev"]).astype(str))
    gp["Date"] = gp["game_date"].astype(str)
    gp = gp.sort_values(["game_date", "game_id"], ascending=False).reset_index(drop=True)

    # Columns = the season table's, family by family (all families if none picked).
    # Like the season table: no family picked → just the schedule (Date, Game);
    # picking families fills in their per-game columns.
    _fams = list(families) if families else []
    _fam_of = {}
    for fam, fcols in PLAYER_FAMILY_COLS.items():
        for col in fcols:
            _fam_of.setdefault(col, set()).add(fam)
    metric_cols = [c for c in _drill_order() if _fam_of.get(c, set()) & set(_fams)]

    # Season row = the season table's own numbers for this season.
    trend = _player_trend(pid)
    srow = trend[trend["season"] == str(season)]
    srow = srow.iloc[0] if len(srow) else pd.Series(dtype=object)
    _b = _drill_formats()

    def fmt(c, v):
        if c in _QG_GAME_COLS and not isinstance(v, str):
            return _qg_mark(v)
        if v is None or (not isinstance(v, str) and pd.isna(v)):
            return "—"
        return _b.get(c, lambda x: f"{x}")(v)

    rows = []
    _toi_season = gp["TOI"].sum(min_count=1) if "TOI" in gp.columns else np.nan
    srow_d = {"Date": "Season", "Game": f"{len(gp)} GP",
              "TOI": "—" if pd.isna(_toi_season) else f"{_toi_season:.1f}"}
    for c in metric_cols:
        v = srow.get(c, np.nan) if len(srow) else np.nan
        if c in _QG_GAME_COLS:
            srow_d[c] = "—" if pd.isna(v) else _b[c](v)
        else:
            srow_d[c] = fmt(c, v) if c in _b or isinstance(v, str) else (
                "—" if pd.isna(v) else f"{v}")
    rows.append(srow_d)
    for _, r in gp.iterrows():
        d = {"Date": r["Date"], "Game": r["Game"],
             "TOI": "—" if pd.isna(r.get("TOI")) else f"{r['TOI']:.1f}"}
        for c in metric_cols:
            if c in _SEASON_ONLY_COLS or c not in gp.columns:
                d[c] = "—"
            elif c in _BOX_FAMILY_SET and not r["_box_ok"]:
                d[c] = "—"
            else:
                d[c] = fmt(c, r[c])
        rows.append(d)
    _lead = ["Date", "Game"] + (["TOI"] if metric_cols else [])
    out = pd.DataFrame(rows, columns=_lead + metric_cols)

    _sit_txt = "5v5" if bucket == "5v5" else bucket
    st.markdown(f"**{name} — game log, {_lbl}**  ·  {len(gp)} GP")
    _cap = (f"One row per game, newest first, with the **same columns as the season "
            f"table** for the selected families; the top **Season** row repeats the "
            f"season table. TOI and the possession / xG / PDO / CCG columns follow "
            f"the Situation filter (**{_sit_txt}**); NFI, Quality Games (✓ = a "
            f"quality game, ✗ = not, ½ = tie, — = below the 8-min / 5-attempt floor) "
            f"and Elite Exposure are 5v5; the Box Score is all situations. Per game, "
            f"RelNFI / RelxG are raw on-ice minus team-without-player rates (the "
            f"season values are zone-adjusted / season-pooled). OZI–TZI per game use "
            f"that game's faceoff-started shifts on the season's 0-100 scale (50 = "
            f"season average; only a handful of shifts per game, so they swing). "
            f"Ratings, NFI RAPM / ITI / cG RAPM and EDGE are season or multi-season "
            f"constructs with no single-game value — they show on the Season row.")
    if str(season) == "20262027":
        _gd = dict(zip(meta["game_id"], meta["game_date"])) if not meta.empty else {}
        _on = gp.loc[gp["_onice_ok"], "game_id"]
        _bx = gp.loc[gp["_box_ok"], "game_id"]
        _t_on = max((_gd.get(x, "") for x in _on), default="")
        _t_bx = max((_gd.get(x, "") for x in _bx), default="")
        if _t_on and _t_bx and _t_on < _t_bx:
            _cap += (f"  ·  **Data freshness:** box score through {_t_bx}; on-ice "
                     f"stats through {_t_on} — newer games show “—” there until the "
                     "next on-ice refresh.")
    if not metric_cols:
        _cap = ("One row per game, newest first. Pick a **metric family** above to "
                "fill in that family's per-game stats (the same columns as the season "
                "table).")
    st.caption(_cap)
    _show_df(out, width="stretch", hide_index=True)


def _render_player_profile(pid: int, same_pos: bool = False, families=None,
                           team=None, season_label=None) -> None:
    """Per-season trend table + auto-showing line charts for one player.
    families: optional list of metric families to show (None/empty = all).
    team: when set, cells also show the within-team rank as (league / team).
    season_label: the global Season filter — used to default-select the bar row."""
    disp, trend, metric_cols = _player_profile_table(pid, same_pos=same_pos,
                                                     families=families, team=team)
    if disp.empty:
        st.info("No per-season data available for this player.")
        return
    _show_fams = set(families) if families else set(PLAYER_FAMILY_COLS)
    # Elite Exposure charts (part of the Player Ratings family) are gated: shown
    # only when Player Ratings is explicitly picked (not the default all-families
    # view), and then they float first.
    _ctx_selected = ("Player Ratings" in _show_fams
                     and len(_show_fams) < len(PLAYER_FAMILY_COLS))
    cohort = "all skaters"
    nfi = load_nfi_player()
    _prow_any = nfi[nfi["player_id"] == int(pid)] if not nfi.empty else nfi
    _highlight_name = _prow_any["player_name"].iloc[0] if len(_prow_any) else None
    if same_pos:
        prow = _prow_any
        if len(prow):
            cohort = "defense" if str(prow["position"].iloc[0]) == "D" else "forwards"
    if team:
        _team_txt = "their own team's" if team == "__own__" else f"**{team}**"
        st.caption(f"Each value shows **(league / team)** rank — rank among "
                   f"**{cohort}** league-wide, then among {_team_txt} skaters that "
                   "season. NFI-S/60 (shots against): lowest = #1.")
    else:
        st.caption(f"Each value shows its **(rank)** — rank among **{cohort}** that "
                   "season. NFI-S/60 (shots against): lowest = #1.")
    _ev = _show_df(disp, width="stretch", hide_index=True, on_select="rerun",
                   selection_mode="single-row", key=f"pl_detail_{int(pid)}")
    _sel = getattr(getattr(_ev, "selection", None), "rows", None)
    _seasons = disp["Season"].astype(str).tolist()
    if _sel and 0 <= _sel[0] < len(_seasons):
        _yr = _seasons[_sel[0]]                 # user clicked a year
    else:
        _yr = _default_qg_year(season_label, _seasons)   # default to filter's year
        # If that row has no data for this player, fall back to the latest that does.
        if _yr and all(pd.isna(v) for v in _player_qg_vals(pid, trend, _yr).values()):
            _wd = [s for s in _seasons
                   if any(pd.notna(v) for v in _player_qg_vals(pid, trend, s).values())]
            if _wd:
                _yr = _wd[-1]
    # View-mode toggle — mutually exclusive, sits ABOVE the bar chart. "Show
    # current year data" (default) renders the bar charts for the selected row;
    # "Year over year" replaces them with the season-by-season line charts;
    # "Shot map" replaces them with the rink shot chart.
    with st.container(key="players_view_mode_box"):
        st.markdown(
            f"<div style='color:{PALETTE['text']}; font-size:1.15rem; "
            "font-weight:700; margin-bottom:0.2rem;'>View</div>",
            unsafe_allow_html=True)
        st.markdown(
            "<style>.st-key-players_view_mode_box "
            "[data-testid='stRadio'] label p{font-size:1.05rem !important; "
            "font-weight:600;}</style>",
            unsafe_allow_html=True)
        view_mode = st.radio(
            "View", ["Show current year data", "Year over year", "Game log", "Shot map",
                     "Goal Anatomy"],
            horizontal=True, key="players_view_mode", label_visibility="collapsed")
    if view_mode == "Goal Anatomy":
        _render_player_goal_anatomy(int(pid))

    if view_mode == "Game log":
        _gl_nm = (_highlight_name or f"Player {pid}")
        _render_game_log(int(pid), _gl_nm, season_label, families)

    if view_mode == "Shot map":
        _pteam = (str(_prow_any.sort_values("season")["team"].iloc[-1])
                  if len(_prow_any) and "team" in _prow_any.columns
                  and pd.notna(_prow_any["team"].iloc[0]) else None)
        _ppos = (str(_prow_any["position"].iloc[0])
                 if len(_prow_any) and "position" in _prow_any.columns
                 and pd.notna(_prow_any["position"].iloc[0]) else None)
        _nm = _highlight_name or f"Player {pid}"
        if _ppos:
            _nm = f"{_nm} ({_ppos})"
        # When the user clicked a trend-table row, show that year's shots.
        # Otherwise default to the 2-year average (not the global Season filter).
        _shot_yr = (_yr if (_sel and 0 <= _sel[0] < len(_seasons))
                    else "2yr avg (24-26)")
        _pteam = load_player_season_primary_team().get(
            (int(pid), SEASON_KEY.get(_shot_yr)), _pteam)
        _render_shot_chart("player", int(pid), _nm, _pteam, _shot_yr,
                           playoffs=False)

    def _chart(title: str, cols: list[str], ydomain=None) -> None:
        import altair as alt
        ys = [c for c in cols if c in trend.columns and trend[c].notna().any()]
        if not ys:
            return
        st.caption(title)
        long = (trend[["Season"] + ys].melt("Season", var_name="Metric",
                value_name="value").dropna(subset=["value"]))
        # ydomain (when given) fixes a comparable spread; otherwise tighten to
        # the actual data range so season-to-season movement is visible
        # instead of flattened by a wide auto-zero domain.
        _ysc = alt.Scale(domain=ydomain or _tight_domain(long["value"]))
        ch = alt.Chart(long).mark_line(point=True, strokeWidth=2.5).encode(
            x=alt.X("Season:N", title=None),
            y=alt.Y("value:Q", title=None, scale=_ysc),
            color=alt.Color("Metric:N", sort=ys, legend=alt.Legend(
                orient="bottom", title=None, symbolType="stroke", symbolStrokeWidth=2.5),
                scale=alt.Scale(domain=ys,
                                range=[_CHART_COLORS.get(c, _CHART_SECOND) for c in ys])),
            tooltip=["Season:N", "Metric:N", alt.Tooltip("value:Q", format=".2f")]
            ).properties(height=300)
        _show_chart(ch, dl_name=title.split(" (")[0].replace(" ", "-"))

    if view_mode == "Year over year":
        # Line charts — ALL of them still show regardless of which metric-family
        # pills are selected above (the pills filter the table + team scatters),
        # but whichever family is currently toggled on moves to the TOP of this
        # section, so the pills also control what you see first here.
        # One chart per scale so none flattens; y-axes zoom to each chart's own
        # data range so season-to-season movement is visible.
        _yoy_charts = [
            ("Quality Games", lambda: _qg_combined_line(trend)),
            # Player Ratings — right after QG (matches column order): EV + PP rating
            # trajectory, then Elite Exposure, then PK liability CI.
            ("Player Ratings", lambda: _chart(
                   "Ratings over time (Elite Rating, PP Rating) — 0–100",
                   ["Elite Rating", "PP Rating"], ydomain=[0, 100])),
            ("Player Ratings", lambda: _chart(
                   "Elite Exposure over time (Elite Exposure%, Elite Support%, Elite xGF%)",
                   ["Elite Exposure%", "Elite Support%", "Elite xGF%"])),
            ("Player Ratings", lambda: _pk_line_chart(trend)),
            ("xG", lambda: _chart("On-ice xG per 60 (xGF/60, xGA/60)", ["xGF/60", "xGA/60"])),
            ("xG", lambda: _chart("Relative xG % (RelxG%, RelxG-F%, RelxG-A%)",
                   ["RelxG%", "RelxG-F%", "RelxG-A%"])),
            ("xG", lambda: _chart("PDOxG (5v5) — luck net of shot quality", ["PDOxG"])),
            ("CCG", lambda: _chart(
                   "Chaos Created Goals per 60 (CCG/60, Rel-CCG/60)",
                   ["CCG/60", "Rel-CCG/60"])),
            ("Net Front Impact", lambda: _chart(
                   "RelNFI family (RelNFI%, RelNFI-A%, RelNFI-S%)",
                   ["RelNFI%", "RelNFI-A%", "RelNFI-S%"])),
            # Per-season zone indices kept in the drill-in (the main rankings table
            # uses ITI instead). ITI is a single 3-season-pooled value, not a line.
            ("Zone Impact", lambda: _chart(
                   "Zone Impact index 0–100 (OZI, DZI, NZI, TZI) — 50 = average",
                   ["OZI", "DZI", "NZI", "TZI"], ydomain=[30, 70])),
            ("Zone Impact", lambda: _chart(
                   "OZ / DZ Start% (5v5 faceoffs, 50 = even)",
                   ["OZ Start%", "DZ Start%"])),
            ("Net Front Impact", lambda: _chart(
                   "Raw net-front rate per 60 (NFI-A/60, NFI-S/60)",
                   ["NFI-A/60", "NFI-S/60"])),
            ("Net Front Impact", lambda: _chart("NFI% (net-front share)", ["NFI%"])),
            ("EDGE", lambda: _chart("EDGE Zone-Time % (OZ, DZ)", ["EDGE OZ%", "EDGE DZ%"])),
            ("EDGE", lambda: _chart("EDGE Top Speed (mph)", ["EDGE Top Speed"])),
            ("EDGE", lambda: _chart("EDGE Speed Bursts (20+ mph, season total)",
                   ["EDGE Bursts 20+"])),
            ("EDGE", lambda: _chart("EDGE Distance Skated (mi)", ["EDGE Distance (mi)"])),
            # Last line graph: xGF% across the three matchup difficulties over time.
            ("Player Ratings", lambda: _chart(
                   "xGF% by matchup difficulty (Easy, Mid, Elite) — 50 = even",
                   ["Easy xGF%", "Mid xGF%", "Elite xGF%"])),
        ]
        # Keep the matchup-difficulty line dead last even when Player Ratings floats
        # to the top (the user asked for it as the final line graph).
        _last_line = _yoy_charts[-1]
        _rest = _yoy_charts[:-1]
        for _fam, _fn in (sorted(_rest, key=lambda item: item[0] not in _show_fams) + [_last_line]):
            _fn()          # all lines always show; the selected family floats first
    elif view_mode == "Show current year data":
        # Current-year bars: the combined NFI+xG Quality-Games panel (one
        # download covers both) and the hard-locked Zone Impact bar — both on
        # the same fixed 30–75 y-axis. 50 = baseline; above = better/more
        # O-zone time, below = worse/less.
        # CCG bars float to the top when the CCG family is the focused selection;
        # otherwise they render right after the QG (NFI + xG) bars.
        # Fixed order, matching the column order above the charts:
        # Quality Games -> Player Ratings (Elite + PP) -> CCG -> Zone Impact.
        _all_qg_vals = _player_qg_vals(pid, trend, _yr)
        _qg_paired_bar_chart(
            _all_qg_vals, _yr,
            caption="Quality Games % vs **50**.",
            dl_prefix="QG-bars")
        # Player Ratings — right after QG. Elite Rating + PP Rating on the shared
        # 50-baseline diverging bar (both 0-100, 50 = positional average). Elite
        # Exposure + PK liability stay year-over-year (in the YoY view only).
        _rating_vals = _player_rating_vals(pid, trend, _yr)
        if any(pd.notna(v) for v in _rating_vals.values()):
            _qg_bar_chart(_rating_vals, _yr,
                          caption="**Player Ratings** vs the **50 baseline** (bar up = above "
                                  "50, down = below; darker = further). Elite Rating = overall "
                                  "5v5 value, PP Rating = power-play value (both 0-100, 50 = "
                                  "positional average).",
                          dl_prefix="Rating-bars", title="Player Ratings",
                          ydomain=[0, 100])   # full 0-100 (ratings spread wider than QG)
        _ccg_vals = _player_ccg_vals(pid, trend, _yr)
        _ccg_bar_chart(_ccg_vals, _yr, dl_prefix="CCG-bars",
                       title="Chaos Created Goals / 60")
        _zone_vals = _player_zone_vals(pid, trend, _yr)
        _qg_bar_chart(_zone_vals, _yr,
                     caption="Zone Impact index vs **50** (league average).",
                     dl_prefix="Zone-bars", ydomain=_PROFILE_BAR_YDOM,
                     title="Zone Impact Index")
        # Last bar: on-ice xGF% by matchup difficulty (Easy / Mid / Elite), 50 = even.
        _ctx_xgf_vals = _player_ctx_xgf_vals(pid, trend, _yr)
        if any(pd.notna(v) for v in _ctx_xgf_vals.values()):
            _qg_bar_chart(_ctx_xgf_vals, _yr,
                          caption="**xGF% by matchup difficulty** vs the **50 baseline** "
                                  "(bar up = out-chancing, down = out-chanced). Easy → Mid → "
                                  "Elite: a steep drop = fine at his level but over his head vs "
                                  "elites; underwater vs Easy = the genuine red flag.",
                          dl_prefix="Matchup-xGF-bars", title="xGF% by Matchup Difficulty")
        st.caption("↕ Click a different year (or the 2yr row) above to change the bars.")

    # Team scatters — shown regardless of which family pills are selected,
    # auto-scoped to this player's own team, so a drill-in gives an immediate
    # team-context view. Suppressed in "Shot map" view, which is meant to be
    # the shot chart on its own.
    if view_mode != "Shot map":
        # Follow the clicked year, else the page's Season filter.
        _sc_label = season_label
        if _sel and 0 <= _sel[0] < len(_seasons):
            _sc_label = "2yr (2024–2026)" if _yr == "2yr avg (24-26)" else _yr
        _render_team_scatters(_sc_label, same_pos, cohort, _highlight_name, pid=int(pid))


def _render_team_scatters(season_label: str, same_pos: bool,
                          cohort: str, highlight_name: str, dl_suffix: str = "-drill",
                          heading_prefix: str = "", pid: int = None,
                          team: str = None) -> None:
    """The team-scatter charts (PDO/xG%, NFI%/xG%, EDGE zone, Zone Starts, EDGE
    speed, …) for one team: `team` directly (team profile), or the team player
    `pid` belongs to in the selected season (player drill-in) — the club he
    played the most games for that season, see _assign_scope_team."""
    _my_team = team
    if pid is not None:
        _lf = _team_scatter_frame(season_label or "4yr (2022-2026)")
        _me = (_lf.loc[_lf["player_id"] == pid, "Team"].dropna()
               if not _lf.empty else pd.Series(dtype=object))
        if _me.empty:
            st.caption(f"No team scatters: he has no {season_label} data.")
            return
        _my_team = str(_me.iloc[0])
    if not _my_team:
        return
    # Uses the page's actual season filter now that OZ/DZ Start% has a
    # real per-season cut (previously force-pooled to always have Start%
    # data, which meant a team's roster here could include players from
    # any of the last 4 seasons — e.g. a long-retired player still
    # showing up under their old team when viewing a recent season).
    _team_frame = _team_scatter_frame(season_label or "4yr (2022-2026)", team=_my_team)
    # Keep the full-roster (both-position) copy for the speed scatter, which
    # always shows Forwards AND Defense sub-charts regardless of the drilled-in
    # player's position — the same_pos restriction below would otherwise strip
    # out the other position group.
    _team_frame_allpos = _team_frame
    # Respect the "Rank against Defense/Forwards only" choice above — a
    # same_pos view should scatter against the player's own position
    # group on the team, not the whole roster.
    if same_pos and not _team_frame.empty and "position" in _team_frame.columns:
        _pos_code = "D" if cohort == "defense" else "F"
        _team_frame = _team_frame[_team_frame["position"] == _pos_code]
    if _team_frame.empty:
        return
    # True league-wide frame (no team filter) — needed for any "league average"
    # crosshair on a team-scoped chart, since _team_frame itself is only this
    # player's own team and averaging it would silently compute a TEAM average
    # and mislabel it "league average".
    _league_frame = _team_scatter_frame(season_label or "4yr (2022-2026)")
    _scope_txt = f" ({cohort})" if same_pos else ""
    _yl = season_label or "4yr (2022-2026)"
    st.markdown(f"<h3 style='color:{PALETTE['text']}; margin-top:1.5rem;'>{heading_prefix}{_my_team} "
                f"Team Scatters{_scope_txt}</h3>", unsafe_allow_html=True)
    if {"PDOxG", "xG_QG_pct"}.issubset(_team_frame.columns):
        st.markdown(f"<h4 style='color:{PALETTE['text']}; margin-top:1rem;'>PDOxG vs "
                    f"xG-QG%</h4>", unsafe_allow_html=True)
        _pdoxg_xgqg_scatter(_team_frame, True, dl_suffix=dl_suffix, highlight_name=highlight_name,
                            year_label=_yl)
        _rapm_twin(_pdoxg_xgqg_scatter, "PDOxG vs xG RAPM-QG%", _team_frame, ("PDOxG", "xG RAPM-QG%"),
                   True, dl_suffix=dl_suffix, highlight_name=highlight_name, year_label=_yl)
    if {"PDOxG", "NFI_QG_pct"}.issubset(_team_frame.columns):
        st.markdown(f"<h4 style='color:{PALETTE['text']}; margin-top:1rem;'>PDOxG vs "
                    f"NFI-QG%</h4>", unsafe_allow_html=True)
        _pdoxg_nfiqg_scatter(_team_frame, True, dl_suffix=dl_suffix, highlight_name=highlight_name,
                             year_label=_yl)
    if {"xG_QG_pct", "NFI_QG_pct"}.issubset(_team_frame.columns):
        st.markdown(f"<h4 style='color:{PALETTE['text']}; margin-top:1rem;'>xG-QG% vs "
                    f"NFI-QG%</h4>", unsafe_allow_html=True)
        _xgqg_nfiqg_scatter(_team_frame, True, dl_suffix=dl_suffix, highlight_name=highlight_name,
                            year_label=_yl)
        _rapm_twin(_xgqg_nfiqg_scatter, "xG RAPM-QG% vs NFI-QG%", _team_frame, ("xG RAPM-QG%", "NFI_QG_pct"),
                   True, dl_suffix=dl_suffix, highlight_name=highlight_name, year_label=_yl)
    if {"xG_QG_pct", "xG%"}.issubset(_team_frame.columns):
        st.markdown(f"<h4 style='color:{PALETTE['text']}; margin-top:1rem;'>xG-QG% vs "
                    f"xG%</h4>", unsafe_allow_html=True)
        _xgqg_xg_scatter(_team_frame, True, dl_suffix=dl_suffix, highlight_name=highlight_name,
                         year_label=_yl)
        _rapm_twin(_xgqg_xg_scatter, "xG RAPM-QG% vs xG RAPM%", _team_frame, ("xG RAPM-QG%", "xG RAPM%"),
                   True, dl_suffix=dl_suffix, highlight_name=highlight_name, year_label=_yl)
    # Exposure vs xGF% by matchup difficulty — Elite, then Mid, then Easy (read
    # down to see how the player holds up as competition eases). Right after the
    # Quality-Games team scatters (column order).
    for _tier, _lbl in (("elite", "Elite Exposure vs Elite xGF%"),
                        ("mid", "Mid Exposure vs Mid xGF%"),
                        ("easy", "Easy Exposure vs Easy xGF%")):
        st.markdown(f"<h4 style='color:{PALETTE['text']}; margin-top:1rem;'>"
                    f"{heading_prefix}{_lbl}</h4>", unsafe_allow_html=True)
        _ctx_scatter(_yl, team=_my_team, highlight_name=highlight_name, tier=_tier)
        st.markdown(f"<h4 style='color:{PALETTE['text']}; margin-top:1rem;'>"
                    f"{heading_prefix}{_lbl.replace('xGF%', 'RAPM xGF%')}</h4>", unsafe_allow_html=True)
        _ctx_scatter(_yl, team=_my_team, highlight_name=highlight_name, tier=_tier, rapm=True)
    if {"PDOxG", "xG%"}.issubset(_team_frame.columns):
        st.markdown(f"<h4 style='color:{PALETTE['text']}; margin-top:1rem;'>PDOxG vs "
                    f"xG%</h4>", unsafe_allow_html=True)
        _pdo_xg_scatter(_team_frame, True, dl_suffix=dl_suffix, highlight_name=highlight_name,
                       year_label=_yl)
        _rapm_twin(_pdo_xg_scatter, "PDOxG vs xG RAPM%", _team_frame, ("PDOxG", "xG RAPM%"),
                   True, dl_suffix=dl_suffix, highlight_name=highlight_name, year_label=_yl)
    if {"PDOxG", "NFI%"}.issubset(_team_frame.columns):
        st.markdown(f"<h4 style='color:{PALETTE['text']}; margin-top:1rem;'>PDOxG vs "
                    f"NFI%</h4>", unsafe_allow_html=True)
        _pdo_nfi_scatter(_team_frame, True, dl_suffix=dl_suffix, highlight_name=highlight_name,
                        year_label=_yl)
    if {"NFI%", "xG%"}.issubset(_team_frame.columns):
        st.markdown(f"<h4 style='color:{PALETTE['text']}; margin-top:1rem;'>NFI% vs "
                    f"xG%</h4>", unsafe_allow_html=True)
        _nfi_xg_scatter(_team_frame, True, dl_suffix=dl_suffix, highlight_name=highlight_name,
                       year_label=_yl)
        _rapm_twin(_nfi_xg_scatter, "NFI% vs xG RAPM%", _team_frame, ("NFI%", "xG RAPM%"),
                   True, dl_suffix=dl_suffix, highlight_name=highlight_name, year_label=_yl)
    if {"ITI", "xG%"}.issubset(_team_frame.columns):
        st.markdown(f"<h4 style='color:{PALETTE['text']}; margin-top:1rem;'>ITI vs "
                    f"xG%</h4>", unsafe_allow_html=True)
        _iti_xg_scatter(_team_frame, True, dl_suffix=dl_suffix, highlight_name=highlight_name,
                       year_label=_yl)
        _rapm_twin(_iti_xg_scatter, "ITI vs xG RAPM%", _team_frame, ("ITI", "xG RAPM%"),
                   True, dl_suffix=dl_suffix, highlight_name=highlight_name, year_label=_yl)
    if {"NZ FO%", "OZ Start%"}.issubset(_team_frame.columns):
        st.markdown(f"<h4 style='color:{PALETTE['text']}; margin-top:1rem;'>Zone Starts: O-Zone "
                    f"Share vs Neutral-Zone Share</h4>", unsafe_allow_html=True)
        _zone_start_scatter(_team_frame, True, dl_suffix=dl_suffix, highlight_name=highlight_name,
                           year_label=_yl)
    if {"EDGE DZ%", "EDGE OZ%"}.issubset(_team_frame.columns):
        st.markdown(f"<h4 style='color:{PALETTE['text']}; margin-top:1rem;'>EDGE: D-Zone vs "
                    f"O-Zone Time%</h4>", unsafe_allow_html=True)
        _edge_zone_scatter(_team_frame, True, dl_suffix=dl_suffix, highlight_name=highlight_name,
                          year_label=_yl)
    if {"EDGE OZ%", "DZ Start%"}.issubset(_team_frame.columns):
        st.markdown(f"<h4 style='color:{PALETTE['text']}; margin-top:1rem;'>EZI: EDGE O-Zone "
                    f"Time vs D-Zone Starts</h4>", unsafe_allow_html=True)
        _ezi_scatter(_team_frame, True, dl_suffix=dl_suffix, highlight_name=highlight_name,
                    year_label=_yl)
    if {"EDGE Top Speed", "EDGE Bursts 20+"}.issubset(_team_frame_allpos.columns):
        _edge_speed_scatter(_team_frame_allpos, True, dl_suffix=dl_suffix, highlight_name=highlight_name,
                           year_label=_yl, league_df=_league_frame)


# ===========================================================================
# Playoff loaders — every producer wrote per playoff season PLUS an
# `all_playoffs` pooled row. The app shows only the pooled view (per the spec);
# the Min-TOI / Min-Shots sliders do the thresholding. Each loader returns the
# all_playoffs rows in the same schema its regular counterpart yields.
# The playoff player NFI build now derives the team-relative RelNFI family
# (same on-ice − off-ice per-60 definition as the regular build), so the
# playoff Players view shows RelNFI%/-A%/-S% and sorts by RelNFI% like regular.
# ===========================================================================
PLAYOFF_SCOPE = "all_playoffs"


@st.cache_data(show_spinner=False, ttl=3600)
def load_nfi_player_playoffs() -> pd.DataFrame:
    fp = NFI_ADJ / "player_fully_adjusted_playoffs.csv"
    if not fp.exists():
        return pd.DataFrame()
    df = pd.read_csv(fp)
    df["season"] = df["season"].astype(str)
    if "toi_min" not in df.columns and "toi_sec" in df.columns:
        df["toi_min"] = df["toi_sec"] / 60
    return df[df["season"] == PLAYOFF_SCOPE].copy()


@st.cache_data(show_spinner=False, ttl=3600)
def load_qg_player_playoffs() -> pd.DataFrame:
    fp = REPO_ROOT / "Quality_Games" / "output" / "per_player_season_playoffs.csv"
    if not fp.exists():
        return pd.DataFrame()
    df = pd.read_csv(fp)
    df["season"] = df["season"].astype(str)
    df = df[df["season"] == PLAYOFF_SCOPE].copy()
    if "player_id" in df.columns:
        df["player_id"] = df["player_id"].astype("Int64")
    return df


@st.cache_data(show_spinner=False, ttl=3600)
def load_as_counts_playoffs() -> pd.DataFrame:
    """Raw attack/suppress per-60 (ES CNFI+MNFI on-ice for/against) per player,
    pooled all_playoffs, by ratio-of-sums — mirrors _as_rates."""
    fp = REPO_ROOT / "NFI" / "output" / "player_counts_by_state_zone_playoffs.csv"
    if not fp.exists():
        return pd.DataFrame()
    df = pd.read_csv(fp)
    df["season"] = df["season"].astype(str)
    df = df[(df["season"] == PLAYOFF_SCOPE) & (df["state"] == "ES")
            & (df["zone"].isin(["CNFI", "MNFI"]))].copy()
    if df.empty:
        return pd.DataFrame()
    g = df.groupby("player_id").agg(
        # Fenwick (blocks excluded) — the raw NFI-A/60 / NFI-S/60 source, matching
        # the regular path. Playoff counts file now carries the _fen columns.
        for_att=("onice_for_fen", "sum"),
        ag_att=("onice_ag_fen", "sum"),
        es_toi_min=("toi_min", "first"),   # ES TOI constant across CNFI/MNFI rows
    ).reset_index()
    ok = g["es_toi_min"] > 0
    g["NFI_A_rate"] = np.where(ok, g["for_att"] / g["es_toi_min"] * 60.0, np.nan)
    g["NFI_S_rate"] = np.where(ok, g["ag_att"] / g["es_toi_min"] * 60.0, np.nan)
    return g[["player_id", "NFI_A_rate", "NFI_S_rate"]]


@st.cache_data(show_spinner=False, ttl=3600)
def load_zone_playoffs() -> pd.DataFrame:
    """Name-keyed playoff OZI/DZI/NZI/TZI (0–100 index, 50 = position-group
    average) pooled across all playoff games, (player_name, _pos_group)-keyed
    exactly like load_zone_pooled. Built by build_zone_index100_playoffs.py.
    Playoff samples are short, so qualifying is by the 50-shift gate (no 20-GP
    floor) — a smaller set of players than the regular-season pool."""
    frames = []
    for pos_file, grp in (("forwards", "F"), ("defense", "D")):
        fp = ADJ / "zone_index100" / f"playoffs_{pos_file}.csv"
        if not fp.exists():
            continue
        d = pd.read_csv(fp)
        keep = [c for c in ("player_name", "OZI", "DZI", "NZI", "TZI")
                if c in d.columns]
        d = d[keep].copy()
        d["_pos_group"] = grp
        frames.append(d)
    if not frames:
        return pd.DataFrame()
    z = pd.concat(frames, ignore_index=True)
    return z.drop_duplicates(subset=["player_name", "_pos_group"], keep="first")


@st.cache_data(show_spinner=False, ttl=3600)
def load_zone_start_per_season_raw() -> pd.DataFrame:
    """Per-player, per-season 5v5 faceoff COUNTS by zone (every faceoff the
    player was on the ice for — NHL.com's basis), from
    Zones/output/zone_start_per_season.csv. Counts, so any scope can compute
    its own Start% by ratio-of-sums. No minimum-sample floor (a descriptive
    "who starts where" share, not a rating)."""
    fp = ZONES / "output" / "zone_start_per_season.csv"
    if not fp.exists():
        return pd.DataFrame()
    return pd.read_csv(fp, dtype={"season": str})


def _add_zone_start_shares(d: pd.DataFrame) -> pd.DataFrame:
    """OZ Start% = OZ / (OZ + DZ) faceoffs (NHL.com's formula, 50 = even),
    DZ Start% = 100 − OZ Start%, NZ FO% = NZ share of all faceoffs."""
    d = d.copy()
    ends = d["oz_faceoffs"] + d["dz_faceoffs"]
    total = ends + d["nz_faceoffs"]
    d["OZ Start%"] = d["oz_faceoffs"] / ends.where(ends > 0) * 100
    d["DZ Start%"] = d["dz_faceoffs"] / ends.where(ends > 0) * 100
    d["NZ FO%"] = d["nz_faceoffs"] / total.where(total > 0) * 100
    return d


def _zone_start_rate(scope_key: str) -> pd.DataFrame:
    """OZ/DZ Start% for one scope, via ratio-of-sums over the per-season raw
    faceoff counts (sum across the scope's seasons, then compute the
    share once) — the same pattern as _xg_onice_rates/_edge_distance_rate,
    so a single season, the 2yr pool, and the 4yr pool are all internally
    consistent instead of one being a different aggregation method."""
    d = load_zone_start_per_season_raw()
    if d.empty:
        return pd.DataFrame()
    if scope_key == "pooled":
        sub = d[d["season"].isin(POOLED_SEASONS)]
    elif scope_key == "pooled_2yr":
        sub = d[d["season"].isin(POOLED_2YR_SEASONS)]
    else:
        sub = d[d["season"] == str(scope_key)]
    if sub.empty:
        return pd.DataFrame()
    g = sub.groupby("player_id").agg(
        oz_faceoffs=("oz_faceoffs", "sum"), dz_faceoffs=("dz_faceoffs", "sum"),
        nz_faceoffs=("nz_faceoffs", "sum")).reset_index()
    return _add_zone_start_shares(g)[["player_id", "OZ Start%", "DZ Start%", "NZ FO%"]]


def _build_players_frame(season_label: str, playoffs: bool = False) -> tuple[pd.DataFrame, bool]:
    """Return (long per-player frame, is_pooled). NFI + QG, plus NZI/DZI/OZI in
    the pooled view only (zone data has no season axis)."""
    if playoffs:
        nfi = load_nfi_player_playoffs()
        if nfi.empty:
            return pd.DataFrame(), True
        base = nfi.copy()
        qg = load_qg_player_playoffs()
        if not qg.empty:
            qcols = ["player_id", "GP", "qualifying_GP", "xG_QG_pct", "NFI_QG_pct",
                     "RelNFI_QG_pct", "RelxG_QG_pct", "RelxG_pct",
                     "RelxG_F_pct", "RelxG_A_pct"]
            base = base.merge(qg[[c for c in qcols if c in qg.columns]],
                              on="player_id", how="left")
        zone = load_zone_playoffs()
        if not zone.empty:
            base["_pos_group"] = np.where(base["position"] == "D", "D", "F")
            base = base.merge(zone, on=["player_name", "_pos_group"], how="left")
        as_df = load_as_counts_playoffs()
        if not as_df.empty:
            base = base.merge(as_df, on="player_id", how="left")
        xg = _xg_onice_rates("pooled", playoffs=True)
        if not xg.empty and not base.empty:
            base = base.merge(xg, on="player_id", how="left")
        qgfa = _qg_fa_rates("pooled", playoffs=True)
        if not qgfa.empty and not base.empty:
            base = base.merge(qgfa, on="player_id", how="left")
        # PDO / PDOxG — pooled across all playoff games (build_pdo_sog_playoffs.py).
        pdo = _pdo_rate_playoffs()
        if not pdo.empty and not base.empty:
            base = base.merge(pdo, on="player_id", how="left")
        # NHL EDGE tracking — pooled across all playoff seasons a player appears
        # in (games-played-weighted average, raw totals ratio-of-summed).
        edge = _edge_rate_playoffs()
        if not edge.empty and not base.empty:
            base = base.merge(edge.rename(columns=_EDGE_REN), on="player_id", how="left")
            _ok_toi = base["toi_min"] > 0
            if "_dist_sum" in base.columns:
                base["EDGE Distance/60"] = np.where(
                    _ok_toi, base["_dist_sum"] / base["toi_min"] * 60.0, np.nan)
            base = base.drop(columns=[c for c in ("_dist_sum",) if c in base.columns])
        # Per-situation suite (situation toggle-driven). Playoffs pool all games.
        sit = _situation_metrics("pooled", _situation_toggle_state(), playoffs=True)
        if not sit.empty and not base.empty:
            base = base.merge(sit, on="player_id", how="left")
            base = _add_situation_rel(base, "pooled", _situation_toggle_state(), playoffs=True)
        base = base.drop(columns=[c for c in base.columns
                                  if c.startswith("_sr_") or c.startswith("_tr_")],
                         errors="ignore")
        base = _unify_situation_xg(base)
        _box = _box_score_scope("pooled", playoffs=True)
        if not _box.empty and not base.empty:
            base = base.merge(_box, on="player_id", how="left")
        return base, True

    nfi = load_nfi_player()
    if nfi.empty:
        return pd.DataFrame(), False
    qg = load_qg_player_season()
    key = SEASON_KEY.get(season_label, "pooled")
    # "pooled_2yr" is treated like the full pooled view but restricted to the
    # 2024–2026 seasons for the per-season-aware sources (NFI, QG). Zone Impact
    # has no season axis, so the 2yr view shows the all-season pooled zone
    # values (noted in the caption) — FOLLOW-UP: a true 2yr zone build.
    is_pooled = key in ("pooled", "pooled_2yr")

    if is_pooled:
        nfi_src = nfi if key == "pooled" else nfi[nfi["season"].isin(POOLED_2YR_SEASONS)]
        base = _aggregate_nfi_pooled(nfi_src)
        if not qg.empty:
            qg_src = qg if key == "pooled" else qg[qg["season"].isin(POOLED_2YR_SEASONS)]
            base = base.merge(_qg_pooled(qg_src), on="player_id", how="left")
        # Zone Impact: the 2yr view uses the real 2024-25+2025-26 pool
        # (2yr_recent files); the full pooled view uses the all-season build.
        zone = load_zone_2yr() if key == "pooled_2yr" else load_zone_pooled()
        if not zone.empty and not base.empty:
            base["_pos_group"] = np.where(base["position"] == "D", "D", "F")
            base = base.merge(zone, on=["player_name", "_pos_group"], how="left")
        ratings = load_ratings_2yr() if key == "pooled_2yr" else load_ratings_pooled()
        if not ratings.empty and not base.empty:
            base["_pos_group"] = np.where(base["position"] == "D", "D", "F")
            base = base.merge(ratings, on=["player_name", "_pos_group"], how="left")
        ctx = load_ctx_2yr() if key == "pooled_2yr" else load_ctx_pooled()
        if not ctx.empty and not base.empty:
            base["_pos_group"] = np.where(base["position"] == "D", "D", "F")
            base = base.merge(ctx, on=["player_name", "_pos_group"], how="left")
        # PP/PK has no pooled source file (per-season only), so aggregate the
        # per-season ratings on the fly — otherwise pooled/2yr leaderboards showed
        # no PP/PK while the drill-in (per-season trend) did.
        pppk_pool = load_pppk_pooled(key)
        if not pppk_pool.empty and not base.empty:
            base["_pos_group"] = np.where(base["position"] == "D", "D", "F")
            base = base.merge(pppk_pool, on=["player_name", "_pos_group"], how="left")
        zstart = _zone_start_rate(key)
        if not zstart.empty and not base.empty:
            base = base.merge(zstart, on="player_id", how="left")
    else:
        base = nfi[nfi["season"] == SEASON_KEY[season_label]].copy()
        if not qg.empty:
            qcols = ["player_id", "season", "GP", "qualifying_GP",
                     "xG_QG_pct", "NFI_QG_pct",
                     "RelNFI_QG_pct", "RelxG_QG_pct", "RelxG_pct",
                     "RelxG_F_pct", "RelxG_A_pct",
                     "teams_in_season"]  # for multi-team display + filter
            base = base.merge(qg[[c for c in qcols if c in qg.columns]],
                              on=["player_id", "season"], how="left")
        # Per-season Zone Impact (uncapped per-season files), name-keyed on
        # (player_name, pos-group) like the pooled/2yr zone joins.
        zone = load_zone_per_season(SEASON_KEY[season_label])
        if not zone.empty and not base.empty:
            base["_pos_group"] = np.where(base["position"] == "D", "D", "F")
            base = base.merge(zone, on=["player_name", "_pos_group"], how="left")
        ratings = load_ratings_per_season(SEASON_KEY[season_label])
        if not ratings.empty and not base.empty:
            base["_pos_group"] = np.where(base["position"] == "D", "D", "F")
            base = base.merge(ratings, on=["player_name", "_pos_group"], how="left")
        ctx = load_ctx_per_season(SEASON_KEY[season_label])
        if not ctx.empty and not base.empty:
            base["_pos_group"] = np.where(base["position"] == "D", "D", "F")
            base = base.merge(ctx, on=["player_name", "_pos_group"], how="left")
        pppk = load_pppk_per_season(SEASON_KEY[season_label])   # PP/PK (per-season only)
        if not pppk.empty and not base.empty:
            base["_pos_group"] = np.where(base["position"] == "D", "D", "F")
            base = base.merge(pppk, on=["player_name", "_pos_group"], how="left")
        zstart = _zone_start_rate(SEASON_KEY[season_label])
        if not zstart.empty and not base.empty:
            base = base.merge(zstart, on="player_id", how="left")

    # Raw attack/suppress per-60 (ES CNFI+MNFI on-ice for/against), scoped to the
    # same seasons as the view via ratio-of-sums. Joins on player_id.
    as_df = _as_rates(key)
    if not as_df.empty and not base.empty:
        base = base.merge(as_df, on="player_id", how="left")
    # On-ice xGF/60 and xGA/60, same ratio-of-sums scoping.
    xg = _xg_onice_rates(key)
    if not xg.empty and not base.empty:
        base = base.merge(xg, on="player_id", how="left")
    # PDO (5v5, SOG-based shooting%+save% luck proxy) — raw context column
    # beside xG. Regular season only.
    pdo = _pdo_rate(key)
    if not pdo.empty and not base.empty:
        base = base.merge(pdo, on="player_id", how="left")
    # NHL EDGE tracking columns — a separate metric family, different basis
    # than NZI/DZI/OZI (see edge/README.md). Regular season only.
    edge = _edge_rate(key)
    if not edge.empty and not base.empty:
        base = base.merge(edge, on="player_id", how="left")
    # EZI (EDGE Zone Impact) — how much more/less EDGE O-zone TIME a player
    # gets than their O-zone faceoff STARTS predict. See _add_ezi docstring.
    base = _add_ezi(base)
    # EDGE distance skated, normalized to a per-60-minutes rate (ratio-of-sums,
    # not games-weighted averaging — see _edge_distance_rate docstring).
    edge_dist_rate = _edge_distance_rate(key)
    if not edge_dist_rate.empty and not base.empty:
        base = base.merge(edge_dist_rate, on="player_id", how="left")
    # EDGE 20+ mph speed bursts per 60 (all-situations bursts / all-situations
    # TOI) — restored now that per-situation TOI exists.
    edge_burst_rate = _edge_bursts_rate(key)
    if not edge_burst_rate.empty and not base.empty:
        base = base.merge(edge_burst_rate, on="player_id", how="left")
    # Quality-Games For/Against (xG-QG-F/A%, NFI-QG-F/A%), ratio-of-sums pooling.
    qgfa = _qg_fa_rates(key)
    if not qgfa.empty and not base.empty:
        base = base.merge(qgfa, on="player_id", how="left")
    # Per-situation possession/xG/individual suite — reflects the situation
    # toggle (5v5 / PP / PK / 4v4 / 3v3 / All). Additive "Sit " columns.
    sit = _situation_metrics(key, _situation_toggle_state(), playoffs=False)
    if not sit.empty and not base.empty:
        base = base.merge(sit, on="player_id", how="left")
        base = _add_situation_rel(base, key, _situation_toggle_state(), playoffs=False)
    base = base.drop(columns=[c for c in base.columns
                              if c.startswith("_sr_") or c.startswith("_tr_")],
                     errors="ignore")
    base = _unify_situation_xg(base)
    # Box-score counting stats (Box Score metric family).
    _box = _box_score_scope(key, playoffs=False)
    if not _box.empty and not base.empty:
        base = base.merge(_box, on="player_id", how="left")
    # RAPM-adjusted xG Quality Games + matchup shares for this scope.
    _xc = _xg_ctx_rates(key)
    if not _xc.empty and not base.empty:
        base = base.merge(_xc, on="player_id", how="left")
    # RAPM (3-season pooled 2024-27, 5v5) — a static per-player attribute keyed by
    # player_id, shown identically in every non-playoff scope. Raw net/A/S + CI +
    # clears-zero + collinearity columns; the display strings are built in
    # render_players. See rapm/output/README.md.
    _rapm = load_rapm_5v5()
    if not _rapm.empty and not base.empty:
        _rcols = ["player_id"]
        for _b in ("nfi_rapm", "iti", "cg_rapm", "xg_rapm"):
            for _suf in ("", "_a", "_s"):
                _rcols += [f"{_b}{_suf}", f"{_b}{_suf}_lo", f"{_b}{_suf}_hi",
                           f"{_b}{_suf}_clears_zero"]
        _rcols += ["collinearity_flag", "top_linemate", "share_with_top_linemate"]
        base = base.merge(_rapm[[c for c in _rcols if c in _rapm.columns]],
                          on="player_id", how="left")
    # Put traded players on the team they played most for that season. The
    # leaderboard later re-labels the display team as "OLD / NEW", but charts and
    # own-team ranks read this single-team column.
    base = _assign_scope_team(base, season_label)
    return base, is_pooled


# Box-score display columns (a metric family on the Player List, not a tab).
# Defined here so PLAYER_FAMILY_COLS below can reference it.
BOX_FAMILY_COLS = ["G", "A1", "A2", "A", "Pts", "PrimP", "PPP", "SHP",
                   "PPG Share%", "PPA Share%", "Shots", "Shot%", "GWG",
                   "Reb Created", "TK", "GV", "Hits", "Hits Taken", "Blocks",
                   "Min Pen", "Maj Pen", "PIM", "Pen Drawn",
                   "SO G", "SO Att", "SO%", "FO W", "FO L", "FO%"]
# Box counting stats are shown value-only in the per-season drill-in (not ranked
# there — the main leaderboard is where box stats rank/sort).
_BOX_FAMILY_SET = set(BOX_FAMILY_COLS)

# Player List metric families — the collapse filter toggles each group's columns
# (display names, post-rename). Identity columns (Player/Pos/Team/GP/TOI) always
# show.
PLAYER_FAMILY_COLS = {
    # Quality Games = the "-QG%" metrics only (share of games that were "quality").
    # Shown FIRST.
    "Quality Games": ["xG-QG%", "xG-QG-F%", "xG-QG-A%", *XG_CTX_QG, "RelxG-QG%",
                      "RelxG-QG-F%", "RelxG-QG-A%",
                      "NFI-QG%", "NFI-QG-A%", "NFI-QG-S%", "RelNFI-QG%",
                      "RelNFI-QG-A%", "RelNFI-QG-S%"],
    # Player Ratings — EV (5v5) player quality: Rating is a 0-100 index (~50 =
    # position-group average), Rating Tier is Elite / Middle / Poor
    # (build_player_ratings.py). PLUS same-season Elite Exposure — quality of
    # competition (3 buckets, each >=1 elite & 0 poor) + elite teammate support +
    # on-ice xGF in exposure shifts (build_elite_context.py). Shown SECOND.
    "Player Ratings": ["Elite Rating", "Elite Rating Tier",
                       "Elite Exposure%", "Elite Exposure F%", "Elite Exposure D%",
                       "Elite Support%", "Elite xGF%", "Mid xGF%", "Easy xGF%", *XG_CTX_TIER,
                       "Elite ixG", "Mid ixG", "Easy ixG",
                       "PP Rating", "PP Tier", "PK Rating", "PK Flag"],
    # xG core — situation-driven (they follow the Situation filter). PDOxG stays
    # here (it's an xG-adjusted luck metric).
    "xG": ["xGF/60", "xGA/60", "xG%", "xG RAPM%", "xG RAPM% CI", "xG RAPM-A", "xG RAPM-A CI",
           "xG RAPM-S", "xG RAPM-S CI", "RelxG%", "RelxG-F%", "RelxG-A%", "PDOxG"],
    # CCG (Chaos Created Goals) — count, per-60, both team-relative forms, plus
    # cG RAPM (3-season-pooled on-ice chaos-goal effect, net/A/S).
    "CCG": ["CCG", "CCG/60", "Rel-CCG", "Rel-CCG/60",
            "cG RAPM", "cG RAPM CI", "cG RAPM-A", "cG RAPM-A CI",
            "cG RAPM-S", "cG RAPM-S CI"],
    # Advanced Stats — PDO plus the possession/individual suite (the tail of the
    # old xG family).
    "Advanced Stats": (["PDO"] + _SIT_PLAIN),
    # Net Front Impact — relative + raw NFI, plus NFI RAPM (3-season-pooled on-ice
    # NFI-zone effect, net/A/S).
    "Net Front Impact": ["NFI RAPM", "NFI RAPM CI", "NFI RAPM-A", "NFI RAPM-A CI",
                         "NFI RAPM-S", "NFI RAPM-S CI",
                         "RelNFI%", "RelNFI-A%", "RelNFI-S%", "NFI%",
                         "NFI-A/60", "NFI-S/60"],
    # Zone Impact — ITI (3-season-pooled zone-time RAPM) leads on the MAIN leaderboard
    # (the OZI/DZI/NZI/TZI indices are kept out of the leaderboard's column list), but
    # the family still CLAIMS OZI/DZI/NZI/TZI so the per-season drill-in shows them as
    # the detailed breakdown + faceoff-start shares.
    "Zone Impact": ["DZ Start%", "NZ FO%", "OZ Start%",
                    "ITI", "ITI CI", "ITI-A", "ITI-A CI", "ITI-S", "ITI-S CI",
                    "OZI", "DZI", "NZI", "TZI"],
    # NHL EDGE tracking — a separate basis than NZI/DZI/OZI (player-position,
    # all-situations/EV tracking vs strict 5v5 faceoff-started PBP). See
    # edge/README.md. OZ/DZ Start% is NOT EDGE data (it's my own PBP faceoff
    # data), but it's shown here too (as well as under Zone Impact) since it's
    # directly comparable context alongside EDGE's own zone-time% — the
    # methodology tab spells out the different source/definition so it's not
    # mistaken for an EDGE-API stat.
    "EDGE": _EDGE_VALUE_DISP + ["DZ Start%", "NZ FO%", "OZ Start%"],
    # Box score — NHL counting stats (all situations; not situation-filtered).
    "Box Score": BOX_FAMILY_COLS,
    # Shot Charts — NOT table columns. A special family: when a TEAM is selected it
    # replaces the leaderboard with a grid of every skater's shot chart (handled in
    # render_players via _render_team_shot_grid). Empty col list so the normal
    # column machinery adds nothing for it.
    "Shot Charts": [],
}
# Columns the drill-in copies from the leaderboard frame each season (every
# family column except the pooled RAPM block, plus GP).
_LB_PARITY_COLS = ["GP"] + [c for c in dict.fromkeys(
    col for cols in PLAYER_FAMILY_COLS.values() for col in cols)
    if c not in _RAPM_DISP_COLS]


def _team_scatter_frame(season_label: str, team: str = None) -> pd.DataFrame:
    """Player-level frame with everything the 4 team-scatter charts need (PDO,
    xG, NFI%, OZ/DZ Start%, EDGE speed/bursts) — one shared build so the main
    leaderboard and the drill-in's auto team-scatters use identical data.
    Optionally filtered to one team."""
    base, _ = _build_players_frame(season_label)
    if base.empty:
        return pd.DataFrame()
    base = base.rename(columns={"player_name": "Player", "team": "Team",
                                "NFI_pct": "NFI%", "toi_min": "TOI",
                                "RelxG_pct": "RelxG%", "RelxG_F_pct": "RelxG-F%",
                                "RelxG_A_pct": "RelxG-A%", **_EDGE_REN})
    # ITI / RAPM display columns (the frame only carries the raw rapm export
    # columns) — needed by the drill-in's ITI vs xG% team scatter.
    base = _add_rapm_display(base)
    if team:
        base = base[base["Team"] == team]
    return base


def _scatter_with_labels(df: pd.DataFrame, x_col: str, y_col: str, x_title: str,
                         y_title: str, dl_name: str, caption: str,
                         team_scoped: bool, name_col: str = "Player",
                         extra_layer=None, color_col: str = None,
                         color_title: str = None, highlight_name: str = None,
                         domain_df: pd.DataFrame = None,
                         year_label: str = None) -> None:
    """Shared scatter renderer for the 5 team-scatter charts: tight (non-zero)
    axis domains so points aren't clustered in a corner, player-name labels
    shown directly ONLY when team_scoped (a small, readable point count) —
    otherwise names are hover-only (league-wide would be unreadable), and
    shown as LAST NAME only to keep the chart readable. Dots are always blue
    (uniform size), labels always orange. color_col (optional): a light
    (easy) -> dark (hard) color gradient by a 3rd metric — team-scoped views
    ONLY (league-wide always plain blue dots, since a color legend across
    hundreds of points isn't readable); silently falls back to plain dots if
    that column isn't available for the current scope. year_label (optional):
    the filtered season/scope (e.g. "2024-25", "4yr (2022-2026)", "Playoffs")
    — baked into the chart's own title (as "{y_title} vs {x_title} — {year}")
    so the downloaded image is self-labeled. highlight_name
    (optional): the searched/drilled-into player's full name — their label
    renders bold and slightly larger so they're easy to pick out among
    teammates."""
    import altair as alt
    d = df.dropna(subset=[x_col, y_col]).copy()
    if d.empty:
        return
    st.caption(caption)
    # Axis domain source: by default the plotted points, but when domain_df is
    # given (e.g. a 2-player trade comparison) scale to the full-league range so
    # a couple of points aren't zoomed in to a corner — a small real gap (e.g.
    # two elite skaters' top speed) then reads as small, not exaggerated.
    _dom = domain_df if (domain_df is not None and not domain_df.empty) else d
    _xdom = _tight_domain(_dom[x_col].dropna() if x_col in _dom else d[x_col],
                          pad_frac=0.15, min_pad=1e-6)
    _ydom = _tight_domain(_dom[y_col].dropna() if y_col in _dom else d[y_col],
                          pad_frac=0.15, min_pad=1e-6)
    _use_color = (team_scoped and color_col is not None and color_col in d.columns
                  and d[color_col].notna().any())
    # Trim to only the columns this chart actually plots/tooltips — the caller
    # often passes a wide leaderboard/team frame with dozens of unrelated
    # metrics, and embedding all of them would let Streamlit's chart-hover
    # "Show data" button (and any Vega data export) expose columns that were
    # never drawn on this chart.
    _keep = [c for c in (name_col, x_col, y_col, color_col if _use_color else None)
             if c is not None]
    d = d[_keep].copy()
    _tooltip = [alt.Tooltip(f"{name_col}:N"), alt.Tooltip(f"{x_col}:Q", format=".2f"),
                alt.Tooltip(f"{y_col}:Q", format=".2f")]
    if _use_color:
        _tooltip.append(alt.Tooltip(f"{color_col}:Q", title=color_title or color_col, format=".1f"))
        # Explicit light-blue -> deep-navy range (not a named "blues" scheme):
        # the scheme's pale end was reading as barely-off-white against the
        # chart background, making the gradient look flat. These two brand
        # colors (also used for the floating-bar charts) give real contrast.
        points = alt.Chart(d).mark_circle(size=90, opacity=0.95).encode(
            x=alt.X(f"{x_col}:Q", title=x_title, scale=alt.Scale(domain=_xdom, zero=False)),
            y=alt.Y(f"{y_col}:Q", title=y_title, scale=alt.Scale(domain=_ydom, zero=False)),
            color=alt.Color(f"{color_col}:Q", title=color_title or color_col,
                            scale=alt.Scale(range=[_BAR_BLUE_STRONG, _BAR_BLUE_LIGHT]),
                            legend=None),
            tooltip=_tooltip,
        )
    else:
        points = alt.Chart(d).mark_circle(size=90, opacity=0.75, color=PALETTE["blue"]).encode(
            x=alt.X(f"{x_col}:Q", title=x_title, scale=alt.Scale(domain=_xdom, zero=False)),
            y=alt.Y(f"{y_col}:Q", title=y_title, scale=alt.Scale(domain=_ydom, zero=False)),
            tooltip=_tooltip,
        )
    chart = points + extra_layer if extra_layer is not None else points
    if team_scoped:
        d["_label"] = d[name_col].astype(str).str.split().str[-1]
        _is_hl = (highlight_name is not None) and (d[name_col] == highlight_name).any()
        if _is_hl:
            _hl = d[d[name_col] == highlight_name]
            _rest = d[d[name_col] != highlight_name]
            labels = alt.Chart(_rest).mark_text(align="left", dx=6, dy=-6, fontSize=10,
                                                color=PALETTE["orange"]).encode(
                x=alt.X(f"{x_col}:Q", scale=alt.Scale(domain=_xdom, zero=False)),
                y=alt.Y(f"{y_col}:Q", scale=alt.Scale(domain=_ydom, zero=False)),
                text="_label:N",
            )
            hl_label = alt.Chart(_hl).mark_text(align="left", dx=7, dy=-7, fontSize=13,
                                                fontWeight="bold",
                                                color=PALETTE["orange"]).encode(
                x=alt.X(f"{x_col}:Q", scale=alt.Scale(domain=_xdom, zero=False)),
                y=alt.Y(f"{y_col}:Q", scale=alt.Scale(domain=_ydom, zero=False)),
                text="_label:N",
            )
            chart = chart + labels + hl_label
        else:
            labels = alt.Chart(d).mark_text(align="left", dx=6, dy=-6, fontSize=10,
                                            color=PALETTE["orange"]).encode(
                x=alt.X(f"{x_col}:Q", scale=alt.Scale(domain=_xdom, zero=False)),
                y=alt.Y(f"{y_col}:Q", scale=alt.Scale(domain=_ydom, zero=False)),
                text="_label:N",
            )
            chart = chart + labels
    if year_label:
        # Single line only — a 2-line array title was tried (splitting long
        # axis-title pairs like EZI's onto their own line) but Vega-Lite
        # doesn't reserve extra top margin for it in this render path, so
        # line 1 got clipped above the SVG's own top edge (confirmed via the
        # rendered DOM: title top -11px vs SVG top 0px). The in-app chart
        # width (1120px+, use_container_width) comfortably fits even the
        # longest of these titles on one line, so single-line is both
        # simpler and doesn't clip.
        _title_text = f"{y_title} vs {x_title} — {year_label}"
        chart = chart.properties(title=alt.TitleParams(
            text=_title_text, color=PALETTE["text"], fontSize=13))
    # Keep the hover tooltip on BOTH league and team-scoped scatters: league
    # dots have no visible label (hover is the only ID), and on team-scoped
    # scatters the printed last-name label is handy but hover adds the full
    # data values (name + both metrics + color metric) per the user's request.
    _show_chart(chart, dl_name=dl_name, keep_tooltip=True)


def _pdo_xg_scatter(df: pd.DataFrame, team_scoped: bool, dl_suffix: str = "", highlight_name: str = None,
                    domain_df: pd.DataFrame = None, year_label: str = None,
                    rapm: bool = False) -> None:
    import altair as alt
    _x = "xG RAPM%" if rapm else "xG%"
    if not {"PDOxG", _x}.issubset(df.columns):
        return
    rule0 = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(
        color=PALETTE["text_secondary"], strokeDash=[4, 4]).encode(y="y:Q")
    _scatter_with_labels(
        df, _x, "PDOxG", _x, "PDOxG (luck net of shot quality)",
        f"pdoxg-vs-xg-pct{"-rapm" if rapm else ""}{dl_suffix}",
        "Descriptive, not a ranking — see Methodology. Color = **OZ Start%** "
        "(light = easier, dark = harder)." + (_RAPM_NOTE if rapm else ""),
        team_scoped, extra_layer=rule0, color_col="OZ Start%",
        color_title="OZ Start% (light = easier, dark = harder)", highlight_name=highlight_name,
        domain_df=domain_df, year_label=year_label)


def _pdo_nfi_scatter(df: pd.DataFrame, team_scoped: bool, dl_suffix: str = "", highlight_name: str = None,
                     domain_df: pd.DataFrame = None, year_label: str = None) -> None:
    import altair as alt
    if not {"PDOxG", "NFI%"}.issubset(df.columns):
        return
    rule0 = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(
        color=PALETTE["text_secondary"], strokeDash=[4, 4]).encode(y="y:Q")
    _scatter_with_labels(
        df, "NFI%", "PDOxG", "NFI%", "PDOxG (luck net of shot quality)",
        f"pdoxg-vs-nfi-pct{dl_suffix}",
        "Descriptive, not a ranking — see Methodology. Color = **OZ Start%** "
        "(light = easier, dark = harder).",
        team_scoped, extra_layer=rule0, color_col="OZ Start%",
        color_title="OZ Start% (light = easier, dark = harder)", highlight_name=highlight_name,
        domain_df=domain_df, year_label=year_label)


def _zone_start_scatter(df: pd.DataFrame, team_scoped: bool, dl_suffix: str = "", highlight_name: str = None,
                        domain_df: pd.DataFrame = None, year_label: str = None) -> None:
    """OZ Start% vs neutral-zone faceoff share. (DZ Start% is 100 − OZ Start%,
    so plotting those two against each other would just draw a line.)"""
    if not {"NZ FO%", "OZ Start%"}.issubset(df.columns):
        return
    _scatter_with_labels(
        df, "NZ FO%", "OZ Start%", "NZ FO% (neutral share of all faceoffs)", "OZ Start% (50 = even)",
        f"zone-start-scatter{dl_suffix}",
        "Every 5v5 faceoff a player was on the ice for, one point per player. Higher = more "
        "O-zone than D-zone faceoffs; further right = more of them in the neutral zone.",
        team_scoped, highlight_name=highlight_name, domain_df=domain_df,
        year_label=year_label)


def _edge_zone_scatter(df: pd.DataFrame, team_scoped: bool, dl_suffix: str = "", highlight_name: str = None,
                       domain_df: pd.DataFrame = None, year_label: str = None) -> None:
    if not {"EDGE DZ%", "EDGE OZ%"}.issubset(df.columns):
        return
    _scatter_with_labels(
        df, "EDGE DZ%", "EDGE OZ%", "EDGE DZ%", "EDGE OZ%",
        f"EDGE-zone-scatter{dl_suffix}",
        "NHL EDGE tracking, one point per player. Color = **OZ Start%** "
        "(light = easier, dark = harder).",
        team_scoped, color_col="OZ Start%",
        color_title="OZ Start% (light = easier, dark = harder)", highlight_name=highlight_name,
        domain_df=domain_df, year_label=year_label)


def _ezi_scatter(df: pd.DataFrame, team_scoped: bool, dl_suffix: str = "", highlight_name: str = None,
                 domain_df: pd.DataFrame = None, year_label: str = None) -> None:
    """EDGE O-zone TIME vs D-zone faceoff STARTS (DZ Start% = 100 − OZ Start%) —
    the two raw ingredients behind EZI, plotted directly so a mismatch (low
    starts, high time, or the reverse) is visible as distance from the
    diagonal rather than collapsed into the single EZI number."""
    if not {"EDGE OZ%", "DZ Start%"}.issubset(df.columns):
        return
    _scatter_with_labels(
        df, "EDGE OZ%", "DZ Start%", "EDGE O-Zone Time%", "DZ Start% (100 − OZ Start%)",
        f"ezi-scatter{dl_suffix}",
        "NHL EDGE O-zone time vs D-zone faceoff starts — top-right = EZI "
        "outperformers (low O-zone starts, high O-zone time); bottom-left = "
        "underperformers (sheltered starts that aren't converting to time).",
        team_scoped, highlight_name=highlight_name, domain_df=domain_df,
        year_label=year_label)


def _edge_speed_scatter(df: pd.DataFrame, team_scoped: bool, dl_suffix: str = "", highlight_name: str = None,
                        domain_df: pd.DataFrame = None, year_label: str = None,
                        league_df: pd.DataFrame = None,
                        title_prefix: str = "EDGE: Speed Bursts vs Top Speed") -> None:
    """Skating speed vs speed-burst rate, rendered as TWO scatters — one for
    forwards, one for defense — ALWAYS both, regardless of which (if any)
    player is drilled into. NHL computes its EDGE speed percentiles WITHIN
    position group (its own published "league average" is 22.17 mph for F vs
    21.59 mph for D — forwards skate faster), so a single mixed crosshair made
    a top-quartile-among-D defenseman look "below average" against a line
    inflated by forwards. Each chart's dashed crosshair is therefore that
    position group's OWN average, matching NHL's per-position basis."""
    import altair as alt
    # Y axis is 20+ mph speed bursts per 60 (all-situations bursts ÷ all-
    # situations TOI) where available; the crosshair below auto-recomputes from
    # this same column, so the "average line" is the per-60 average. Playoffs
    # don't carry the per-60 column yet, so fall back to NHL's raw season total
    # there (keeps that scatter working rather than silently blanking).
    _y = ("EDGE Bursts/60" if "EDGE Bursts/60" in getattr(df, "columns", [])
          else "EDGE Bursts 20+")
    _y_title = ("Speed Bursts / 60 (20+ mph)" if _y == "EDGE Bursts/60"
                else "Speed Bursts (20+ mph, season total)")
    # The position group column is "position" on the team/trade/playoff frames
    # but renamed to "Pos" on the main leaderboard df — accept either.
    def _poscol(_f):
        return ("position" if "position" in getattr(_f, "columns", [])
                else ("Pos" if "Pos" in getattr(_f, "columns", []) else None))
    _pc = _poscol(df)
    if not {"EDGE Top Speed", _y}.issubset(df.columns) or _pc is None:
        return
    # Crosshair average MUST come from the true league-wide frame (per position
    # group), not the possibly team-filtered `df` this chart plots. league_df is
    # the explicit whole-league source (passed by team-scoped / trade callers);
    # domain_df is a fallback since the Trade Analyzer's domain_df is already the
    # unfiltered league frame; only falls back to `df` on the plain league-wide
    # leaderboard, where df already IS the league.
    _mean_src = (league_df if (league_df is not None and not league_df.empty)
                 else (domain_df if (domain_df is not None and not domain_df.empty) else df))
    _mpc = _poscol(_mean_src)
    # Shared axis domain across BOTH sub-charts so forwards vs defense are
    # directly comparable (the forward cloud visibly sits to the right).
    _dom = domain_df if (domain_df is not None and not domain_df.empty) else df
    for _grp, _lbl in (("F", "Forwards"), ("D", "Defense")):
        _sub = df[df[_pc] == _grp]
        if _sub.dropna(subset=["EDGE Top Speed", _y]).empty:
            continue
        _msrc = (_mean_src[_mean_src[_mpc] == _grp] if _mpc is not None else _mean_src)
        _mx = pd.to_numeric(_msrc.get("EDGE Top Speed"), errors="coerce").mean()
        _my = pd.to_numeric(_msrc.get(_y), errors="coerce").mean()
        _avg = []
        if pd.notna(_mx):
            _avg.append(alt.Chart(pd.DataFrame({"x": [float(_mx)]})).mark_rule(
                color=PALETTE["text_secondary"], strokeDash=[4, 4]).encode(x="x:Q"))
        if pd.notna(_my):
            _avg.append(alt.Chart(pd.DataFrame({"y": [float(_my)]})).mark_rule(
                color=PALETTE["text_secondary"], strokeDash=[4, 4]).encode(y="y:Q"))
        _extra = alt.layer(*_avg) if _avg else None
        # Own "EDGE: ..." heading PER position group (not one shared heading
        # above both) — a single heading above only the first (Forwards) chart
        # made the second (Defense) chart look untitled/orphaned below it.
        st.markdown(f"<h4 style='color:{PALETTE['text']}; margin-top:1rem;'>{title_prefix} "
                    f"— {_lbl}</h4>", unsafe_allow_html=True)
        _yl = year_label
        _scatter_with_labels(
            _sub, "EDGE Top Speed", _y, "Top Speed (mph)",
            _y_title, f"EDGE-speed-burst-vs-top-speed-{_grp}{dl_suffix}",
            f"NHL EDGE tracking, one point per {_lbl.lower().rstrip('s')}. Dashed lines = "
            f"**{_lbl.lower()}** league average on each axis (F and D computed separately, "
            "matching NHL's per-position percentiles). Top-right = fast **and** frequent bursts.",
            team_scoped, extra_layer=_extra, highlight_name=highlight_name, domain_df=_dom,
            year_label=_yl)


def _nfi_xg_scatter(df: pd.DataFrame, team_scoped: bool, dl_suffix: str = "", highlight_name: str = None,
                    domain_df: pd.DataFrame = None, year_label: str = None,
                    rapm: bool = False) -> None:
    _x = "xG RAPM%" if rapm else "xG%"
    if not {"NFI%", _x}.issubset(df.columns):
        return
    _scatter_with_labels(
        df, _x, "NFI%", _x, "NFI%",
        f"nfi-vs-xg-pct{"-rapm" if rapm else ""}{dl_suffix}",
        "One point per player. Color = **OZ Start%** "
        "(light = easier, dark = harder)." + (_RAPM_NOTE if rapm else ""),
        team_scoped, color_col="OZ Start%",
        color_title="OZ Start% (light = easier, dark = harder)", highlight_name=highlight_name,
        domain_df=domain_df, year_label=year_label)


def _iti_xg_scatter(df: pd.DataFrame, team_scoped: bool, dl_suffix: str = "", highlight_name: str = None,
                    domain_df: pd.DataFrame = None, year_label: str = None,
                    rapm: bool = False) -> None:
    _x = "xG RAPM%" if rapm else "xG%"
    if not {"ITI", _x}.issubset(df.columns):
        return
    _scatter_with_labels(
        df, _x, "ITI", _x, "ITI (Ice Tilt Impact)",
        f"iti-vs-xg-pct{"-rapm" if rapm else ""}{dl_suffix}",
        "One point per player. ITI = Ice Tilt Impact — the player's own effect on "
        "5v5 offensive-zone time (3-season-pooled RAPM; positive = better)."
        + (_RAPM_NOTE if rapm else ""),
        team_scoped, highlight_name=highlight_name,
        domain_df=domain_df, year_label=year_label)


def _pdoxg_xgqg_scatter(df: pd.DataFrame, team_scoped: bool, dl_suffix: str = "", highlight_name: str = None,
                        domain_df: pd.DataFrame = None, year_label: str = None,
                        rapm: bool = False) -> None:
    """PDOxG (luck) vs xG-QG% (share of games clearing the xG floor) — does a
    player's quality-game rate come with over/under-shooting luck?"""
    import altair as alt
    _x, _xt = ("xG RAPM-QG%",) * 2 if rapm else ("xG_QG_pct", "xG-QG%")
    if not {"PDOxG", _x}.issubset(df.columns):
        return
    rule0 = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(
        color=PALETTE["text_secondary"], strokeDash=[4, 4]).encode(y="y:Q")
    _scatter_with_labels(
        df, _x, "PDOxG", _xt, "PDOxG (luck net of shot quality)",
        f"pdoxg-vs-xgqg-pct{"-rapm" if rapm else ""}{dl_suffix}",
        "Descriptive, not a ranking — see Methodology. Color = **OZ Start%** "
        "(light = easier, dark = harder)." + (_RAPM_ADJ_NOTE if rapm else ""),
        team_scoped, extra_layer=rule0, color_col="OZ Start%",
        color_title="OZ Start% (light = easier, dark = harder)", highlight_name=highlight_name,
        domain_df=domain_df, year_label=year_label)


def _pdoxg_nfiqg_scatter(df: pd.DataFrame, team_scoped: bool, dl_suffix: str = "", highlight_name: str = None,
                         domain_df: pd.DataFrame = None, year_label: str = None) -> None:
    """PDOxG (luck) vs NFI-QG% (share of games clearing the net-front-impact
    floor)."""
    import altair as alt
    if not {"PDOxG", "NFI_QG_pct"}.issubset(df.columns):
        return
    rule0 = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(
        color=PALETTE["text_secondary"], strokeDash=[4, 4]).encode(y="y:Q")
    _scatter_with_labels(
        df, "NFI_QG_pct", "PDOxG", "NFI-QG%", "PDOxG (luck net of shot quality)",
        f"pdoxg-vs-nfiqg-pct{dl_suffix}",
        "Descriptive, not a ranking — see Methodology. Color = **OZ Start%** "
        "(light = easier, dark = harder).",
        team_scoped, extra_layer=rule0, color_col="OZ Start%",
        color_title="OZ Start% (light = easier, dark = harder)", highlight_name=highlight_name,
        domain_df=domain_df, year_label=year_label)


def _xgqg_nfiqg_scatter(df: pd.DataFrame, team_scoped: bool, dl_suffix: str = "", highlight_name: str = None,
                        domain_df: pd.DataFrame = None, year_label: str = None,
                        rapm: bool = False) -> None:
    """xG-QG% vs NFI-QG% — do the two quality-game rates (shot quality vs net-
    front impact) agree for a player? 50/50 crosshair = an average qualifier
    on both."""
    import altair as alt
    _x, _xt = ("xG RAPM-QG%",) * 2 if rapm else ("xG_QG_pct", "xG-QG%")
    if not {_x, "NFI_QG_pct"}.issubset(df.columns):
        return
    # xG_QG_pct/NFI_QG_pct are stored as 0-1 fractions (not 0-100), so the 50/50
    # crosshair must be 0.5/0.5 — a literal 50 here previously blew the shared-scale
    # domain resolution out to ~1.25B pixels (data range ~0.1-0.9 unioned with a
    # value of 50), which silently failed to render at all.
    rule_v = alt.Chart(pd.DataFrame({"x": [0.5]})).mark_rule(
        color=PALETTE["text_secondary"], strokeDash=[4, 4]).encode(x="x:Q")
    rule_h = alt.Chart(pd.DataFrame({"y": [0.5]})).mark_rule(
        color=PALETTE["text_secondary"], strokeDash=[4, 4]).encode(y="y:Q")
    _scatter_with_labels(
        df, _x, "NFI_QG_pct", _xt, "NFI-QG%",
        f"nfiqg-vs-xgqg-pct{"-rapm" if rapm else ""}{dl_suffix}",
        "One point per player — how often each clears the xG vs net-front-impact "
        "quality-game floor. Color = **OZ Start%** (light = easier, dark = harder)."
        + (_RAPM_ADJ_NOTE if rapm else ""),
        team_scoped, extra_layer=alt.layer(rule_v, rule_h), color_col="OZ Start%",
        color_title="OZ Start% (light = easier, dark = harder)", highlight_name=highlight_name,
        domain_df=domain_df, year_label=year_label)


def _xgqg_xg_scatter(df: pd.DataFrame, team_scoped: bool, dl_suffix: str = "", highlight_name: str = None,
                     domain_df: pd.DataFrame = None, year_label: str = None,
                     rapm: bool = False) -> None:
    """xG-QG% (game-to-game consistency: share of games clearing the xG floor)
    vs xG% (overall on-ice xG share). Do high-share players also clear the bar
    game to game? Crosshair: x=50 (even xG share), y=0.5 (clears floor half the
    games)."""
    import altair as alt
    # The leaderboard frame renames xG_QG_pct -> the display "xG-QG%"; the team /
    # drill-in frames keep the raw name. Accept whichever is present so the chart
    # renders on both surfaces. (Values are the same 0-1 fraction either way.)
    _yc = "xG_QG_pct" if "xG_QG_pct" in df.columns else (
          "xG-QG%" if "xG-QG%" in df.columns else None)
    _x, _yt = ("xG RAPM%", "xG RAPM-QG%") if rapm else ("xG%", "xG-QG%")
    if rapm:
        _yc = _yt if _yt in df.columns else None
    if _yc is None or _x not in df.columns:
        return
    rule_v = alt.Chart(pd.DataFrame({"x": [50.0]})).mark_rule(
        color=PALETTE["text_secondary"], strokeDash=[4, 4]).encode(x="x:Q")
    rule_h = alt.Chart(pd.DataFrame({"y": [0.5]})).mark_rule(
        color=PALETTE["text_secondary"], strokeDash=[4, 4]).encode(y="y:Q")
    _scatter_with_labels(
        df, _x, _yc, _x, _yt,
        f"xgqg-vs-xg-pct{"-rapm" if rapm else ""}{dl_suffix}",
        f"One point per player. y = **{_yt}** (share of games clearing the xG "
        f"quality-game floor), x = **{_x}** (overall on-ice xG share; 50 = even). "
        "Color = **OZ Start%** (light = easier, dark = harder)."
        + (_RAPM_NOTE + _RAPM_ADJ_NOTE if rapm else ""),
        team_scoped, extra_layer=alt.layer(rule_v, rule_h), color_col="OZ Start%",
        color_title="OZ Start% (light = easier, dark = harder)", highlight_name=highlight_name,
        domain_df=domain_df, year_label=year_label)


@st.cache_data(show_spinner=False, ttl=3600)
def load_box_score() -> pd.DataFrame:
    """NHL Stats API box score (build_box_score.py) + PBP supplement
    (build_box_score_pbp.py: A1/A2, hits_taken, rebounds_created, FO W/L),
    merged per (player_id, season, game_type)."""
    fp = REPO_ROOT / "Data" / "box_score_skaters.csv"
    if not fp.exists():
        return pd.DataFrame()
    d = pd.read_csv(fp, dtype={"season": str}).drop_duplicates()
    pbp_fp = REPO_ROOT / "Data" / "box_score_pbp.csv"
    if pbp_fp.exists():
        p = pd.read_csv(pbp_fp, dtype={"season": str})
        # Live season: A1/A2 come from the per-game PBP parquet, which the daily CI
        # appends to (box_score_pbp.csv is a local build and lags, which left
        # A1 + A2 short of the API's assist total and PrimP understated). Completed
        # seasons are identical in both sources, so they keep the frozen CSV.
        _live = "20262027"
        _pq = REPO_ROOT / "Data" / "box_pbp_by_game" / f"{_live}.parquet"
        if _pq.exists():
            _a = (pd.read_parquet(_pq, columns=["player_id", "game_type", "A1", "A2"])
                  .groupby(["player_id", "game_type"])[["A1", "A2"]].sum().reset_index())
            _a["season"] = _live
            _old = p[p["season"] == _live].drop(columns=["A1", "A2"])
            _new = _old.merge(_a, on=["player_id", "season", "game_type"], how="outer")
            p = pd.concat([p[p["season"] != _live], _new], ignore_index=True)
        d = d.merge(p, on=["player_id", "season", "game_type"], how="left")
    # The NHL Stats API merge leaves some player-seasons with blank report fields
    # (e.g. a missing summary row → goals/assists/shots blank while hits are
    # present), which summed to 0 on the leaderboard. Fill any blank count from
    # the play-by-play per-game box (same events, all situations).
    _pq = sorted((REPO_ROOT / "Data" / "box_pbp_by_game").glob("[0-9]" * 8 + ".parquet"))
    if _pq:
        b = pd.concat([pd.read_parquet(f) for f in _pq], ignore_index=True)
        b["season"] = b["season"].astype(str)
        k = ["player_id", "season", "game_type"]
        agg = b.groupby(k).sum(numeric_only=True).drop(columns=["game_id"], errors="ignore")
        agg["_gp"] = b.groupby(k)["game_id"].nunique()
        fill = {"GP": agg["_gp"], "goals": agg["G"], "assists": agg["A1"] + agg["A2"],
                "points": agg["G"] + agg["A1"] + agg["A2"], "shots": agg["SOG"],
                "hits": agg["Hits"], "blockedShots": agg["Blocks"],
                "takeaways": agg["TK"], "giveaways": agg["GV"],
                "penaltyMinutes": agg["PIM"]}
        for col, src in (("ppGoals", ["PPG"]), ("ppPoints", ["PPG", "PPA"]),
                         ("shPoints", ["SHG", "SHA"]), ("gameWinningGoals", ["GWG"]),
                         ("minorPenalties", ["MinPen"]), ("majorPenalties", ["MajPen"]),
                         ("penaltiesDrawn", ["PenDrawn"]), ("shootoutGoals", ["SOG_SO"]),
                         ("shootoutShots", ["SOA"])):
            if all(c in agg.columns for c in src):
                fill[col] = agg[src].sum(axis=1)
        idx = pd.MultiIndex.from_frame(d[k].astype({"season": str}))
        for col, ser in fill.items():
            if col in d.columns:
                d[col] = d[col].fillna(pd.Series(ser.reindex(idx).to_numpy(), index=d.index))
    return d


# Box-score count columns (summed across pooled scopes); rates recomputed after.
_BOX_SUMS = ["GP", "goals", "assists", "A1", "A2", "points", "shots", "ppGoals",
             "ppPoints", "shPoints", "hits", "hits_taken", "blockedShots",
             "takeaways", "giveaways", "minorPenalties", "majorPenalties",
             "penaltyMinutes", "penaltiesDrawn", "rebounds_created",
             "shootoutGoals", "shootoutShots",
             "faceoffs_won", "faceoffs_lost", "gameWinningGoals"]

# Box-score display columns (a metric family on the Player List, not a tab).
_BOX_REN = {"goals": "G", "assists": "A", "points": "Pts", "shots": "Shots",
            "ppPoints": "PPP", "shPoints": "SHP", "hits": "Hits",
            "hits_taken": "Hits Taken", "blockedShots": "Blocks",
            "takeaways": "TK", "giveaways": "GV", "minorPenalties": "Min Pen",
            "majorPenalties": "Maj Pen", "penaltyMinutes": "PIM",
            "penaltiesDrawn": "Pen Drawn", "rebounds_created": "Reb Created",
            "shootoutGoals": "SO G", "shootoutShots": "SO Att",
            "faceoffs_won": "FO W", "faceoffs_lost": "FO L",
            "gameWinningGoals": "GWG"}


def _box_score_scope(scope_key: str, playoffs: bool = False) -> pd.DataFrame:
    """Per-player box-score counting stats for one scope (counts summed across
    the scope's seasons; Sh%/FO% recomputed from the sums). Keyed player_id."""
    d = load_box_score()
    if d.empty:
        return pd.DataFrame()
    d = d[d["game_type"] == ("playoff" if playoffs else "regular")]
    seasons = _situation_seasons(scope_key, playoffs)
    if seasons is not None:
        d = d[d["season"].isin(seasons)]
    if d.empty:
        return pd.DataFrame()
    # GP is excluded — the player frame already has its own GP column.
    sums = {c: (c, "sum") for c in _BOX_SUMS if c in d.columns and c != "GP"}
    agg = d.groupby("player_id").agg(**sums).reset_index()
    agg = agg.rename(columns=_BOX_REN)
    if {"G", "Shots"}.issubset(agg.columns):
        agg["Shot%"] = np.where(agg["Shots"] > 0, agg["G"] / agg["Shots"] * 100, np.nan)
    if {"FO W", "FO L"}.issubset(agg.columns):
        _d = agg["FO W"] + agg["FO L"]
        agg["FO%"] = np.where(_d > 0, agg["FO W"] / _d * 100, np.nan)
    # SO% recomputed from summed shootout goals/attempts (not averaged), same as
    # Sh%/FO% — so a pooled multi-season SO% is goals ÷ attempts, not a mean.
    if {"SO G", "SO Att"}.issubset(agg.columns):
        agg["SO%"] = np.where(agg["SO Att"] > 0, agg["SO G"] / agg["SO Att"] * 100, np.nan)
    # Share of a player's production earned on the power play: goals (PPG ÷ G)
    # and assists (PP assists ÷ A, where PP assists = PP points − PP goals).
    if {"ppGoals", "G"}.issubset(agg.columns):
        agg["PPG Share%"] = np.where(agg["G"] > 0, agg["ppGoals"] / agg["G"] * 100, np.nan)
    if {"PPP", "ppGoals", "A"}.issubset(agg.columns):
        _ppa = agg["PPP"] - agg["ppGoals"]
        agg["PPA Share%"] = np.where(agg["A"] > 0, _ppa / agg["A"] * 100, np.nan)
    # Primary Points = goals + primary assists (all situations), matching the box
    # table's scope. A1 (primary assists) comes from the PBP goal events
    # (build_box_score_pbp.py). Blank where A1 is absent (2020-21, 2021-22, 2026-27).
    if {"G", "A1"}.issubset(agg.columns):
        agg["PrimP"] = agg["G"] + agg["A1"]
    keep = ["player_id"] + [c for c in BOX_FAMILY_COLS if c in agg.columns]
    return agg[keep]


def _unused_render_box_score() -> None:
    st.markdown(
        f"<h2 style='color:{PALETTE['text']}; margin-bottom:0.2rem;'>Box Score</h2>",
        unsafe_allow_html=True)
    season_label, game_type = render_scoped_filters("box")
    if _block_ref_only(season_label):
        return
    _set_dl_title(None)
    playoffs = game_type == "Playoffs"
    d = load_box_score()
    if d.empty:
        st.error("Box-score data not found (`Data/box_score_skaters.csv`). "
                 "Run `NFI/scripts/build_box_score.py` + `build_box_score_pbp.py`.")
        return
    seasons = _shot_chart_seasons(season_label, playoffs)      # None = all
    gt = "playoff" if playoffs else "regular"
    d = d[d["game_type"] == gt]
    if seasons is not None:
        d = d[d["season"].isin(seasons)]
    if d.empty:
        st.info("No box-score data for this scope.")
        return

    # aggregate across the scope's seasons (sum counts) — one row per player
    sums = {c: (c, "sum") for c in _BOX_SUMS if c in d.columns}
    agg = d.groupby("player_id").agg(
        player_name=("player_name", "last"), position=("position", "last"),
        team=("team", "last"), toi_sec=("toi_per_game_sec", "mean"), **sums
    ).reset_index()
    # recompute rate stats from summed counts
    agg["Sh%"] = np.where(agg["shots"] > 0, agg["goals"] / agg["shots"] * 100, np.nan)
    _fo = agg.get("faceoffs_won", 0) + agg.get("faceoffs_lost", 0)
    agg["FO%"] = np.where(_fo > 0, agg.get("faceoffs_won", 0) / _fo * 100, np.nan)
    agg["TOI/GP"] = agg["toi_sec"] / 60.0
    agg["team"] = agg["team"].astype(str).str.split(",").str[-1]   # most recent team

    c1, c2, c3 = st.columns([1.5, 1.0, 1.3])
    with c1:
        _psel = st.selectbox("Search a player", sorted(agg["player_name"].dropna().unique()),
                             index=None, placeholder="", key="box_search")
    with c2:
        pos = st.radio("Position", ["All", "F", "D"], horizontal=True, key="box_pos")
    with c3:
        min_gp = st.slider("Min GP", 0, 82, 20, 1, key="box_mingp")
    if pos == "F":
        agg = agg[agg["position"].isin(["C", "L", "R"])]
    elif pos == "D":
        agg = agg[agg["position"] == "D"]
    agg = agg[agg["GP"].fillna(0) >= min_gp]
    if _psel:
        agg = agg[agg["player_name"] == _psel]
    if agg.empty:
        st.info("No players match the filters.")
        return

    ren = {"player_name": "Player", "position": "Pos", "team": "Team", "goals": "G",
           "assists": "A", "points": "Pts", "shots": "Sh", "ppPoints": "PPP",
           "shPoints": "SHP", "hits": "Hits", "hits_taken": "Hits Taken",
           "blockedShots": "Blocks", "takeaways": "TK", "giveaways": "GV",
           "minorPenalties": "Min Pen", "majorPenalties": "Maj Pen",
           "penaltyMinutes": "PIM", "penaltiesDrawn": "Pen Drawn",
           "rebounds_created": "Reb Created", "faceoffs_won": "FO W",
           "faceoffs_lost": "FO L", "gameWinningGoals": "GWG"}
    agg = agg.rename(columns=ren)
    cols = ["Player", "Pos", "Team", "GP", "TOI/GP",
            "G", "A1", "A2", "A", "Pts", "PPP", "SHP", "Sh", "Sh%", "GWG",
            "Reb Created", "TK", "GV",
            "Hits", "Hits Taken", "Blocks", "Min Pen", "Maj Pen", "PIM", "Pen Drawn",
            "FO W", "FO L", "FO%"]
    cols = [c for c in cols if c in agg.columns]
    disp = agg.sort_values("Pts", ascending=False)[cols].reset_index(drop=True)
    fmt = {}
    for c in cols:
        if c in ("Sh%", "FO%"):
            fmt[c] = lambda x: "—" if pd.isna(x) else f"{x:.1f}%"
        elif c == "TOI/GP":
            fmt[c] = lambda x: "—" if pd.isna(x) else f"{x:.1f}"
        elif c not in ("Player", "Pos", "Team"):
            fmt[c] = lambda x: "—" if pd.isna(x) else f"{x:,.0f}"
    st.caption(f"{len(disp)} skaters · {season_label} · {gt} · sorted by Points. "
               "Source: NHL Stats API; A1/A2, Hits Taken, Reb Created from play-by-play "
               "(2022-26 only). Cap hit coming soon.")
    _show_df(disp.style.format(fmt, na_rep="—"), width="stretch", hide_index=True)


def render_players() -> None:
    st.markdown(
        f"<h2 style='color:{PALETTE['text']}; margin-bottom:0.2rem;'>Player List</h2>",
        unsafe_allow_html=True,
    )
    season_label, game_type = render_scoped_filters("players", show_situation=True)
    if _block_ref_only(season_label):
        return
    _set_dl_title(None)                    # only drill-in charts get a name
    playoffs = game_type == "Playoffs"
    scope_label = "all playoffs (2022-2026 pooled)" if playoffs else season_label
    if playoffs:
        st.caption("Playoff view — all playoff games (2022-23 → 2025-26) pooled. "
                   "Use the Min ES TOI slider to threshold small samples.")
    frame, is_pooled = _build_players_frame(season_label, playoffs=playoffs)
    if frame.empty:
        st.error("Player data not found "
                 "(`NFI/output/fully_adjusted/player_fully_adjusted"
                 f"{'_playoffs' if playoffs else ''}.csv`).")
        return

    # Multi-team (traded) players: list each player's teams in the order they
    # played them that season (chronological by game), shown as "EDM / COL".
    # Single-season only (teams_in_season comes from the QG per-season build).
    _has_teams = "teams_in_season" in frame.columns
    if _has_teams:
        frame = frame.copy()
        _order = load_player_season_team_order()
        _ssn = SEASON_KEY.get(season_label)

        def _team_list(r):
            pid = r.get("player_id")
            if pd.notna(pid) and _ssn:
                teams = _order.get((int(pid), _ssn))
                if teams:
                    return teams
            ts = r.get("teams_in_season")   # fallback: QG's alphabetical set
            if isinstance(ts, str) and ts.strip():
                return [t.strip() for t in ts.split(",") if t.strip()]
            t = r.get("team")
            return [t] if isinstance(t, str) and t else []

        frame["_own_team"] = frame["team"]      # one team, before the "OLD / NEW" label
        frame["_teams"] = frame.apply(_team_list, axis=1)
        frame["team"] = frame["_teams"].apply(lambda ts: " / ".join(ts) if ts else None)
        _all_teams = sorted({t for ts in frame["_teams"] for t in ts})
    else:
        _all_teams = sorted(frame["team"].dropna().unique().tolist())

    # Player search options (drill into one player's detail on this same page).
    _popts = (frame[["player_id", "player_name", "position"]]
              .dropna(subset=["player_id"]).drop_duplicates("player_id")
              .sort_values("player_name"))
    _pid_list = [int(x) for x in _popts["player_id"].tolist()]
    _plabel = {int(r.player_id): f"{r.player_name} ({r.position})"
               for r in _popts.itertuples()}

    # Default position for the Min ES TOI slider. The slider itself IS the
    # ranking floor — players below its current value are unranked "(UR)";
    # move it down to bring more players into the ranked cohort.
    # Live (in-progress) season: use a near-zero default floor so early-season
    # players show from game 1 (they can't clear a 500-min / 25-GP bar yet).
    _is_live = (not playoffs) and SEASON_KEY.get(season_label) == "20262027"
    rank_floor = 200 if _is_live else (300 if playoffs else (2000 if is_pooled else 500))
    c1, c2, c3 = st.columns([1.5, 1.0, 1.3])
    with c1:
        player_sel = st.selectbox(
            "Search a player", _pid_list, index=None,
            placeholder="",
            format_func=lambda i: _plabel.get(i, str(i)), key="players_search",
            on_change=lambda: st.session_state.update(players_team="All"),
            help="Pick a player to see their season-by-season detail on this page.")
    with c2:
        pos = st.radio("Position", ["All", "F", "D"], horizontal=True, key="players_pos")
    with c3:
        team_opts = ["All"] + _all_teams
        # Picking a team exits any drill-in and clears the player search (the two
        # are mutually exclusive views).
        team_sel = st.selectbox(
            "Team", team_opts, key="players_team",
            on_change=lambda: st.session_state.update(_pl_drill=None, players_search=None))

    # Metric-family toggles first (full page width — so 9 families wrap into
    # ~2 rows and none get cropped/scrolled), then the sliders in their own row.
    st.session_state.setdefault("players_display_seg", [])
    display_fams = st.pills(
        "**Display a Metric Family**", list(PLAYER_FAMILY_COLS),
        selection_mode="multi", key="players_display_seg",
        help="Tap a metric group to show its columns (Net Front Impact, "
             "Zone Impact, Quality Games). Tap again to hide it.") or []
    tcol, gcol = st.columns([1.0, 1.0])
    if "EDGE" in display_fams:
        st.session_state.setdefault("players_edge_scope", "Even Strength")
        st.radio("EDGE OZ% scope", list(_EDGE_OZ_SCOPE_COL.keys()), horizontal=True,
                 key="players_edge_scope",
                 help="Scope for EDGE OZ% (and EZI) only — NZ%/DZ% always show their "
                      "one available (all-situations) number; NHL doesn't publish an "
                      "even-strength split for those two. Defaults to Even Strength to "
                      "match the rest of the page (all 5v5).")
        st.caption("The scope toggle applies only to **EDGE OZ%** and **EZI** — NZ%/DZ% "
                   "have no even-strength variant from NHL, so they're unaffected.")
    if "xG" in display_fams:
        st.session_state.setdefault("players_pdo_scope", "5v5")
        st.radio("PDO shot scope", list(PDO_SCOPE_FILE.keys()), horizontal=True,
                 key="players_pdo_scope",
                 help="Shot scope for PDO only — every other xG-group column stays "
                      "as-is regardless.")
        st.caption("The shot-scope toggle applies only to **PDO** — other xG columns "
                   "are unaffected.")
    if "xG" in display_fams:
        st.caption("xG / possession columns follow the **Situation** filter above (next "
                   "to Game type). PP=5v4+5v3+4v3, PK=4v5+3v5+3v4. NFI/QG/Zone stay 5v5.")
    with tcol:
        if playoffs:
            min_toi = st.slider("Min ES TOI (min)", 0, 1500, rank_floor, 25,
                                key="players_toi_playoffs")
        else:
            toi_key = ("players_toi_live" if _is_live else
                       ("players_toi_pooled" if is_pooled else "players_toi_season"))
            min_toi = st.slider("Min ES TOI (min)", 0, 7500, rank_floor, 50, key=toi_key)
    with gcol:
        # Min GP — a SEPARATE, adjustable floor from Min ES TOI, so a player who's
        # off the leaderboard purely on games played (rather than low per-game
        # minutes) can be brought on. Doesn't change the fixed rank_floor used for
        # ranking eligibility (still shows "(UR)" below that), only which rows show.
        _is_2yr_scope = (not playoffs) and SEASON_KEY.get(season_label) == "pooled_2yr"
        _gpmax = 30 if playoffs else (350 if is_pooled else (170 if _is_2yr_scope else 82))
        _gpkey = ("players_mingp_live" if _is_live else
                  f"players_mingp_{'playoffs' if playoffs else ('pooled' if is_pooled else ('2yr' if _is_2yr_scope else 'season'))}")
        min_gp = st.slider("Min GP", 0, _gpmax, (20 if _is_live else min(25, _gpmax)), 1, key=_gpkey)

    # Drill-in (via the search box OR clicking a leaderboard row): show one
    # player's detail (trend + charts) here. Clear/deselect to return to the list.
    def _drill(pid):
        _pname = _plabel.get(int(pid), str(pid))
        _set_dl_title(_pname)                     # name downloaded charts
        st.markdown(f"### {_pname}")
        if playoffs:
            _render_player_playoff_summary(frame, int(pid))
        else:
            _prow = _popts[_popts["player_id"] == int(pid)]
            _is_d = len(_prow) and str(_prow["position"].iloc[0]) == "D"
            _pos_label = "Defense only" if _is_d else "Forwards only"
            _rc = st.radio("Rank against", ["All skaters", _pos_label],
                           horizontal=True, key="players_rank_cohort")
            # Drill-in follows the metric-family filter (the pills above): only the
            # selected families' columns/charts show. Clear all pills to see every
            # family.
            _render_player_profile(int(pid), same_pos=(_rc != "All skaters"),
                                   families=display_fams, team="__own__",
                                   season_label=season_label)

    # Drill via the search box OR a clicked leaderboard row — either one collapses
    # the leaderboard to just that player's detail.
    if player_sel is not None:
        st.session_state["_pl_drill"] = None     # an explicit search overrides a click
        # Back button clears the search box (a selected selectbox value is a chip,
        # not free text, so this is the clean way to reset it). Use a callback so
        # the widget's state can be modified before the next run instantiates it.
        st.button("← Back to leaderboard", key="pl_back_search",
                  on_click=lambda: st.session_state.update(players_search=None))
        _drill(player_sel)
        return
    _drill_pid = st.session_state.get("_pl_drill")
    if _drill_pid is not None:
        if st.button("← Back to leaderboard", key="pl_back"):
            st.session_state["_pl_drill"] = None
            st.rerun()
        _drill(int(_drill_pid))
        return

    # "Shot Charts" family: with a Team selected, REPLACE the leaderboard with a
    # grid of every skater's shot chart (2yr avg / all shots / Situation-toggle by
    # default). Only works team-scoped — otherwise prompt to pick a team.
    if "Shot Charts" in display_fams:
        if team_sel == "All":
            st.info("**Shot Charts**: pick a **Team** above to see a shot chart for "
                    "every player on that team.")
        else:
            _grid_frame = frame[frame["position"] == pos] if pos in ("F", "D") else frame
            st.markdown(f"### {team_sel} — Shot Charts")
            _render_team_shot_grid(team_sel, _grid_frame)
            return

    df = frame.copy()
    if pos in ("F", "D"):
        df = df[df["position"] == pos]
    else:
        df = df[df["position"].isin(["F", "D"])]
    # Ranking denominator is the position cohort clearing the Min ES TOI / Min GP
    # sliders — the sliders ARE the qualifying floor, so moving them changes who
    # ranks, not just who's visible.
    rank_cohort = df[(df["toi_min"].fillna(0) >= min_toi)
                     & (df["GP"].fillna(0) >= min_gp)].copy()
    df = df[df["toi_min"].fillna(0) >= min_toi]
    df = df[df["GP"].fillna(0) >= min_gp]
    if team_sel != "All":
        if _has_teams:
            df = df[df["_teams"].apply(lambda ts: team_sel in ts)]
        else:
            df = df[df["team"] == team_sel]
    if df.empty:
        st.markdown(
            f"<p style='color:{PALETTE['text']};'>No players match the current filters. "
            "Widen Position or Team, or change the Season in the sidebar.</p>",
            unsafe_allow_html=True,
        )
        return

    # Qualified players (≥ slider floor) lead, sorted by RelNFI%; sub-floor (UR)
    # players follow — so low-TOI noise can't dominate the top of the leaderboard.
    df["_qual"] = (df["toi_min"].fillna(0) >= min_toi) & (df["GP"].fillna(0) >= min_gp)
    df = df.sort_values(["_qual", "RelNFI_pct"], ascending=[False, False],
                        na_position="last").reset_index(drop=True)
    # Storage → display: RelNFI_F (attack / for) shows as "RelNFI-A%",
    # RelNFI_A (suppress / against) shows as "RelNFI-S%". Do NOT sign-flip — the
    # underlying _F/_A columns are unchanged; only the display labels swap A/S.
    _ren = {**_PLAYER_DISP_REN, **_EDGE_REN}
    df = df.rename(columns=_ren)
    rank_cohort = rank_cohort.rename(columns=_ren)

    # ES minutes per game — a "how heavily are they used" context column beside
    # the cumulative TOI. GP is games played; TOI is the ES 5v5 total.
    if {"TOI", "GP"}.issubset(df.columns):
        _gp = pd.to_numeric(df["GP"], errors="coerce")
        df["TOI/GP"] = np.where(_gp > 0,
                                pd.to_numeric(df["TOI"], errors="coerce") / _gp, np.nan)

    # RAPM display columns (3-season pooled 2024-27). Net/A/S stay NUMERIC so the
    # table sorts by them; each gets an adjacent "… CI" string with the 95%
    # interval and markers: ● = interval clears zero, ⚠ = collinearity-flagged
    # (shares >=65% of 5v5 ice with one teammate — less certain, not lower).
    df = _add_rapm_display(df)

    # Always show the full column set (Compact view removed; Qual GP dropped).
    # NFI-A/60 / NFI-S/60 are RAW per-60 rates; RelNFI-A% / RelNFI-S% are the
    # relative (vs own-team) versions — both coexist, placed side by side.
    cols = ["Player", "Pos", "Team", "GP", "TOI", "TOI/GP",
            # Quality Games first, then Player Ratings (Rating + Elite Exposure).
            "xG-QG%", "xG-QG-F%", "xG-QG-A%", *XG_CTX_QG, "RelxG-QG%",
            "NFI-QG%", "NFI-QG-A%", "NFI-QG-S%", "RelNFI-QG%",
            "Elite Rating", "Elite Rating Tier",
            "Elite Exposure%", "Elite Exposure F%", "Elite Exposure D%", "Elite Support%",
            "Elite xGF%", "Mid xGF%", "Easy xGF%", *XG_CTX_TIER,
            "Elite ixG", "Mid ixG", "Easy ixG",
            "PP Rating", "PP Tier", "PK Rating", "PK Flag",
            "xGF/60", "xGA/60", "xG%", *_RAPM_COLS_OF["xg_rapm"],
            "RelxG%", "RelxG-F%", "RelxG-A%", "PDOxG",
            "CCG", "CCG/60", "Rel-CCG", "Rel-CCG/60",
            "cG RAPM", "cG RAPM CI", "cG RAPM-A", "cG RAPM-A CI", "cG RAPM-S", "cG RAPM-S CI",
            "PDO",
            "NFI RAPM", "NFI RAPM CI", "NFI RAPM-A", "NFI RAPM-A CI",
            "NFI RAPM-S", "NFI RAPM-S CI",
            "RelNFI%", "RelNFI-A%", "RelNFI-S%", "NFI%", "NFI-A/60", "NFI-S/60",
            # ITI (3-season pooled) replaces the retired OZI/DZI/NZI/TZI player indices.
            "DZ Start%", "NZ FO%", "OZ Start%",
            "ITI", "ITI CI", "ITI-A", "ITI-A CI", "ITI-S", "ITI-S CI",
            *_EDGE_VALUE_DISP, *_SIT_PLAIN, *BOX_FAMILY_COLS]
    # Zone now populates for single seasons too (per-season files), so it is no
    # longer stripped; the in-frame filter below drops it only if truly absent.
    cols = [c for c in cols if c in df.columns]
    # Metric-family display: identity columns (no family) always show; a family's
    # columns show only when that family is selected. Nothing selected = identity
    # columns only. A column may belong to more than one family (e.g. OZ/DZ
    # Start% under both Zone Impact and EDGE) — show it if ANY selected family
    # claims it.
    _fam_of = {}
    for _fam, _fcols in PLAYER_FAMILY_COLS.items():
        for _col in _fcols:
            _fam_of.setdefault(_col, set()).add(_fam)
    _shown = set(display_fams)
    cols = [c for c in cols if not _fam_of.get(c) or _fam_of[c] & _shown]
    disp = df[cols].copy()

    fmt = {}
    for c in ("NFI%", "xG-QG%", "NFI-QG%", "RelNFI-QG%", "RelxG-QG%",
              "xG-QG-F%", "xG-QG-A%", "NFI-QG-A%", "NFI-QG-S%", *XG_CTX_QG):
        if c in disp.columns:
            fmt[c] = lambda x: "—" if pd.isna(x) else f"{x * 100:.1f}%"
    for c in ("RelNFI%", "RelNFI-A%", "RelNFI-S%", "RelxG%", "RelxG-F%", "RelxG-A%"):
        if c in disp.columns:
            fmt[c] = lambda x: "—" if pd.isna(x) else f"{x:+.2f}"
    for c in ("NFI-A/60", "NFI-S/60"):
        if c in disp.columns:
            fmt[c] = lambda x: "—" if pd.isna(x) else f"{x:.1f}"
    for c in ("xGF/60", "xGA/60"):
        if c in disp.columns:
            fmt[c] = lambda x: "—" if pd.isna(x) else f"{x:.2f}"
    for c in ("xG%", "xG RAPM%", *XG_CTX_TIER):
        if c in disp.columns:
            fmt[c] = lambda x: "—" if pd.isna(x) else f"{x:.1f}%"
    if "PDO" in disp.columns:
        fmt["PDO"] = lambda x: "—" if pd.isna(x) else f"{x:.1f}"
    if "PDOxG" in disp.columns:
        fmt["PDOxG"] = lambda x: "—" if pd.isna(x) else f"{x:+.1f}"
    # RAPM net/A/S — signed (positive = better). ITI in whole-ish numbers (1 dp),
    # NFI/cG RAPM per-60 rates (2 dp). The adjacent "… CI" columns are strings.
    for _c in ("NFI RAPM", "NFI RAPM-A", "NFI RAPM-S", "xG RAPM-A", "xG RAPM-S",
               "cG RAPM", "cG RAPM-A", "cG RAPM-S"):
        if _c in disp.columns:
            fmt[_c] = lambda x: "—" if pd.isna(x) else f"{x:+.2f}"
    for _c in ("ITI", "ITI-A", "ITI-S"):
        if _c in disp.columns:
            fmt[_c] = lambda x: "—" if pd.isna(x) else f"{x:+.1f}"
    if "PrimP" in disp.columns:
        fmt["PrimP"] = lambda x: "—" if pd.isna(x) else f"{x:,.0f}"
    if "CCG" in disp.columns:
        fmt["CCG"] = lambda x: "—" if pd.isna(x) else f"{x:,.0f}"
    if "CCG/60" in disp.columns:
        fmt["CCG/60"] = lambda x: "—" if pd.isna(x) else f"{x:.2f}"
    if "Rel-CCG" in disp.columns:
        fmt["Rel-CCG"] = lambda x: "—" if pd.isna(x) else f"{x:+.1f}"
    if "Rel-CCG/60" in disp.columns:
        fmt["Rel-CCG/60"] = lambda x: "—" if pd.isna(x) else f"{x:+.2f}"
    for c in ("OZI", "DZI", "NZI", "TZI"):
        if c in disp.columns:
            fmt[c] = lambda x: "—" if pd.isna(x) else f"{x:.1f}"
    if "Elite Rating" in disp.columns:
        fmt["Elite Rating"] = lambda x: "—" if pd.isna(x) else f"{x:.1f}"
    if "PP Rating" in disp.columns:
        fmt["PP Rating"] = lambda x: "—" if pd.isna(x) else f"{x:.1f}"
    if "PK Rating" in disp.columns:      # plain signed number, no diverging colour
        fmt["PK Rating"] = lambda x: "—" if pd.isna(x) else f"{x:+.2f}"
    for c in ("Elite Exposure F%", "Elite Exposure D%", "Elite Exposure%", "Elite Support%",
              "Elite xGF%", "Mid xGF%", "Easy xGF%"):
        if c in disp.columns:
            fmt[c] = lambda x: "—" if pd.isna(x) else f"{x:.1f}%"
    for c in ("Elite ixG", "Mid ixG", "Easy ixG"):
        if c in disp.columns:
            fmt[c] = lambda x: "—" if pd.isna(x) else f"{x:.2f}"
    for c in ("OZ Start%", "DZ Start%", "NZ FO%"):
        if c in disp.columns:
            fmt[c] = lambda x: "—" if pd.isna(x) else f"{x:.1f}%"
    for c in ("EDGE OZ%", "EDGE OZ% (EV)", "EDGE NZ%", "EDGE DZ%"):
        if c in disp.columns:
            fmt[c] = lambda x: "—" if pd.isna(x) else f"{x*100:.1f}%"
    if "EDGE Top Speed" in disp.columns:
        fmt["EDGE Top Speed"] = lambda x: "—" if pd.isna(x) else f"{x:.1f} mph"
    if "EDGE Bursts 20+" in disp.columns:
        fmt["EDGE Bursts 20+"] = lambda x: "—" if pd.isna(x) else f"{x:.0f}"
    if "EDGE Distance (mi)" in disp.columns:
        fmt["EDGE Distance (mi)"] = lambda x: "—" if pd.isna(x) else f"{x:.1f} mi"
    if "EDGE Distance/60" in disp.columns:
        fmt["EDGE Distance/60"] = lambda x: "—" if pd.isna(x) else f"{x:.2f} mi/60"
    if "EDGE Bursts/60" in disp.columns:
        fmt["EDGE Bursts/60"] = lambda x: "—" if pd.isna(x) else f"{x:.2f}"
    if "EZI" in disp.columns:
        fmt["EZI"] = lambda x: "—" if pd.isna(x) else f"{x:.1f}"
    if "TOI" in disp.columns:
        fmt["TOI"] = lambda x: "—" if pd.isna(x) else f"{x:,.0f}"
    if "TOI/GP" in disp.columns:
        fmt["TOI/GP"] = lambda x: "—" if pd.isna(x) else f"{x:.1f}"
    # Situation-driven suite formatters (plain names after unification).
    for c in ("CF/60", "CA/60", "FF/60", "FA/60", "GF/60", "GA/60",
              "iCF/60", "iG/60", "PP Value", "PK Value"):
        if c in disp.columns:
            fmt[c] = lambda x: "—" if pd.isna(x) else f"{x:.1f}"
    for c in ("ixG/60", "ixG"):
        if c in disp.columns:
            fmt[c] = lambda x: "—" if pd.isna(x) else f"{x:.2f}"
    for c in ("CF%", "FF%", "GF%"):
        if c in disp.columns:
            fmt[c] = lambda x: "—" if pd.isna(x) else f"{x:.1f}%"
    for c in ("RelCF%", "RelxGF%"):
        if c in disp.columns:
            fmt[c] = lambda x: "—" if pd.isna(x) else f"{x:+.1f}"
    if "iG" in disp.columns:
        fmt["iG"] = lambda x: "—" if pd.isna(x) else f"{x:.0f}"
    # Box-score counting stats: integers, except the two percentages.
    for c in BOX_FAMILY_COLS:
        if c in disp.columns:
            fmt[c] = ((lambda x: "—" if pd.isna(x) else f"{x:.1f}%")
                      if c in ("Shot%", "FO%", "SO%", "PPG Share%", "PPA Share%")
                      else (lambda x: "—" if pd.isna(x) else f"{x:,.0f}"))
    for c in ("GP",):
        if c in disp.columns:
            fmt[c] = lambda x: "—" if pd.isna(x) else f"{int(x):,}"

    _player_rank = _PLAYER_RANK_COLS + [*_EDGE_VALUE_DISP, *BOX_FAMILY_COLS]
    _lower = _PLAYER_LOWER
    # Second bracket number = within-team rank. With a team selected, rank within
    # that team; otherwise within each player's own team (the single-team column:
    # most games that season, as the drill-in ranks do). Computed
    # per-row over the qualified cohort and keyed to the displayed rows by id.
    _team_rank_idx = {}
    _df_pid = dict(zip(df.index, df["player_id"]))
    if team_sel != "All":
        _tc = (rank_cohort[rank_cohort["_teams"].apply(lambda ts: team_sel in ts)]
               if _has_teams else rank_cohort[rank_cohort["Team"] == team_sel])
        for col in _player_rank:
            if col not in _tc.columns:
                continue
            tr = pd.to_numeric(_tc[col], errors="coerce").rank(
                ascending=(col in _lower), method="min")
            p2t = dict(zip(_tc["player_id"], tr))
            _team_rank_idx[col] = {i: int(p2t[p]) for i, p in _df_pid.items()
                                   if pd.notna(p2t.get(p))}
    else:
        _coh_team = rank_cohort.get("_own_team", rank_cohort.get("Team"))
        if _coh_team is not None:
            for col in _player_rank:
                if col not in rank_cohort.columns:
                    continue
                tr = pd.to_numeric(rank_cohort[col], errors="coerce").groupby(
                    _coh_team).rank(ascending=(col in _lower), method="min")
                p2t = dict(zip(rank_cohort["player_id"], tr))
                _team_rank_idx[col] = {i: int(p2t[p]) for i, p in _df_pid.items()
                                       if pd.notna(p2t.get(p))}
    _pl_qual = ((pd.to_numeric(disp["TOI"], errors="coerce").fillna(0) >= min_toi)
               & (pd.to_numeric(disp["GP"], errors="coerce").fillna(0) >= min_gp))
    _apply_ranks(disp, fmt, rank_cohort, _player_rank, lower_better=_lower,
                 mark_unranked=True, qualified=_pl_qual, team_rank_idx=_team_rank_idx)
    _lb_cohort_txt = {"F": "forwards", "D": "defense"}.get(pos, "all skaters")
    st.caption(f"Each value shows **(league / team)** rank — rank among "
               f"**{_lb_cohort_txt}** league-wide, then among their own team's skaters "
               "that season. NFI-S/60 (shots against): lowest = #1.")
    _sort_hint()
    st.caption("Click a row to open that player's detail (collapses the list).")
    _gen = st.session_state.get("_pl_tbl_gen", 0)
    _event = _show_df(disp.style.format(fmt, na_rep="—"), hide_index=True,
                      on_select="rerun", selection_mode="single-row",
                      key=f"players_tbl_{_gen}")

    if playoffs:
        start_note = " · zone starts pooled across playoffs"
    elif SEASON_KEY.get(season_label) == "pooled_2yr":
        start_note = " · zone starts pooled 2024-25 + 2025-26"
    elif is_pooled:
        start_note = " · zone starts pooled across all seasons"
    else:
        start_note = " · zone starts for this season"
    # RAPM legend (NFI RAPM / ITI / cG RAPM / xG RAPM are the same 3-season-pooled values in
    # every scope). ● = interval clears zero; ⚠ = collinearity-flagged.
    rapm_note = (" · **NFI RAPM / ITI / cG RAPM / xG RAPM** are 3-season pooled (2024-25 to "
                 "2026-27), net = Attack + Suppress, + = better (**xG RAPM%** is a share, "
                 "50 = average); **●** in the CI = "
                 "95% interval clears zero (50 for xG RAPM%); **⚠** = collinearity-flagged (≥ 65% of "
                 "5v5 ice with one teammate — estimate less certain, not lower). ITI "
                 "replaces the retired OZI/DZI/NZI/TZI player indices (now a Teams-tab "
                 "/ faceoff diagnostic only).")
    st.caption(
        f"{len(disp):,} players (≥ {min_toi:,} ES min, ≥ {min_gp} GP) · {scope_label} · "
        f"sorted by RelNFI% descending · ranked at ≥ {min_toi:,} ES min / ≥ {min_gp} GP "
        f"(else UR){start_note} · the Min GP / Min ES TOI sliders set the ranking floor "
        "directly — lower them to rank more players, raise them to tighten the cohort"
        f"{rapm_note}"
    )

    import altair as alt
    _team_scoped = team_sel != "All"
    # OZ Start% (the scatter color source) only exists on a pooled season, so
    # a team filter applied while a single season is selected silently lost
    # its color — same fix as the drill-in's team-scatters getting their own
    # always-pooled frame. Backfill it here from the pooled frame (color-only
    # use; doesn't touch anything else this season's df carries).
    if "OZ Start%" not in df.columns:
        _oz_backfill, _ = _build_players_frame("4yr (2022-2026)")
        if not _oz_backfill.empty and "OZ Start%" in _oz_backfill.columns:
            df = df.merge(_oz_backfill[["player_id", "OZ Start%"]], on="player_id", how="left")
    # Scatter/bar/distribution charts below use `df` (merged, renamed, but NOT
    # narrowed by the family-pill column filter that `disp` went through) so
    # they always show whenever their underlying data exists — regardless of
    # which metric-family pills are toggled. Only genuine data-availability
    # gates remain (e.g. is_pooled for Start%, since that data has no
    # per-season cut).
    # Elite Exposure landscape (part of Player Ratings). Below all other scatters
    # by default; floats to the TOP of the scatter section when Player Ratings is
    # the selected family.
    def _elite_exp_scatter():
        # Pass the slider-filtered cohort's ids so the scatter matches the table.
        _ids = set(df["player_id"].dropna().astype(int)) if "player_id" in df.columns else None
        # Elite, then Mid, then Easy (same layout each) — read top-to-bottom to see
        # how a player holds up as competition eases.
        for _tier, _lbl in (("elite", "Elite Exposure vs Elite xGF%"),
                            ("mid", "Mid Exposure vs Mid xGF%"),
                            ("easy", "Easy Exposure vs Easy xGF%")):
            st.markdown(f"<h4 style='color:{PALETTE['text']}; margin-top:1rem;'>"
                        f"{_lbl}</h4>", unsafe_allow_html=True)
            _ctx_scatter(season_label, pos, team_sel, eligible_ids=_ids, tier=_tier)
            if playoffs:        # RAPM is regular season only
                continue
            st.markdown(f"<h4 style='color:{PALETTE['text']}; margin-top:1rem;'>"
                        f"{_lbl.replace('xGF%', 'RAPM xGF%')}</h4>", unsafe_allow_html=True)
            _ctx_scatter(season_label, pos, team_sel, eligible_ids=_ids, tier=_tier, rapm=True)

    # Elite Exposure is the Player Ratings family scatter: it floats to the TOP of
    # the scatter section when Player Ratings is the selected family, otherwise it
    # sits in family order right after the Quality Games scatters.
    _pr_first = "Player Ratings" in display_fams
    if _pr_first:
        _elite_exp_scatter()

    if {"PDOxG", "xG_QG_pct"}.issubset(df.columns):
        st.markdown(f"<h4 style='color:{PALETTE['text']}; margin-top:1rem;'>PDOxG vs xG-QG%</h4>",
                    unsafe_allow_html=True)
        _pdoxg_xgqg_scatter(df, _team_scoped, year_label=scope_label)
        _rapm_twin(_pdoxg_xgqg_scatter, "PDOxG vs xG RAPM-QG%", df, ("PDOxG", "xG RAPM-QG%"),
                   _team_scoped, year_label=scope_label)

    if {"PDOxG", "NFI_QG_pct"}.issubset(df.columns):
        st.markdown(f"<h4 style='color:{PALETTE['text']}; margin-top:1rem;'>PDOxG vs NFI-QG%</h4>",
                    unsafe_allow_html=True)
        _pdoxg_nfiqg_scatter(df, _team_scoped, year_label=scope_label)

    if {"xG_QG_pct", "NFI_QG_pct"}.issubset(df.columns):
        st.markdown(f"<h4 style='color:{PALETTE['text']}; margin-top:1rem;'>xG-QG% vs NFI-QG%</h4>",
                    unsafe_allow_html=True)
        _xgqg_nfiqg_scatter(df, _team_scoped, year_label=scope_label)
        _rapm_twin(_xgqg_nfiqg_scatter, "xG RAPM-QG% vs NFI-QG%", df, ("xG RAPM-QG%", "NFI_QG_pct"),
                   _team_scoped, year_label=scope_label)

    if "xG%" in df.columns and ("xG_QG_pct" in df.columns or "xG-QG%" in df.columns):
        st.markdown(f"<h4 style='color:{PALETTE['text']}; margin-top:1rem;'>xG-QG% vs xG%</h4>",
                    unsafe_allow_html=True)
        _xgqg_xg_scatter(df, _team_scoped, year_label=scope_label)
        _rapm_twin(_xgqg_xg_scatter, "xG RAPM-QG% vs xG RAPM%", df, ("xG RAPM-QG%", "xG RAPM%"),
                   _team_scoped, year_label=scope_label)

    # Elite Exposure — right after the Quality-Games scatters (family order),
    # unless it already floated to the top above.
    if not _pr_first:
        _elite_exp_scatter()

    if {"PDOxG", "xG%"}.issubset(df.columns):
        st.markdown(f"<h4 style='color:{PALETTE['text']}; margin-top:1rem;'>PDOxG vs xG%</h4>",
                    unsafe_allow_html=True)
        _pdo_xg_scatter(df, _team_scoped, year_label=scope_label)
        _rapm_twin(_pdo_xg_scatter, "PDOxG vs xG RAPM%", df, ("PDOxG", "xG RAPM%"),
                   _team_scoped, year_label=scope_label)

    if {"PDOxG", "NFI%"}.issubset(df.columns):
        st.markdown(f"<h4 style='color:{PALETTE['text']}; margin-top:1rem;'>PDOxG vs NFI%</h4>",
                    unsafe_allow_html=True)
        _pdo_nfi_scatter(df, _team_scoped, year_label=scope_label)

    if {"NFI%", "xG%"}.issubset(df.columns):
        st.markdown(f"<h4 style='color:{PALETTE['text']}; margin-top:1rem;'>NFI% vs xG%</h4>",
                    unsafe_allow_html=True)
        _nfi_xg_scatter(df, _team_scoped, year_label=scope_label)
        _rapm_twin(_nfi_xg_scatter, "NFI% vs xG RAPM%", df, ("NFI%", "xG RAPM%"),
                   _team_scoped, year_label=scope_label)

    if {"ITI", "xG%"}.issubset(df.columns):
        st.markdown(f"<h4 style='color:{PALETTE['text']}; margin-top:1rem;'>ITI vs xG%</h4>",
                    unsafe_allow_html=True)
        _iti_xg_scatter(df, _team_scoped, year_label=scope_label)
        _rapm_twin(_iti_xg_scatter, "ITI vs xG RAPM%", df, ("ITI", "xG RAPM%"),
                   _team_scoped, year_label=scope_label)

    if {"NZ FO%", "OZ Start%"}.issubset(df.columns):
        st.markdown(f"<h4 style='color:{PALETTE['text']}; margin-top:1rem;'>Zone Starts: O-Zone Share "
                    f"vs Neutral-Zone Share</h4>", unsafe_allow_html=True)
        _zone_start_scatter(df, _team_scoped, year_label=scope_label)

    if {"EDGE DZ%", "EDGE OZ%"}.issubset(df.columns):
        st.markdown(f"<h4 style='color:{PALETTE['text']}; margin-top:1rem;'>EDGE: D-Zone vs "
                    f"O-Zone Time%</h4>", unsafe_allow_html=True)
        _edge_zone_scatter(df, _team_scoped, year_label=scope_label)

    if {"EDGE OZ%", "DZ Start%"}.issubset(df.columns):
        st.markdown(f"<h4 style='color:{PALETTE['text']}; margin-top:1rem;'>EZI: EDGE O-Zone "
                    f"Time vs D-Zone Starts</h4>", unsafe_allow_html=True)
        _ezi_scatter(df, _team_scoped, year_label=scope_label)

    if {"EDGE Top Speed", "EDGE Bursts 20+"}.issubset(df.columns):
        _edge_speed_scatter(df, _team_scoped)

    # Row click → drill into that player (collapse the list). Bump the table key
    # so the leaderboard re-renders without a stale selection when we come back.
    _sel_rows = getattr(getattr(_event, "selection", None), "rows", None)
    if _sel_rows:
        st.session_state["_pl_drill"] = int(df.iloc[_sel_rows[0]]["player_id"])
        st.session_state["_pl_tbl_gen"] = _gen + 1
        st.rerun()


def _render_player_playoff_summary(frame: pd.DataFrame, pid: int) -> None:
    """Pooled all-playoffs metric summary for one player (the playoff Detail view
    — no per-season trend; playoff producers publish the pooled view)."""
    row = frame[frame["player_id"] == pid]
    if row.empty:
        st.info("No pooled playoff data for this player.")
        return
    r = row.iloc[0]

    def _f(col, kind):
        v = r.get(col)
        if pd.isna(v):
            return "—"
        if kind == "pct":
            return f"{v * 100:.1f}%"
        if kind == "rate":
            return f"{v:.1f}"
        if kind == "toi":
            return f"{v:,.0f}"
        return f"{v}"

    def _rel(col):
        v = r.get(col)
        return "—" if pd.isna(v) else f"{v:+.2f}"

    # Quality Games metrics first, then NFI family, Zone Impact, and TOI.
    items = [
        ("NFI-QG%", _f("NFI_QG_pct", "pct")),
        ("RelNFI-QG%", _f("RelNFI_QG_pct", "pct")),
        ("xG-QG%", _f("xG_QG_pct", "pct")),
        ("RelxG-QG%", _f("RelxG_QG_pct", "pct")),
        ("RelxG%", _rel("RelxG_pct")),
        ("RelNFI%", _rel("RelNFI_pct")),
        ("RelNFI-A%", _rel("RelNFI_F_pct")),
        ("RelNFI-S%", _rel("RelNFI_A_pct")),
        ("NFI%", _f("NFI_pct", "pct")),
        ("NFI-A/60", _f("NFI_A_rate", "rate")),
        ("NFI-S/60", _f("NFI_S_rate", "rate")),
        ("OZI", _f("OZI", "rate")),
        ("DZI", _f("DZI", "rate")),
        ("NZI", _f("NZI", "rate")),
        ("TZI", _f("TZI", "rate")),
        ("ES TOI (min)", _f("toi_min", "toi")),
    ]
    st.caption(f"**{r['player_name']} ({r['position']})** · pooled playoffs.")
    # Horizontal layout: metrics as columns, a single value row (matches the rest
    # of the app), rather than a tall two-column Metric/Value table.
    hdf = pd.DataFrame([{m: v for m, v in items}])[[m for m, _ in items]]
    _show_df(hdf, width="stretch", hide_index=True)

    # Combined NFI+xG Quality-Games bar (Raw+Rel paired) and the Zone Impact bar
    # — same charts as the regular-season drill-in, built from this player's
    # pooled playoff row, both on the shared fixed 30–75 y-axis.
    qg_vals = {m: (float(r[_P2YR_MAP[m]]) * 100
                   if _P2YR_MAP.get(m) in r.index and pd.notna(r.get(_P2YR_MAP[m]))
                   else np.nan)
               for m in _QG_BAR_METRICS}
    if any(pd.notna(v) for v in qg_vals.values()):
        _qg_paired_bar_chart(
            qg_vals, "Playoffs",
            caption="Quality Games % vs **50**.",
            dl_prefix="QG-bars-playoffs")
    zone_vals = {m: (float(r[m]) if m in r.index and pd.notna(r.get(m)) else np.nan)
                 for m in _ZONE_BAR_METRICS}
    if any(pd.notna(v) for v in zone_vals.values()):
        _qg_bar_chart(zone_vals, "Playoffs",
                     caption="Zone Impact index vs **50** (league average).",
                     dl_prefix="Zone-bars-playoffs", ydomain=_PROFILE_BAR_YDOM,
                     title="Zone Impact Index")

    # Team scatters, scoped to this player's playoff team. Zone-start% still
    # isn't computed for playoffs, so only 4 of the 5 regular-season scatters
    # are buildable here.
    _team = r.get("team")
    if isinstance(_team, str) and _team and "team" in frame.columns:
        _tf = (frame[frame["team"] == _team]
               .rename(columns={"player_name": "Player", "NFI_pct": "NFI%"}))
        _hi = r.get("player_name")
        if {"Player", "PDOxG", "xG%"}.issubset(_tf.columns):
            st.markdown(f"<h4 style='color:{PALETTE['text']}; margin-top:1rem;'>"
                        f"{_team} PDOxG vs xG% (playoffs)</h4>", unsafe_allow_html=True)
            _pdo_xg_scatter(_tf, True, dl_suffix="-playoffs", highlight_name=_hi,
                          year_label="Playoffs")
        if {"Player", "PDOxG", "NFI%"}.issubset(_tf.columns):
            st.markdown(f"<h4 style='color:{PALETTE['text']}; margin-top:1rem;'>"
                        f"{_team} PDOxG vs NFI% (playoffs)</h4>", unsafe_allow_html=True)
            _pdo_nfi_scatter(_tf, True, dl_suffix="-playoffs", highlight_name=_hi,
                           year_label="Playoffs")
        if {"Player", "NFI%", "xG%"}.issubset(_tf.columns):
            st.markdown(f"<h4 style='color:{PALETTE['text']}; margin-top:1rem;'>"
                        f"{_team} NFI% vs xG% (playoffs)</h4>", unsafe_allow_html=True)
            _nfi_xg_scatter(_tf, True, dl_suffix="-playoffs", highlight_name=_hi,
                          year_label="Playoffs")
        if {"Player", "EDGE DZ%", "EDGE OZ%"}.issubset(_tf.columns):
            st.markdown(f"<h4 style='color:{PALETTE['text']}; margin-top:1rem;'>"
                        f"{_team} EDGE: D-Zone vs O-Zone Time% (playoffs)</h4>",
                        unsafe_allow_html=True)
            _edge_zone_scatter(_tf, True, dl_suffix="-playoffs", highlight_name=_hi,
                              year_label="Playoffs")
        if {"Player", "EDGE Top Speed"}.issubset(_tf.columns):
            _edge_speed_scatter(_tf, True, dl_suffix="-playoffs", highlight_name=_hi,
                               year_label="Playoffs", league_df=frame,
                               title_prefix=f"{_team} EDGE: Speed Bursts vs Top Speed (playoffs)")


# ---------------------------------------------------------------------------
# Teams tab — team NFI% (CNFI+MNFI share) + Attack/Suppress + Quality Games
# ---------------------------------------------------------------------------
POOLED_SEASONS = ["20222023", "20232024", "20242025", "20252026"]


@st.cache_data(show_spinner=False, ttl=3600)
def load_team_level() -> pd.DataFrame:
    fp = REPO_ROOT / "NFI" / "output" / "team_level_all_metrics.csv"
    if not fp.exists():
        return pd.DataFrame()
    df = pd.read_csv(fp)
    df["season"] = df["season"].astype(str)
    df["team"] = df["team"].replace({"ARI": "UTA"})  # legacy code → current
    return df


@st.cache_data(show_spinner=False, ttl=3600)
def load_team_qg() -> pd.DataFrame:
    fp = REPO_ROOT / "Quality_Games" / "output" / "per_team_season.csv"
    if not fp.exists():
        return pd.DataFrame()
    df = pd.read_csv(fp).rename(columns={"team_abbrev": "team"})
    df["season"] = df["season"].astype(str)
    df["team"] = df["team"].replace({"ARI": "UTA"})
    return df


@st.cache_data(show_spinner=False, ttl=3600)
def load_team_attack_suppress() -> pd.DataFrame:
    """Per-(season, team) team Attack/Suppress: raw counts + games + per-game
    rates, all seasons 2022-23..2025-26. Counts/games are additive, so pooled
    windows use ratio-of-sums (see _team_attack_suppress)."""
    fp = REPO_ROOT / "NFI" / "output" / "team_nfi_verification_and_attack_suppress.csv"
    if not fp.exists():
        return pd.DataFrame()
    df = pd.read_csv(fp)
    df["season"] = df["season"].astype(str)
    df["team"] = df["team"].replace({"ARI": "UTA"})  # franchise continuity for pools
    keep = ["season", "team", "attack_count", "suppress_count",
            "games_played", "attack_per_game", "suppress_per_game"]
    return df[[c for c in keep if c in df.columns]].copy()


def _team_attack_suppress(key: str) -> pd.DataFrame:
    """Team Attack/Suppress per-game for a scope, named for direct merge.
    key: 'pooled' (4yr 2022-26), 'pooled_2yr' (2024-26), or a season string.
    Pools are ratio-of-sums: sum(counts)/sum(games) — NOT averaged per-game."""
    a = load_team_attack_suppress()
    if a.empty:
        return pd.DataFrame()
    if key == "pooled":
        sub = a[a["season"].isin(POOLED_SEASONS)]
    elif key == "pooled_2yr":
        sub = a[a["season"].isin(POOLED_2YR_SEASONS)]
    else:
        sub = a[a["season"] == key]
    if sub.empty:
        return pd.DataFrame()
    g = sub.groupby("team").agg(_ac=("attack_count", "sum"),
                                _sc=("suppress_count", "sum"),
                                _gp=("games_played", "sum")).reset_index()
    ok = g["_gp"] > 0
    g["Attack events"] = np.where(ok, g["_ac"] / g["_gp"], np.nan)
    g["Suppress events"] = np.where(ok, g["_sc"] / g["_gp"], np.nan)
    return g[["team", "Attack events", "Suppress events"]]


@st.cache_data(show_spinner=False, ttl=3600)
def load_team_box_score() -> pd.DataFrame:
    """Team box-score + special-teams totals from Data/team_box_score.csv (built
    by NFI/scripts/build_team_box_score.py). These are the league's OWN team
    totals, so a mid-season trade doesn't smear a player line across a pseudo-
    team the way aggregating the skater box would."""
    fp = REPO_ROOT / "Data" / "team_box_score.csv"
    if not fp.exists():
        return pd.DataFrame()
    df = pd.read_csv(fp, dtype={"season": str})
    df["team"] = df["team"].replace({"ARI": "UTA"})
    return df


# Team box-score display: counting stats + special teams. Raw counts sum across
# pooled scopes; the %s / shares are recomputed from the sums (ratio of sums).
_TEAM_BOX_SUMS = ["goalsFor", "goalsAgainst", "shots", "hits", "blockedShots",
                  "takeaways", "giveaways", "emptyNetGoals",
                  "powerPlayGoalsFor", "ppOpportunities", "ppGoalsAgainst",
                  "timesShorthanded", "shGoalsFor", "shGoalsAgainst"]
_TEAM_BOX_COUNT_REN = {"shots": "Shots", "hits": "Hits", "blockedShots": "Blk",
                       "takeaways": "TK", "giveaways": "GV",
                       "emptyNetGoals": "EN G", "powerPlayGoalsFor": "PPGF",
                       "ppOpportunities": "PP Opp", "ppGoalsAgainst": "PPGA",
                       "timesShorthanded": "Times SH", "shGoalsFor": "SHGF",
                       "shGoalsAgainst": "SHGA"}
# Box Score family = team counting stats; Special Teams family = the PP/PK suite.
# PP%/PK% are the OFFICIAL success rates; PPG Share% / SHGA Share% are the "share
# of offense / defense" versions (a diff view the user wanted alongside).
TEAM_BOX_COUNT_COLS = ["Shots", "Hits", "Blk", "TK", "GV", "EN G"]
TEAM_ST_COLS = ["PP%", "PK%", "PPG Share%", "SHGA Share%",
                "PPGF", "PP Opp", "PPGA", "Times SH", "SHGF", "SHGA"]


def _team_box_frame(key: str) -> pd.DataFrame:
    """Per-team box-score + special-teams columns for a scope. key: 'pooled'
    (4yr 2022-26), 'pooled_2yr' (2024-26), or a season string. Regular season
    only (the league table's scope); raw counts summed, %s recomputed from sums."""
    d = load_team_box_score()
    if d.empty:
        return pd.DataFrame()
    d = d[d["game_type"] == "regular"]
    if key == "pooled":
        d = d[d["season"].isin(POOLED_SEASONS)]
    elif key == "pooled_2yr":
        d = d[d["season"].isin(POOLED_2YR_SEASONS)]
    else:
        d = d[d["season"] == key]
    if d.empty:
        return pd.DataFrame()
    sums = {c: (c, "sum") for c in _TEAM_BOX_SUMS if c in d.columns}
    g = d.groupby("team").agg(**sums).reset_index()
    ppo, tsh = g["ppOpportunities"], g["timesShorthanded"]
    g["PP%"] = np.where(ppo > 0, g["powerPlayGoalsFor"] / ppo * 100, np.nan)
    g["PK%"] = np.where(tsh > 0, (1 - g["ppGoalsAgainst"] / tsh) * 100, np.nan)
    g["PPG Share%"] = np.where(g["goalsFor"] > 0,
                               g["powerPlayGoalsFor"] / g["goalsFor"] * 100, np.nan)
    g["SHGA Share%"] = np.where(g["goalsAgainst"] > 0,
                                g["ppGoalsAgainst"] / g["goalsAgainst"] * 100, np.nan)
    g = g.rename(columns=_TEAM_BOX_COUNT_REN)
    keep = ["team"] + [c for c in (TEAM_BOX_COUNT_COLS + TEAM_ST_COLS) if c in g.columns]
    return g[keep]


@st.cache_data(show_spinner=False, ttl=3600)
def load_team_zone() -> pd.DataFrame:
    """Team Zone Impact (OZI/DZI/NZI/TZI + composite, 0–100 index, 50 = average
    team) per window from NFI/output/team_zone.csv (built by
    NFI/scripts/build_team_zone.py). Windows: '4y_pool' (2022-26), '2y_2426'
    (2024-26). TOI-weighted mean of the per-player 0-100 index."""
    fp = REPO_ROOT / "NFI" / "output" / "team_zone.csv"
    if not fp.exists():
        return pd.DataFrame()
    df = pd.read_csv(fp)
    df["team"] = df["team"].replace({"ARI": "UTA"})
    return df


def _team_zone_window(key: str) -> str:
    """Season key → team-zone window. Single seasons now have their OWN window
    (the 2024-25 hit-zoneCode corruption is fixed upstream by
    repair_hit_zonecodes.py, so per-season team zone is trustworthy); the two
    pools map to their pool windows."""
    if key == "pooled_2yr":
        return "2y_2426"
    if key == "pooled":
        return "4y_pool"
    # single-season code "20242025" → the "2024-25" window
    return SEASON_DISPLAY.get(key, "4y_pool")


def _team_nfi_share(df: pd.DataFrame) -> np.ndarray:
    """Post-audit team NFI% = CNFI+MNFI Fenwick for / (for + against). Excludes FNFI."""
    ffor = df["CNFI_FF"] + df["MNFI_FF"]
    fagn = df["CNFI_FA"] + df["MNFI_FA"]
    denom = ffor + fagn
    return np.where(denom > 0, ffor / denom, np.nan)


@st.cache_data(show_spinner=False, ttl=3600)
def load_team_playoffs() -> pd.DataFrame:
    """Pooled all_playoffs team NFI% + Attack/Suppress events (per game) from
    team_nfi_verification_and_attack_suppress_playoffs.csv. NFI% is the
    post-audit CNFI+MNFI share (fraction), Attack/Suppress are per-game counts."""
    fp = REPO_ROOT / "NFI" / "output" / "team_nfi_verification_and_attack_suppress_playoffs.csv"
    if not fp.exists():
        return pd.DataFrame()
    df = pd.read_csv(fp)
    df["season"] = df["season"].astype(str)
    df = df[df["season"] == PLAYOFF_SCOPE].copy()
    df["team"] = df["team"].replace({"ARI": "UTA"})
    return df.rename(columns={"games_played": "GP",
                              "team_nfi_pct_post_audit": "NFI%",
                              "attack_per_game": "Attack events",
                              "suppress_per_game": "Suppress events"})[
        ["team", "GP", "NFI%", "Attack events", "Suppress events"]]


@st.cache_data(show_spinner=False, ttl=3600)
def load_team_qg_playoffs() -> pd.DataFrame:
    fp = REPO_ROOT / "Quality_Games" / "output" / "per_team_season_playoffs.csv"
    if not fp.exists():
        return pd.DataFrame()
    df = pd.read_csv(fp).rename(columns={"team_abbrev": "team"})
    df["season"] = df["season"].astype(str)
    df["team"] = df["team"].replace({"ARI": "UTA"})
    return df[df["season"] == PLAYOFF_SCOPE].copy()


@st.cache_data(show_spinner=False, ttl=3600)
def load_team_zone_playoffs() -> pd.DataFrame:
    fp = REPO_ROOT / "NFI" / "output" / "team_zone_playoffs.csv"
    if not fp.exists():
        return pd.DataFrame()
    df = pd.read_csv(fp)
    df["window"] = df["window"].astype(str)
    df["team"] = df["team"].replace({"ARI": "UTA"})
    return df[df["window"] == PLAYOFF_SCOPE].copy()


def _render_teams_playoffs(season_label: str) -> None:
    """Teams tab, pooled all-playoffs view (2022-23 → 2025-26)."""
    st.caption("Playoff view — all playoff games (2022-23 → 2025-26) pooled.")
    team = load_team_playoffs()
    if team.empty:
        st.error("Playoff team data not found "
                 "(`NFI/output/team_nfi_verification_and_attack_suppress_playoffs.csv`).")
        return

    qg = load_team_qg_playoffs()
    if not qg.empty:
        q = qg[["team", "total_team_TOI_min", "team_xG_QG_pct", "team_NFI_QG_pct"]].rename(
            columns={"total_team_TOI_min": "TOI",
                     "team_xG_QG_pct": "xG-QG%", "team_NFI_QG_pct": "NFI-QG%"})
        team = team.merge(q, on="team", how="left")

    zcols = ["OZI", "DZI", "NZI", "TZI"]
    tz = load_team_zone_playoffs()
    if not tz.empty:
        team = team.merge(tz[["team"] + zcols], on="team", how="left")

    for c in ["TOI", "xG-QG%", "NFI-QG%"] + zcols:
        if c not in team.columns:
            team[c] = np.nan

    team = team.rename(columns={"team": "Team"})
    team = team.sort_values("NFI%", ascending=False, na_position="last").reset_index(drop=True)
    cols = (["Team", "GP", "TOI", "NFI%", "Attack events", "Suppress events"]
            + zcols + ["xG-QG%", "NFI-QG%"])
    disp = team[[c for c in cols if c in team.columns]].copy()

    fmt = {}
    for c in ("NFI%", "xG-QG%", "NFI-QG%"):
        if c in disp:
            fmt[c] = lambda x: "—" if pd.isna(x) else f"{x * 100:.1f}%"
    for c in ("Attack events", "Suppress events"):
        if c in disp:
            fmt[c] = lambda x: "—" if pd.isna(x) else f"{x:.2f}"
    for c in zcols:
        if c in disp:
            fmt[c] = lambda x: "—" if pd.isna(x) else f"{x:.1f}"
    if "TOI" in disp:
        fmt["TOI"] = lambda x: "—" if pd.isna(x) else f"{x:,.0f}"
    if "GP" in disp:
        fmt["GP"] = lambda x: "—" if pd.isna(x) else f"{int(x):,}"

    _team_rank = (["NFI%", "Attack events", "Suppress events"] + zcols
                  + ["xG-QG%", "xG-QG-F%", "xG-QG-A%", "NFI-QG%", "NFI-QG-A%", "NFI-QG-S%"])
    _apply_ranks(disp, fmt, disp, _team_rank, lower_better={"Suppress events"})
    st.caption("Each metric shows its **(rank)** across playoff teams. "
               "Suppress events (shots against): lowest = #1.")
    _sort_hint()
    _show_df(disp.style.format(fmt, na_rep="—"), width="stretch", hide_index=True)
    st.caption(
        f"{len(disp)} teams · all playoffs (2022-2026 pooled) · sorted by NFI% "
        "(CNFI+MNFI share) descending · Zone Impact (OZI/DZI/NZI/TZI, 0–100 index "
        "where 50 = the average team) is TOI-weighted."
    )


TEAM_RAPM_COLS = ["NFI RAPM", "NFI RAPM-A", "NFI RAPM-S", "ITI", "ITI-A", "ITI-S",
                  "cG RAPM", "cG RAPM-A", "cG RAPM-S",
                  "xG RAPM%", "xG RAPM-A", "xG RAPM-S"]


@st.cache_data(show_spinner=False, ttl=3600)
def _team_xg_ctx_qg(key: str) -> pd.DataFrame:
    """Team RAPM-adjusted Quality Games: 5v5-TOI-weighted mean of its skaters' season
    rates, the same roll-up as the team xG-QG%."""
    g, c = load_per_player_game(), load_xg_ctx()
    if g.empty or c.empty:
        return pd.DataFrame()
    seasons = (POOLED_2YR_SEASONS if key == "pooled_2yr"
               else POOLED_SEASONS if key == "pooled" else [key])
    g = g.assign(season=g["season"].astype(str))
    g = g[g["season"].isin(seasons) & g["position"].isin(["F", "D"])]
    t = g.groupby(["team_abbrev", "season", "player_id"])["TOI_on_sec"].sum().reset_index()
    t = t.merge(c, on=["player_id", "season"], how="left")
    out = {}
    for d, k in XG_CTX_QG.items():
        v = t[f"{k}_count"] / t[f"{k}_qual_GP"].where(t[f"{k}_qual_GP"] > 0)
        w = t["TOI_on_sec"].where(v.notna(), 0.0)
        out[d] = (v.fillna(0) * w).groupby(t["team_abbrev"]).sum() / w.groupby(t["team_abbrev"]).sum()
    return pd.DataFrame(out).rename_axis("team").reset_index()


@st.cache_data(show_spinner=False, ttl=3600)
def _team_rapm_frame(key: str) -> pd.DataFrame:
    """Team-level RAPM / ITI = the roster's isolated on-ice impacts summed over
    the five skaters on the ice: 5 x the 5v5-TOI-weighted mean of each skater's
    pooled (2024-27) estimate, weighting by the minutes he played FOR THIS TEAM in
    the scope. Skaters without an estimate (no 5v5 time in 2024-27, e.g. rookies) count
    as 0 = league average — the same shrink-to-zero the ridge model applies."""
    g = load_per_player_game()
    rp = load_rapm_5v5()
    if g.empty or rp.empty:
        return pd.DataFrame()
    seasons = (POOLED_2YR_SEASONS if key == "pooled_2yr"
               else POOLED_SEASONS if key == "pooled" else [key])
    g = g[g["season"].astype(str).isin(seasons) & g["position"].isin(["F", "D"])]
    if g.empty:
        return pd.DataFrame()
    toi = (g.groupby(["team_abbrev", "player_id"])["TOI_on_sec"].sum()
           .rename("toi").reset_index())
    raws = [f"{r}{suf}" for _n, _a, _s, r in RAPM_FAMILIES for suf in ("", "_a", "_s")]
    toi = toi.merge(rp[["player_id"] + raws], on="player_id", how="left")
    toi[raws] = toi[raws].fillna(0.0)
    _xl = float(rp["xg_league_rate"].iloc[0])
    # Regulars rate a little above the average skater in the fit, which five-man sums
    # magnify. Centre the xG pair on the league's ice-time average so 50 = average team.
    for _c in ("xg_rapm_a", "xg_rapm_s"):
        toi[_c] -= np.average(toi[_c], weights=toi["toi"])
    disp = [c for _n, _a, _s, _r in RAPM_FAMILIES for c in (_n, _a, _s)]
    rows = []
    for t, d in toi.groupby("team_abbrev"):
        w = d["toi"].to_numpy(float)
        if w.sum() <= 0:
            continue
        row = {"team": t}
        for dc, rc in zip(disp, raws):
            row[dc] = 5.0 * float((w * d[rc].to_numpy(float)).sum() / w.sum())
        # xG RAPM% is a share, so it is rebuilt from the summed Attack / Suppress.
        _xa, _xs = row["xG RAPM-A"], row["xG RAPM-S"]
        row["xG RAPM%"] = 100.0 * (_xl + _xa) / (2 * _xl + _xa - _xs)
        rows.append(row)
    return pd.DataFrame(rows)


def render_teams() -> None:
    st.markdown(
        f"<h2 style='color:{PALETTE['text']}; margin-bottom:0.2rem;'>Teams</h2>",
        unsafe_allow_html=True,
    )
    season_label, game_type = render_scoped_filters("teams", show_situation=True)
    if _block_ref_only(season_label):
        return
    _set_dl_title(None)
    playoffs = game_type == "Playoffs"

    # Team drill-in: pick a team (dropdown OR a row-click in the table below) to
    # collapse the league view into that team's profile (mirrors the player /
    # goalie drill-in). The dropdown syncs into a non-widget key so a table
    # row-click can drive the same state.
    _all_teams = sorted(load_team_situation_onice().get("team", pd.Series(dtype=str)).unique())
    # A generation counter on the widget keys lets "Back" fully reset the picker
    # AND the table's row selection — otherwise the stale table selection
    # re-fires on the next run and instantly re-drills (the double-click bug).
    _gen = st.session_state.get("_team_gen", 0)

    def _sync_team_drill():
        v = st.session_state.get(f"teams_drill_pick_{_gen}")
        st.session_state["_team_drill"] = None if v in (None, "— League view —") else v

    # Blank-placeholder search box (first widget in the row), matching the
    # "Search a player" / "Find a goalie" convention — picking a team drills in.
    st.selectbox("Search a team", _all_teams, index=None, placeholder="",
                 key=f"teams_drill_pick_{_gen}", on_change=_sync_team_drill,
                 help="Pick a team to drill into its profile (or click a row below).")
    _drill = st.session_state.get("_team_drill")
    if _drill and _drill in _all_teams:
        if st.button("← Back to league view", key="team_back"):
            st.session_state["_team_drill"] = None
            st.session_state["_team_gen"] = _gen + 1   # fresh picker + table
            st.rerun()
        _render_team_profile(_drill, season_label, playoffs)
        return

    if playoffs:
        _render_teams_playoffs(season_label)
        return

    tl = load_team_level()
    if tl.empty:
        st.error("Team data not found (`NFI/output/team_level_all_metrics.csv`).")
        return
    qg = load_team_qg()
    key = SEASON_KEY.get(season_label, "pooled")
    is_pooled = key in ("pooled", "pooled_2yr")
    # "pooled_2yr" aggregates only 2024–2026; full pooled aggregates all four.
    pooled_seasons = POOLED_2YR_SEASONS if key == "pooled_2yr" else POOLED_SEASONS

    def _wmean(g: pd.DataFrame, col: str) -> float:
        w = g["total_team_TOI_min"].astype(float)
        v = pd.to_numeric(g[col], errors="coerce")
        m = v.notna() & (w > 0)
        return float(np.average(v[m], weights=w[m])) if m.any() else np.nan

    if is_pooled:
        sub = tl[tl["season"].isin(pooled_seasons)]
        agg = sub.groupby("team").agg(
            CNFI_FF=("CNFI_FF", "sum"), MNFI_FF=("MNFI_FF", "sum"),
            CNFI_FA=("CNFI_FA", "sum"), MNFI_FA=("MNFI_FA", "sum"),
            GP=("gp", "sum"),
        ).reset_index()
        agg["NFI%"] = _team_nfi_share(agg)
        team = agg[["team", "GP", "NFI%"]]
        if not qg.empty:
            q = qg[qg["season"].isin(pooled_seasons)]
            qrows = [{"team": t, "TOI": g["total_team_TOI_min"].sum(),
                      "xG-QG%": _wmean(g, "team_xG_QG_pct"),
                      "NFI-QG%": _wmean(g, "team_NFI_QG_pct")}
                     for t, g in q.groupby("team")]
            team = team.merge(pd.DataFrame(qrows), on="team", how="left")
    else:
        sk = SEASON_KEY[season_label]
        sub = tl[tl["season"] == sk].copy()
        sub["NFI%"] = _team_nfi_share(sub)
        team = sub[["team", "gp", "NFI%"]].rename(columns={"gp": "GP"})
        if not qg.empty:
            q = qg[qg["season"] == sk][
                ["team", "total_team_TOI_min", "team_xG_QG_pct", "team_NFI_QG_pct"]
            ].rename(columns={"total_team_TOI_min": "TOI",
                              "team_xG_QG_pct": "xG-QG%", "team_NFI_QG_pct": "NFI-QG%"})
            team = team.merge(q, on="team", how="left")

    if team.empty:
        st.info("No team data for this season.")
        return

    # Quality-Games For/Against at team level (TOI-weighted like xG-QG%/NFI-QG%).
    tfa = _team_qg_fa(key)
    if not tfa.empty:
        team = team.merge(tfa, on="team", how="left")

    # Attack / Suppress events — all seasons + pools (ratio-of-sums for pools).
    a = _team_attack_suppress(key)
    if not a.empty:
        team = team.merge(a, on="team", how="left")

    # Team Zone Impact (OZI/DZI/NZI/TZI, 0–100 index, 50 = average team). Single
    # seasons show their pooled window — no raw single-season team zone (2024-25
    # is hit-distorted). Headers carry the window suffix so the pool is unambiguous.
    zwin = _team_zone_window(key)
    _zbase = ["OZI", "DZI", "NZI", "TZI"]
    # Plain zone headers — no window/year suffix (the caption states the window).
    zcols = list(_zbase)
    tz = load_team_zone()
    if not tz.empty:
        tzw = (tz[tz["window"] == zwin][["team"] + _zbase]
               .rename(columns=dict(zip(_zbase, zcols))))
        team = team.merge(tzw, on="team", how="left")

    # Per-situation team suite — driven by the global Situation filter.
    tsit = _team_situation_metrics(key, _situation_toggle_state())
    if not tsit.empty:
        team = team.merge(tsit[["Team"] + TEAM_SIT_COLS].rename(columns={"Team": "team"}),
                          on="team", how="left")

    # Box Score (counting stats) + Special Teams (PP/PK suite) — official NHL
    # team totals; raw counts summed for pools, %s recomputed from the sums.
    tbox = _team_box_frame(key)
    if not tbox.empty:
        team = team.merge(tbox, on="team", how="left")

    # EDGE — reuse the SAME team aggregate that already backs the EDGE scatters
    # (games-weighted OZ%/DZ%, avg-of-maxes Top Speed, Bursts/60); no new build.
    tedge = _team_edge_frame(key)
    if not tedge.empty:
        team = team.merge(tedge.drop(columns=["logo"]).rename(columns={"Team": "team"}),
                          on="team", how="left")

    # Roster RAPM / ITI (team version of the player RAPM families).
    trapm = _team_rapm_frame(key)
    if not trapm.empty:
        team = team.merge(trapm, on="team", how="left")
    tctx = _team_xg_ctx_qg(key)
    if not tctx.empty:
        team = team.merge(tctx, on="team", how="left")

    _fa_disp = list(_TEAM_QG_FA.values())   # xG-QG-F%, xG-QG-A%, NFI-QG-A%, NFI-QG-S%
    for c in ["TOI", "xG-QG%", "NFI-QG%", "Attack events",
              "Suppress events"] + zcols + _fa_disp:
        if c not in team.columns:
            team[c] = np.nan

    team = team.rename(columns={"team": "Team"})
    team = team.sort_values("NFI%", ascending=False, na_position="last").reset_index(drop=True)
    cols = (["Team", "GP", "TOI", "NFI%", "Attack events", "Suppress events"]
            + zcols + ["xG-QG%", "xG-QG-F%", "xG-QG-A%", *XG_CTX_QG,
                       "NFI-QG%", "NFI-QG-A%", "NFI-QG-S%"]
            + [c for c in TEAM_SIT_COLS if c in team.columns]
            + [c for c in TEAM_EDGE_COLS if c in team.columns]
            + [c for c in (TEAM_BOX_COUNT_COLS + TEAM_ST_COLS) if c in team.columns]
            + [c for c in TEAM_RAPM_COLS if c in team.columns])
    disp = team[[c for c in cols if c in team.columns]].copy()
    # Drop the internal "Sit " prefix for display (plain metric names).
    disp = disp.rename(columns=_TEAM_SIT_DISP)

    # Metric-family filter pills (like the player side): tap a family to show its
    # columns. Identity columns (Team/GP/TOI) always show. Default = all families.
    _team_fams = {
        "Quality Games": ["xG-QG%", "xG-QG-F%", "xG-QG-A%", *XG_CTX_QG, "NFI-QG%",
                          "NFI-QG-A%", "NFI-QG-S%"],
        "xG": ["CF%", "xGF%", "xG RAPM%", "xG RAPM-A", "xG RAPM-S", "GF%", "CF/60", "CA/60", "xGF/60",
                            "xGA/60", "GF/60", "GA/60", "PDOxG", "Situation TOI"],
        "CCG": ["CCG", "CCG/60", "Rel-CCG", "Rel-CCG/60",
                "cG RAPM", "cG RAPM-A", "cG RAPM-S"],
        "Advanced Stats": ["PDO"],
        "Net Front Impact": ["NFI RAPM", "NFI RAPM-A", "NFI RAPM-S",
                             "NFI%", "Attack events", "Suppress events"],
        "Zone Impact": ["ITI", "ITI-A", "ITI-S"] + list(zcols),
        "EDGE": list(TEAM_EDGE_COLS),
        # Special teams folded into Box Score; Box Score kept last.
        "Box Score": list(TEAM_BOX_COUNT_COLS) + list(TEAM_ST_COLS),
    }
    # Default = Quality Games only (mirrors the player side); tap other families
    # on/off. Empty selection shows just the identity columns.
    st.session_state.setdefault("teams_display_seg", ["Quality Games"])
    _tsel = st.pills("**Display a Metric Family**", list(_team_fams),
                     selection_mode="multi", key="teams_display_seg",
                     help="Tap a family to show its columns; tap again to hide.") or []
    _keep = {"Team", "GP", "TOI"}
    for _f in _tsel:
        _keep.update(_team_fams[_f])
    disp = disp[[c for c in disp.columns if c in _keep]]

    fmt = {}
    for c in ("NFI%", "xG-QG%", "NFI-QG%", *XG_CTX_QG) + tuple(_fa_disp):
        if c in disp:
            fmt[c] = lambda x: "—" if pd.isna(x) else f"{x * 100:.1f}%"
    for c in ("Attack events", "Suppress events"):
        if c in disp:
            fmt[c] = lambda x: "—" if pd.isna(x) else f"{x:.2f}"
    for c in zcols:
        if c in disp:
            fmt[c] = lambda x: "—" if pd.isna(x) else f"{x:.1f}"
    if "TOI" in disp:
        fmt["TOI"] = lambda x: "—" if pd.isna(x) else f"{x:,.0f}"
    if "GP" in disp:
        fmt["GP"] = lambda x: "—" if pd.isna(x) else f"{int(x):,}"
    # Team Situation columns (now plain-named)
    for c in ("CF%", "xGF%", "GF%", "xG RAPM%"):
        if c in disp:
            fmt[c] = lambda x: "—" if pd.isna(x) else f"{x:.1f}%"
    for c in ("xGF/60", "xGA/60", "CF/60", "CA/60", "GF/60", "GA/60"):
        if c in disp:
            fmt[c] = lambda x: "—" if pd.isna(x) else f"{x:.2f}"
    if "CCG" in disp:
        fmt["CCG"] = lambda x: "—" if pd.isna(x) else f"{x:,.0f}"
    if "CCG/60" in disp:
        fmt["CCG/60"] = lambda x: "—" if pd.isna(x) else f"{x:.2f}"
    if "Rel-CCG" in disp:
        fmt["Rel-CCG"] = lambda x: "—" if pd.isna(x) else f"{x:+.1f}"
    if "Rel-CCG/60" in disp:
        fmt["Rel-CCG/60"] = lambda x: "—" if pd.isna(x) else f"{x:+.2f}"
    if "PDO" in disp:
        fmt["PDO"] = lambda x: "—" if pd.isna(x) else f"{x:.1f}"
    if "PDOxG" in disp:
        fmt["PDOxG"] = lambda x: "—" if pd.isna(x) else f"{x:+.1f}"
    if "Situation TOI" in disp:
        fmt["Situation TOI"] = lambda x: "—" if pd.isna(x) else f"{x:,.0f}"
    # Box Score counting stats + special-teams raw counts: integers.
    for c in TEAM_BOX_COUNT_COLS + ["PPGF", "PP Opp", "PPGA", "Times SH",
                                    "SHGF", "SHGA"]:
        if c in disp:
            fmt[c] = lambda x: "—" if pd.isna(x) else f"{x:,.0f}"
    # Special-teams percentages: one decimal + % sign.
    for c in ("PP%", "PK%", "PPG Share%", "SHGA Share%"):
        if c in disp:
            fmt[c] = lambda x: "—" if pd.isna(x) else f"{x:.1f}%"
    # EDGE: zone-time% (fractions → %), top speed (mph), bursts/60.
    for c in ("EDGE OZ%", "EDGE DZ%"):
        if c in disp:
            fmt[c] = lambda x: "—" if pd.isna(x) else f"{x*100:.1f}%"
    if "EDGE Top Speed" in disp:
        fmt["EDGE Top Speed"] = lambda x: "—" if pd.isna(x) else f"{x:.1f} mph"
    if "EDGE Bursts/60" in disp:
        fmt["EDGE Bursts/60"] = lambda x: "—" if pd.isna(x) else f"{x:.2f}"

    for c in ("NFI RAPM", "NFI RAPM-A", "NFI RAPM-S", "cG RAPM", "cG RAPM-A", "cG RAPM-S",
              "xG RAPM-A", "xG RAPM-S"):
        if c in disp:
            fmt[c] = lambda x: "—" if pd.isna(x) else f"{x:+.2f}"
    for c in ("ITI", "ITI-A", "ITI-S"):
        if c in disp:
            fmt[c] = lambda x: "—" if pd.isna(x) else f"{x:+.1f}"

    _sit_ranked = [_TEAM_SIT_DISP[c] for c in TEAM_SIT_COLS
                   if _TEAM_SIT_DISP[c] in disp.columns and c != "Sit TOI"]
    _team_rank = (["NFI%", "Attack events", "Suppress events"] + zcols
                  + ["xG-QG%", "NFI-QG%"] + [c for c in XG_CTX_QG if c in disp.columns]
                  + _sit_ranked
                  + [c for c in (TEAM_BOX_COUNT_COLS + TEAM_ST_COLS + TEAM_EDGE_COLS)
                     if c in disp.columns]
                  + [c for c in TEAM_RAPM_COLS if c in disp.columns])
    # against-rates rank lowest-first (fewer allowed = better). For the box/ST
    # suite: giveaways, PP goals allowed, times shorthanded, SH goals allowed,
    # and the SH-against share are all "less = better". EDGE DZ%: less D-zone
    # time = better tilt, so lowest = #1.
    _team_lower = {"Suppress events", "CA/60", "xGA/60", "GA/60",
                   "GV", "PPGA", "Times SH", "SHGA", "SHGA Share%", "EDGE DZ%"}
    _apply_ranks(disp, fmt, disp, _team_rank, lower_better=_team_lower)
    st.caption("Each metric shows its **(rank)** across all 32 teams. "
               "Against-rates rank lowest = #1 (Suppress events, CA/60 / xGA/60 / "
               "GA/60, GV, PPGA, Times SH, SHGA, SHGA Share%). PP%/PK% higher = #1.")
    _sort_hint()
    st.caption("**Click a team's row** to drill into it.")
    _tev = _show_df(disp.style.format(fmt, na_rep="—"), width="stretch",
                    hide_index=True, on_select="rerun", selection_mode="single-row",
                    key=f"teams_tbl_sel_{_gen}")
    _trows = getattr(getattr(_tev, "selection", None), "rows", None)
    if _trows:
        _clicked = disp.iloc[_trows[0]]["Team"]
        if pd.notna(_clicked):
            st.session_state["_team_drill"] = str(_clicked)
            st.rerun()

    zwin_label = {"4y_pool": "4-year pool (2022-26)",
                  "2y_2426": "2-year pool (2024-26)"}.get(zwin, f"the {zwin} season")
    _zextra = ("" if zwin in ("4y_pool", "2y_2426")
               else " (single-season team zone, with the 2024-25 hit-zoneCode "
                    "artifact corrected)")
    cap = (f"{len(disp)} teams · {season_label} · sorted by NFI% (CNFI+MNFI share) "
           f"descending · Zone Impact (OZI/DZI/NZI/TZI, 0–100 index where 50 = the "
           f"average team) is TOI-weighted, shown for {zwin_label}{_zextra}.")
    if set(_tsel) & {"Net Front Impact", "Zone Impact", "CCG", "xG"}:
        cap += (" · **NFI RAPM / ITI / cG RAPM / xG RAPM (team)** = the roster's pooled 2024-27 "
                "player estimates summed over the 5 skaters on the ice (5 × the "
                "5v5-TOI-weighted mean, using each skater's minutes for this team in "
                "the selected season(s)); skaters without an estimate count as league "
                "average (0). **xG RAPM%** turns the summed Attack and Suppress into a share, "
                "and all three xG RAPM columns are centred so an average team is 50 / 0.")
    st.caption(cap)

    # League scatter landscape (includes the TZI vs xG% team scatter, above EDGE).
    _render_team_landscape(key, season_label, team)


_TEAM_TREND_COLS = ["xGF%", "GF%", "CF%", "xGF/60", "xGA/60", "GF/60", "GA/60", "PDO"]


def _team_trend(team: str, bucket_label: str, playoffs: bool = False) -> pd.DataFrame:
    """Per-season metrics for ONE team from team_situation_onice, for the current
    Situation bucket. Ratio-of-sums within each season. Newest season last."""
    df = load_team_situation_onice()
    if df.empty:
        return pd.DataFrame()
    df = df[(df["team"] == team)
            & (df["game_type"] == ("playoff" if playoffs else "regular"))]
    mats = SITUATION_BUCKETS.get(bucket_label, ["5v5"])
    if mats is not None:
        df = df[df["situation"].isin(mats)]
    if df.empty:
        return pd.DataFrame()
    g = df.groupby("season")[_TEAM_SIT_COUNTS].sum().reset_index()
    toi, ok = g["toi_min"], g["toi_min"] > 0
    p60 = lambda c: np.where(ok, g[c] / toi * 60.0, np.nan)
    shr = lambda f, a: np.where(g[f] + g[a] > 0, g[f] / (g[f] + g[a]) * 100.0, np.nan)
    out = pd.DataFrame({"season": g["season"].astype(int)})
    out["Season"] = out["season"].map(lambda s: SEASON_DISPLAY.get(str(s), str(s)))
    out["xGF%"], out["CF%"], out["GF%"] = shr("xGF", "xGA"), shr("CF", "CA"), shr("GF", "GA")
    out["xGF/60"], out["xGA/60"] = p60("xGF"), p60("xGA")
    out["GF/60"], out["GA/60"] = p60("GF"), p60("GA")
    sh = np.where(g["FF"] > 0, g["GF"] / g["FF"] * 100.0, np.nan)
    sv = np.where(g["FA"] > 0, (1 - g["GA"] / g["FA"]) * 100.0, np.nan)
    out["PDO"] = sh + sv
    # NFI% per season (Net Front Impact family) from team_level.
    tl = load_team_level()
    if not tl.empty:
        s = tl[tl["team"] == team].copy()
        if not s.empty and {"CNFI_FF", "MNFI_FF", "CNFI_FA", "MNFI_FA"}.issubset(s.columns):
            s["NFI%"] = _team_nfi_share(s) * 100.0
            out = out.merge(s[["season", "NFI%"]].assign(season=s["season"].astype(int)),
                            on="season", how="left")
    # xG-QG% / NFI-QG% per season (Quality Games family) from team_qg.
    q = load_team_qg()
    if not q.empty:
        qc = q[q["team"] == team][["season", "team_xG_QG_pct", "team_NFI_QG_pct"]].copy()
        qc = qc.rename(columns={"team_xG_QG_pct": "xG-QG%", "team_NFI_QG_pct": "NFI-QG%"})
        qc["season"] = qc["season"].astype(int)
        for c in ("xG-QG%", "NFI-QG%"):
            qc[c] = pd.to_numeric(qc[c], errors="coerce") * 100.0
        out = out.merge(qc, on="season", how="left")
    # QG For/Against splits per season (for the current-year QG bar).
    fa = load_qg_fa_team()
    if not fa.empty:
        _faren = {"team_xG_QG_F_pct": "xG-QG-F%", "team_xG_QG_A_pct": "xG-QG-A%",
                  "team_NFI_QG_F_pct": "NFI-QG-F%", "team_NFI_QG_A_pct": "NFI-QG-A%"}
        fc = fa[fa["team_abbrev"] == team][["season"] + list(_faren)].copy()
        fc = fc.rename(columns=_faren)
        fc["season"] = fc["season"].astype(int)
        for c in _faren.values():
            fc[c] = pd.to_numeric(fc[c], errors="coerce") * 100.0
        out = out.merge(fc, on="season", how="left")
    # Zone Impact per season (single-season team-zone windows now exist).
    tz = load_team_zone()
    if not tz.empty:
        _inv = {v: k for k, v in SEASON_DISPLAY.items()}   # "2024-25" -> "20242025"
        zt = tz[(tz["team"] == team) & (tz["window"].isin(_inv))].copy()
        if not zt.empty:
            zt["season"] = zt["window"].map(lambda w: int(_inv[w]))
            out = out.merge(zt[["season", "OZI", "DZI", "NZI", "TZI"]],
                            on="season", how="left")
    # Per-season team EDGE (same aggregation the EDGE table/scatters use, one
    # season at a time) so the drill-in can trend it year over year. OZ%/DZ% are
    # fractions from _team_edge_frame → ×100 for readable percentages.
    _erows = []
    for _s in out["season"]:
        ef = _team_edge_frame(str(int(_s)))
        if ef.empty:
            continue
        er = ef[ef["Team"] == team]
        if not len(er):
            continue
        e0 = er.iloc[0]
        _erows.append({"season": int(_s),
                       "EDGE OZ%": e0.get("EDGE OZ%", np.nan) * 100,
                       "EDGE DZ%": e0.get("EDGE DZ%", np.nan) * 100,
                       "EDGE Top Speed": e0.get("EDGE Top Speed", np.nan),
                       "EDGE Bursts/60": e0.get("EDGE Bursts/60", np.nan)})
    if _erows:
        out = out.merge(pd.DataFrame(_erows), on="season", how="left")
    return out.sort_values("season").reset_index(drop=True)


def _render_team_profile(team: str, season_label: str, playoffs: bool) -> None:
    """Per-team drill-in mirroring the player/goalie profiles: a per-season trend
    table and a 3-way view — current-year metrics / year-over-year charts / shot
    map (the team shot chart folded in here, not a separate section)."""
    import altair as alt
    sit = _situation_toggle_state()
    trend = _team_trend(team, sit, playoffs=playoffs)
    _logo = NHL_LOGO.format(team)
    st.markdown(
        f"<div style='display:flex; align-items:center; gap:0.5rem; margin:0.2rem 0;'>"
        f"<img src='{_logo}' height='34'/>"
        f"<span style='font-size:1.4rem; font-weight:700; color:{PALETTE['text']};'>"
        f"{team}</span></div>", unsafe_allow_html=True)
    if trend.empty:
        st.info("No per-season data for this team in the current scope.")
        return
    _sc_txt = "" if sit == "5v5" else f" · {sit}"
    # Metric-family pills FIRST, then the View toggles BELOW them (mirrors the
    # player side). The pills reorder the year-over-year charts (selected family
    # floats to top); the current-year bars always show regardless.
    _fams = {"xG": ["xGF%", "CF%", "GF%", "xGF/60", "xGA/60",
                    "GF/60", "GA/60", "PDO"],
             "Net Front Impact": ["NFI%"],
             "Quality Games": ["xG-QG%", "NFI-QG%"],
             "Zone Impact": ["OZI", "DZI", "NZI", "TZI"],
             "EDGE": ["EDGE OZ%", "EDGE DZ%", "EDGE Top Speed", "EDGE Bursts/60"]}
    st.session_state.setdefault(f"team_prof_fam_{team}", ["Quality Games"])
    _fsel = st.pills("**Display a Metric Family**", list(_fams),
                     selection_mode="multi",
                     key=f"team_prof_fam_{team}") or []
    _on = lambda fam: fam in _fsel

    view = st.radio("View", ["Show current year data", "Year over year", "Shot map",
                             "Goal Anatomy"],
                    horizontal=True, key=f"team_view_{team}", label_visibility="collapsed")

    if view == "Goal Anatomy":
        _render_team_goal_anatomy(team, playoffs)
        return

    if view == "Shot map":
        _render_shot_chart("team", team, team, team, season_label, playoffs=playoffs)
        return

    _seasons_order = list(trend["Season"])

    def _team_roster_scatters():
        """This team's roster scatter charts — the same set the player drill-in
        shows for a player's team (shown in both current-year and YoY views,
        like the player side)."""
        _render_team_scatters(season_label, same_pos=False, cohort="all skaters",
                              highlight_name=None, team=team)

    def _tchart(title, cols, ydomain=None):
        """Year-over-year line chart, same style/legend as the player side
        (stroke legend symbols, tightened y)."""
        ys = [c for c in cols if c in trend.columns and trend[c].notna().any()]
        if not ys:
            return
        st.caption(title)
        long = (trend[["Season"] + ys].melt("Season", var_name="Metric",
                value_name="value").dropna(subset=["value"]))
        _ysc = alt.Scale(domain=ydomain or _tight_domain(long["value"]))
        ch = alt.Chart(long).mark_line(point=True, strokeWidth=2.5).encode(
            x=alt.X("Season:N", title=None, sort=_seasons_order),
            y=alt.Y("value:Q", title=None, scale=_ysc),
            color=alt.Color("Metric:N", sort=ys, legend=alt.Legend(
                orient="bottom", title=None, symbolType="stroke", symbolStrokeWidth=2.5)),
            tooltip=["Season:N", "Metric:N", alt.Tooltip("value:Q", format=".2f")]
            ).properties(height=300)
        _show_chart(ch, dl_name=f"team-{team}-{title.split(' (')[0]}".replace(" ", "-"))

    if view == "Year over year":
        st.caption(f"Year over year{_sc_txt}")
        # Like the player side: ALL line charts show regardless of which family
        # pills are selected — the selected family just floats to the top.
        # One chart per metric group (like the player side — each on its own
        # scale, not crammed together), selected family floats to the top.
        _yoy = [
            ("Quality Games", lambda: _tchart("Quality Games % (xG-QG%, NFI-QG%)",
                    ["xG-QG%", "NFI-QG%"])),
            ("Quality Games", lambda: _tchart(
                    "xG Quality Games For/Against % (xG-QG-F%, xG-QG-A%)",
                    ["xG-QG-F%", "xG-QG-A%"])),
            ("Quality Games", lambda: _tchart(
                    "NFI Quality Games For/Against % (NFI-QG-F%, NFI-QG-A%)",
                    ["NFI-QG-F%", "NFI-QG-A%"])),
            ("xG", lambda: _tchart("On-ice xG per 60 (xGF/60, xGA/60)",
                    ["xGF/60", "xGA/60"])),
            ("xG", lambda: _tchart("On-ice goals per 60 (GF/60, GA/60)",
                    ["GF/60", "GA/60"])),
            ("xG", lambda: _tchart("On-ice shares (xGF%, CF%, GF%)",
                    ["xGF%", "CF%", "GF%"])),
            ("xG", lambda: _tchart("PDO — luck (100 = neutral)", ["PDO"])),
            ("Net Front Impact", lambda: _tchart("NFI% — net-front danger share",
                    ["NFI%"])),
            ("Zone Impact", lambda: _tchart(
                    "Zone Impact 0–100 (OZI, DZI, NZI, TZI) — 50 = average",
                    ["OZI", "DZI", "NZI", "TZI"], ydomain=[40, 60])),
            ("EDGE", lambda: _tchart("EDGE Zone-Time % (OZ, DZ)",
                    ["EDGE OZ%", "EDGE DZ%"])),
            ("EDGE", lambda: _tchart("EDGE Top Speed (mph)", ["EDGE Top Speed"])),
            ("EDGE", lambda: _tchart("EDGE Speed Bursts per 60", ["EDGE Bursts/60"])),
        ]
        for _fam, _fn in sorted(_yoy, key=lambda it: it[0] not in _fsel):
            _fn()
        _team_roster_scatters()
        return

    # current-year data: bar charts for the selected season (matches the player
    # side, where the per-season table sits ON TOP and clicking a row moves the
    # bars). Render the history table first so its row-click is known before the
    # bars draw.
    st.caption("Per-season history — click a season to move the bars:")
    _hfmt = {c: (lambda x: "—" if pd.isna(x) else f"{x:.1f}%") for c in ("xGF%", "CF%", "GF%")}
    for c in ("xGF/60", "xGA/60", "GF/60", "GA/60", "PDO"):
        _hfmt[c] = lambda x: "—" if pd.isna(x) else f"{x:.2f}"
    _hev = _show_df(trend[["Season"] + _TEAM_TREND_COLS].style.format(_hfmt, na_rep="—"),
                    width="stretch", hide_index=True, on_select="rerun",
                    selection_mode="single-row", key=f"team_hist_{team}")
    _hsel = getattr(getattr(_hev, "selection", None), "rows", None)

    # Which season drives the bars: a clicked history row wins; else the global
    # Season filter (SEASON_KEY returns a code STRING "20242025" but trend.season
    # is int — cast, or the match silently fails and shows the wrong year); else
    # the latest season.
    row = pd.DataFrame()
    if _hsel and 0 <= _hsel[0] < len(trend):
        row = trend.iloc[[_hsel[0]]]
    if row.empty:
        _sk = SEASON_KEY.get(season_label)
        if _sk and str(_sk).isdigit():
            row = trend[trend["season"] == int(_sk)]
    if row.empty:
        row = trend.iloc[[-1]]
    r = row.iloc[0]
    st.caption(f"{r['Season']}{_sc_txt}")

    def _pctvals(cols):
        return {c: (float(r[c]) if pd.notna(r.get(c)) else np.nan) for c in cols}

    # Current-year bars mirror the player profile EXACTLY: a Quality-Games bar
    # (Overall + For/Against, xG orange / NFI blue) and a Zone Impact bar, both
    # on the diverging vs-50 scale. Shares, rates, PDO and NFI% live in the
    # year-over-year line charts (as on the player side), not as current-year
    # bars — so there are no plain-coloured rate bars here.
    _qg_bar_chart(_pctvals(["xG-QG%", "xG-QG-F%", "xG-QG-A%",
                            "NFI-QG%", "NFI-QG-F%", "NFI-QG-A%"]), r["Season"],
                  caption="**Quality Games %** vs the **50% baseline** "
                          "(Overall + For/Against; xG orange, NFI blue).",
                  dl_prefix=f"team-{team}-QG", title="Quality Games %")
    _qg_bar_chart(_pctvals(["OZI", "DZI", "NZI", "TZI"]), r["Season"],
                  caption="**Zone Impact** index vs **50** (league-average team).",
                  dl_prefix=f"team-{team}-Zone", ydomain=_PROFILE_BAR_YDOM,
                  title="Zone Impact Index")
    _team_roster_scatters()


def _render_team_landscape(scope_key: str, season_label: str,
                           team_tbl: pd.DataFrame = None) -> None:
    """The Teams-tab league scatter landscape — every team drawn as its logo.
    Renders the same metric scatters the player leaderboard shows (PDOxG / xG-QG%
    / NFI-QG% / PDO / xG% / NFI%), plus a couple of team-specific quadrant views,
    following the Situation filter. Axes oriented so 'better' is up/right."""
    sit = _situation_toggle_state()
    f = _team_landscape_frame(scope_key, sit, playoffs=False)
    if f.empty:
        return
    # Bring in NFI% / xG-QG% / NFI-QG% from the already-assembled team table
    # (fractions 0-1 there → scale to % to match the scatter axes).
    if team_tbl is not None and not team_tbl.empty:
        _cols = [c for c in ("Team", "NFI%", "xG-QG%", "NFI-QG%", "TZI", "ITI",
                             "xG RAPM%", "xG RAPM-A", "xG RAPM-S", "xG RAPM-QG%") if c in team_tbl.columns]
        _t = team_tbl[_cols].copy()
        for c in ("NFI%", "xG-QG%", "NFI-QG%", "xG RAPM-QG%"):   # TZI is already a 0-100 index — no ×100
            if c in _t.columns:
                _t[c] = pd.to_numeric(_t[c], errors="coerce") * 100.0
        f = f.merge(_t, on="Team", how="left")
    _sc_txt = "" if sit == "5v5" else f" · {sit}"
    st.markdown(
        f"<h3 style='margin:0.8rem 0 0.2rem; color:{PALETTE['text']};'>"
        f"League Landscape — {season_label}{_sc_txt}</h3>", unsafe_allow_html=True)
    st.caption("Each team is its logo. The same scatter set as the player "
               "leaderboard, at team level. Follows the Situation filter above.")

    def _sc(x, y, xt, yt, dl, cap, **kw):
        if {x, y}.issubset(f.columns) and f[[x, y]].notna().any().all():
            _team_logo_scatter(f, x, y, xt, yt, dl, cap, **kw)

    _tn = (f" **xG RAPM%** = the roster's pooled {RAPM_WINDOW} xG RAPM, 5v5 (50 = average); "
           "it does not follow the Situation filter.")

    # The player-leaderboard scatter pairings, team level (one per full-width row),
    # each xG one followed by its RAPM twin:
    _sc("xG%", "PDOxG", "xG% (share)", "PDOxG (luck net of shot quality)",
        "team-pdoxg-xg", "**PDOxG vs xG%** — descriptive, not a ranking.")
    _sc("xG RAPM%", "PDOxG", "xG RAPM% (roster)", "PDOxG (luck net of shot quality)",
        "team-pdoxg-xgrapm", "**PDOxG vs xG RAPM%**." + _tn)
    _sc("NFI%", "PDOxG", "NFI% (net-front share)", "PDOxG",
        "team-pdoxg-nfi", "**PDOxG vs NFI%**.")
    _sc("NFI-QG%", "xG-QG%", "NFI-QG%", "xG-QG%",
        "team-xgqg-nfiqg", "**xG-QG% vs NFI-QG%** — quality-game consistency, two bases.")
    _sc("NFI-QG%", "xG RAPM-QG%", "NFI-QG%", "xG RAPM-QG%",
        "team-xgrapmqg-nfiqg", "**xG RAPM-QG% vs NFI-QG%**." + _RAPM_ADJ_NOTE)
    _sc("xG%", "PDO", "xG% (share)", "PDO (luck)",
        "team-pdo-xg", "**PDO vs xG%**.")
    _sc("xG RAPM%", "PDO", "xG RAPM% (roster)", "PDO (luck)",
        "team-pdo-xgrapm", "**PDO vs xG RAPM%**." + _tn)
    _sc("NFI%", "PDO", "NFI% (net-front share)", "PDO (luck)",
        "team-pdo-nfi", "**PDO vs NFI%**.")
    _sc("xG%", "NFI%", "xG% (share)", "NFI% (net-front share)",
        "team-nfi-xg", "**NFI% vs xG%** — net-front vs all-shot danger share.")
    _sc("xG RAPM%", "NFI%", "xG RAPM% (roster)", "NFI% (net-front share)",
        "team-nfi-xgrapm", "**NFI% vs xG RAPM%**." + _tn)
    # Two team-specific quadrant views (no clean player analog):
    _sc("xGF/60", "xGA/60", "xGF/60 (more offense →)", "xGA/60 (fewer against ↑)",
        "team-off-def", "**Offense vs Defense** — top-right = strong both ways "
        "(xGA axis reversed).", invert_y=True)
    _sc("xG RAPM-A", "xG RAPM-S", "xG RAPM-A (more offense →)", "xG RAPM-S (better defense ↑)",
        "team-off-def-rapm", "**Offense vs Defense, xG RAPM** — top-right = strong both "
        "ways (both axes: + = better)." + _tn)
    _sc("OZI", "DZI", "OZI (offensive push)", "DZI (defensive strength)",
        "team-zone-tilt", "**Zone tilt** — where the team lives on the ice "
        "(0-100 index, 50 = average).")
    _sc("xG%", "ITI", "xG% (share)", "ITI (Ice Tilt Impact, roster sum)",
        "team-iti-xg", "**ITI vs xG%** — the roster's summed effect on 5v5 "
        "offensive-zone time (3-season-pooled RAPM) against team xG share.")
    _sc("xG RAPM%", "ITI", "xG RAPM% (roster)", "ITI (Ice Tilt Impact, roster sum)",
        "team-iti-xgrapm", "**ITI vs xG RAPM%**." + _tn)

    # EDGE scatters (team roll-up of the player EDGE tracking) — merge in.
    edge = _team_edge_frame(scope_key)
    if not edge.empty:
        f2 = f.merge(edge.drop(columns=["logo"]), on="Team", how="left")

        def _sce(x, y, xt, yt, dl, cap, **kw):
            if {x, y}.issubset(f2.columns) and f2[[x, y]].notna().any().all():
                _team_logo_scatter(f2, x, y, xt, yt, dl, cap, **kw)

        _sce("EDGE OZ%", "EDGE DZ%", "EDGE OZ-time %", "EDGE DZ-time %",
             "team-edge-zone", "**EDGE zone time** — games-weighted share of "
             "time in each zone (NHL tracking).")
        _sce("EDGE Top Speed", "EDGE Bursts/60", "Top speed (avg of skaters' maxes, mph)",
             "Speed bursts 20+ / 60", "team-edge-speed",
             "**EDGE skating** — team top speed (average of players' max speeds) "
             "vs 20+mph bursts per 60.")

    # Team goaltending scatters (4-season pooled) — impact vs consistency, the
    # team roll-up of the three goalie-tab plots. One per full-width row.
    gf = _team_goalie_frame(scope_key)
    if not gf.empty:
        st.markdown(
            f"<h3 style='margin:0.8rem 0 0.2rem; color:{PALETTE['text']};'>"
            f"Team Goaltending — {season_label}</h3>", unsafe_allow_html=True)
        st.caption("Each team's goaltending rolled up (impact → x, consistency → y), "
                   "following the season filter.")
        _team_logo_scatter(gf, "NFI-GSAx/60", "QNFG%", "NFI-GSAx/60",
                           "QNFG%", "team-g-nfigsax", "**Net-front:** impact vs quality-game rate.")
        _team_logo_scatter(gf, "GSAx/60", "QG%", "GSAx/60", "QG%",
                           "team-g-gsax", "**All-shot:** GSAx/60 vs quality-game rate.")
        _team_logo_scatter(gf, "NFI SV%", "sQS%", "NFI SV%", "sQS%",
                           "team-g-sv", "**Save% vs starter-quality** consistency.")


# ---------------------------------------------------------------------------
# Goalies tab — NFI-GSAx + QNFG% + QG (union of qualified cohorts)
# ---------------------------------------------------------------------------
GOALIE_SEASON_INT = {"2026-27": 20262027, "2025-26": 20252026, "2024-25": 20242025,
                     "2023-24": 20232024, "2022-23": 20222023}
_QC = REPO_ROOT / "NFI" / "goalie_consistency" / "output"


@st.cache_data(show_spinner=False, ttl=3600)
def load_qnfs_pooled() -> pd.DataFrame:
    fp = _QC / "qnfs_2022-2026.csv"
    return pd.read_csv(fp) if fp.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False, ttl=3600)
def load_qnfs_by_season() -> pd.DataFrame:
    fp = _QC / "qnfs_per_season_2022-2026.csv"
    if not fp.exists():
        return pd.DataFrame()
    df = pd.read_csv(fp)
    df["season"] = df["season"].astype(int)
    return df


@st.cache_data(show_spinner=False, ttl=3600)
def load_qs_pooled() -> pd.DataFrame:
    fp = _QC / "qs_gsax_2022-2026.csv"
    return pd.read_csv(fp) if fp.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False, ttl=3600)
def load_qs_by_season() -> pd.DataFrame:
    fp = _QC / "qs_gsax_per_season_2022-2026.csv"
    if not fp.exists():
        return pd.DataFrame()
    df = pd.read_csv(fp)
    df["season"] = df["season"].astype(int)
    return df


# sQS% — tiered save%-based Quality Games. Always ALL SITUATIONS: save% is
# quoted all-situations everywhere else in hockey, and a goalie's job on the PK
# is part of the job. The 5v5-only build ("" suffix) still exists on disk but
# the app no longer surfaces it, so there's no shot-scope toggle to set — one
# less control on the Goalies tab. (Files: compute_qg_tiered.py.)
QG_SCOPE = "_allsit"
QG_SCOPE_LABEL = "all situations"


def _qg_toggle_state() -> tuple[bool, str, str]:
    """sQS% scope/tier, kept as a function so the drill-in and Trade Analyzer
    keep one shared source of truth. Returns (qg_starter, qg_scope_suffix,
    qg_label)."""
    return True, QG_SCOPE, "sQS%"


@st.cache_data(show_spinner=False, ttl=3600)
def load_qg_tiered_pooled(scope_suffix: str) -> pd.DataFrame:
    fp = _QC / f"qg_savepct_2022-2026{scope_suffix}.csv"
    return pd.read_csv(fp) if fp.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False, ttl=3600)
def load_qg_tiered_by_season(scope_suffix: str) -> pd.DataFrame:
    fp = _QC / f"qg_savepct_per_season_2022-2026{scope_suffix}.csv"
    if not fp.exists():
        return pd.DataFrame()
    df = pd.read_csv(fp)
    df["season"] = df["season"].astype(int)
    return df


@st.cache_data(show_spinner=False, ttl=3600)
def load_qg_starter_baseline(scope_suffix: str) -> dict:
    """{season_str: starter-tier baseline save% (0-100)} for the sQS% bar."""
    fp = _QC / f"qg_tier_baselines_by_season{scope_suffix}.csv"
    if not fp.exists():
        return {}
    df = pd.read_csv(fp)
    df = df[df["tier"] == "starter"]
    return {str(s): float(v) for s, v in zip(df["season"], df["baseline_save_pct"])}


@st.cache_data(show_spinner=False, ttl=3600)
def load_sqs_league_avg(scope_suffix: str) -> dict:
    """{season_str: GP-weighted league-average sQS% (QG_pct_s, 0-100)} — the
    real "average goalie" line for the sQS% consistency bar. sQS% is graded
    against the high STARTER-tier save% bar, so the league averages ~51-53%
    (NOT 50%): a hardcoded 50 line understates the bar and makes an average
    goalie read as above-average. Volume-weighted by GP to mirror how NFI SV%'s
    league-average-save% baseline is shots-weighted."""
    df = load_qg_tiered_by_season(scope_suffix)
    if df.empty or "QG_pct_s" not in df.columns:
        return {}
    d = df.copy()
    d["season"] = d["season"].astype(str)
    out = {}
    for s, g in d.groupby("season"):
        v = pd.to_numeric(g["QG_pct_s"], errors="coerce")
        w = pd.to_numeric(g.get("GP"), errors="coerce")
        m = v.notna() & (w > 0)
        if m.any():
            out[str(s)] = float(np.average(v[m], weights=w[m]))
    return out


@st.cache_data(show_spinner=False, ttl=3600)
def load_goalie_nfi_playoffs() -> pd.DataFrame:
    fp = REPO_ROOT / "NFI" / "output" / "goalie_nfi_gsax_by_season_playoffs.csv"
    if not fp.exists():
        return pd.DataFrame()
    df = pd.read_csv(fp)
    df["season"] = df["season"].astype(str)
    return df[df["season"] == PLAYOFF_SCOPE].copy()


@st.cache_data(show_spinner=False, ttl=3600)
def load_qnfs_playoffs() -> pd.DataFrame:
    fp = _QC / "qnfs_per_season_playoffs.csv"
    if not fp.exists():
        return pd.DataFrame()
    df = pd.read_csv(fp)
    df["season"] = df["season"].astype(str)
    return df[df["season"] == PLAYOFF_SCOPE].copy()


@st.cache_data(show_spinner=False, ttl=3600)
def load_qs_playoffs() -> pd.DataFrame:
    fp = _QC / "qs_gsax_per_season_playoffs.csv"
    if not fp.exists():
        return pd.DataFrame()
    df = pd.read_csv(fp)
    df["season"] = df["season"].astype(str)
    return df[df["season"] == PLAYOFF_SCOPE].copy()


@st.cache_data(show_spinner=False, ttl=3600)
def load_qg_tiered_playoffs(scope_suffix: str) -> pd.DataFrame:
    """Pooled all_playoffs sQS% — each playoff game judged against ITS
    season's regular-season starter/backup baseline (see
    compute_qg_tiered_playoffs.py); no fresh playoff-only tier split."""
    fp = _QC / f"qg_savepct_playoffs{scope_suffix}.csv"
    if not fp.exists():
        return pd.DataFrame()
    df = pd.read_csv(fp)
    df["season"] = df["season"].astype(str)
    return df[df["season"] == PLAYOFF_SCOPE].copy()


def _goalie_trend(gid: int, qg_scope_suffix: str = "", qg_starter: bool = True) -> pd.DataFrame:
    """Per-season (2022-23..2026-27, live season included) NFI-GSAx/60, NFI SV%, QNFG%, QG%, and
    sQS% (per the shared toggle) for one goalie_id, outer-merged on
    season. Season normalized to INT before merging (all loaders cast to int)
    to avoid silent empty merges. The NFI-GSAx file includes a 2021-22 row;
    it's dropped here. The save%-based column is labeled "sQS%" (starter-tier
    baseline; the backup tier was retired)."""
    gid = int(gid)
    seasons_int = [20222023, 20232024, 20242025, 20252026, 20262027]
    qg_col = "QG_pct_s"
    qg_label = "sQS%"
    parts = []
    n = load_goalie_nfi_by_season()
    if not n.empty:
        _ncols = [c for c in ("GSAx_per60", "NFI_save_pct", "GSAx") if c in n.columns]
        parts.append(n[n["goalie_id"] == gid][["season"] + _ncols]
                     .rename(columns={"GSAx_per60": "NFI-GSAx/60", "NFI_save_pct": "NFI SV%",
                                      "GSAx": "NFI-GSAx"}))
    q = load_qnfs_by_season()
    if not q.empty:
        parts.append(q[q["goalie_id"] == gid][["season", "QNFS_pct"]]
                     .rename(columns={"QNFS_pct": "QNFG%"}))
    s = load_qs_by_season()
    if not s.empty:
        _scols = [c for c in ("QS_GSAx_pct", "GSAx_total", "GSAx_ON_total") if c in s.columns]
        parts.append(s[s["goalie_id"] == gid][["season"] + _scols]
                     .rename(columns={"QS_GSAx_pct": "QG%", "GSAx_total": "GSAx",
                                      "GSAx_ON_total": "GSAx-ON"}))
    t = load_qg_tiered_by_season(qg_scope_suffix)
    if not t.empty and qg_col in t.columns:
        parts.append(t[t["goalie_id"] == gid][["season", qg_col]]
                     .rename(columns={qg_col: qg_label}))
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.DataFrame()
    base = None
    for p in parts:
        p = p.copy()
        p["season"] = p["season"].astype(int)
        base = p if base is None else base.merge(p, on="season", how="outer")
    base = base[base["season"].isin(seasons_int)].copy()
    base["Season"] = (base["season"].astype(str).map(SEASON_DISPLAY)
                      .fillna(base["season"].astype(str)))
    # Games played per season (prefer NFI 'games', fall back to QNFG/QS/QG 'GP').
    _gp = {}
    for _df, _c in ((n, "games"), (q, "GP"), (s, "GP"), (t, "GP")):
        if _df.empty or _c not in _df.columns:
            continue
        for _, _rr in _df[_df["goalie_id"] == gid].iterrows():
            _s = int(_rr["season"])
            if _s not in _gp and pd.notna(_rr[_c]):
                _gp[_s] = int(_rr[_c])
    base["GP"] = base["season"].map(_gp)
    # All-shot GSAx per 60 ≈ cumulative all-shot GSAx / GP (goalies play ~full
    # games, so per-game ≈ per-60). NFI-GSAx/60 already comes as a true per-60.
    if "GSAx" in base.columns:
        _gpn = pd.to_numeric(base["GP"], errors="coerce")
        base["GSAx/60"] = np.where(_gpn > 0, base["GSAx"] / _gpn, np.nan)
    if "GSAx-ON" in base.columns:
        _gpn = pd.to_numeric(base["GP"], errors="coerce")
        base["GSAx-ON/60"] = np.where(_gpn > 0, base["GSAx-ON"] / _gpn, np.nan)
    return base.sort_values("season").reset_index(drop=True)


def _goalie_season_ranks(gid: int, qg_scope_suffix: str = "", qg_starter: bool = True) -> dict:
    """Per-season LEAGUE rank of each metric among the QUALIFIED goalies that
    season (#1 = best) — the same cohort the leaderboard ranks over, so the drill-in
    rank matches the list. A goalie below the metric's qualifying floor gets no rank
    (they show as unranked on the list too). Returns {display_col: {season: rank}}."""
    gid = int(gid)
    out = {}
    seasons_int = [20222023, 20232024, 20242025, 20252026, 20262027]
    qg_col = "QG_pct_s"
    qg_label = "sQS%"
    # per metric: (loader, value col, display col, fallback floor col, floor)
    for loader, src, disp_c, floor_col, floor in (
        (load_goalie_nfi_by_season, "GSAx_per60", "NFI-GSAx/60", "total_faced", 100),
        (load_goalie_nfi_by_season, "NFI_save_pct", "NFI SV%", "total_faced", 100),
        (load_qnfs_by_season, "QNFS_pct", "QNFG%", "GP", 25),
        (load_qs_by_season, "QS_GSAx_pct", "QG%", "GP", 25),
        (load_qs_by_season, "GSAx_total", "GSAx", "GP", 25),
        (lambda: load_qs_by_season().assign(
            _mp60=lambda _d: np.where(pd.to_numeric(_d.get("GP"), errors="coerce") > 0,
                                      pd.to_numeric(_d.get("GSAx_total"), errors="coerce")
                                      / pd.to_numeric(_d.get("GP"), errors="coerce"), np.nan)),
         "_mp60", "GSAx/60", "GP", 25),
        (load_qs_by_season, "GSAx_ON_total", "GSAx-ON", "GP", 25),
        (lambda: load_qs_by_season().assign(
            _on60=lambda _d: np.where(pd.to_numeric(_d.get("GP"), errors="coerce") > 0,
                                      pd.to_numeric(_d.get("GSAx_ON_total"), errors="coerce")
                                      / pd.to_numeric(_d.get("GP"), errors="coerce"), np.nan)),
         "_on60", "GSAx-ON/60", "GP", 25),
        (lambda: load_qg_tiered_by_season(qg_scope_suffix), qg_col, qg_label, "GP", 25),
    ):
        df = loader()
        if df.empty or src not in df.columns:
            continue
        df = df.copy()
        df["season"] = df["season"].astype(int)
        d = {}
        for ssn in seasons_int:
            sub = df[df["season"] == ssn]
            if sub.empty:
                continue
            # Qualified cohort = the producer's `qualified` flag when present,
            # else the in-app floor (matches render_goalies).
            if "qualified" in sub.columns:
                qmask = sub["qualified"].fillna(False).astype(bool)
            elif floor_col in sub.columns:
                qmask = sub[floor_col].fillna(0) >= floor
            else:
                qmask = pd.Series(True, index=sub.index)
            prow = sub[sub["goalie_id"] == gid]
            if (len(prow) and pd.notna(prow[src].iloc[0])
                    and bool(qmask.loc[prow.index[0]])):
                d[ssn] = _league_rank(sub[qmask][src], prow[src].iloc[0])
        out[disp_c] = d
    return out


def _goalie_profile_table(gid: int, qg_scope_suffix: str = "", qg_starter: bool = True
                          ) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Rank-annotated per-season goalie trend + a '2yr avg (24-26)' pooled row.
    Returns (display_df, trend, metric_cols). Shared by the goalie detail and the
    Trade Analyzer's goalie mode. qg_scope_suffix/qg_starter select which ONE of
    sQS% shows (matches the leaderboard's toggle — no starter/backup split)."""
    qg_label = "sQS%"
    trend = _goalie_trend(gid, qg_scope_suffix, qg_starter)
    if trend.empty:
        return pd.DataFrame(), trend, []
    metric_cols = [c for c in ("NFI-GSAx", "NFI-GSAx/60", "GSAx", "GSAx/60",
                   "GSAx-ON", "GSAx-ON/60",
                   "NFI SV%", "QNFG%", "QG%", qg_label) if c in trend.columns]
    has_gp = "GP" in trend.columns and trend["GP"].notna().any()
    ranks = _goalie_season_ranks(gid, qg_scope_suffix, qg_starter)
    _b = {"NFI-GSAx/60": lambda v: f"{v:+.3f}", "NFI SV%": lambda v: f"{v * 100:.1f}%",
          "QNFG%": lambda v: f"{v:.1f}%", "QG%": lambda v: f"{v:.1f}%",
          qg_label: lambda v: f"{v:.1f}%",
          "NFI-GSAx": lambda v: f"{v:+.1f}", "GSAx": lambda v: f"{v:+.1f}",
          "GSAx/60": lambda v: f"{v:+.3f}",
          "GSAx-ON": lambda v: f"{v:+.1f}", "GSAx-ON/60": lambda v: f"{v:+.3f}"}
    rows = []
    for _, r in trend.iterrows():
        ssn = int(r["season"])
        row = {"Season": r["Season"]}
        if has_gp:
            row["GP"] = f"{int(r['GP'])}" if pd.notna(r.get("GP")) else "—"
        for c in metric_cols:
            v = r[c]
            if pd.isna(v):
                row[c] = "—"
            elif c in ("Elite Rating Tier", "PP Tier", "PK Rating", "PK Flag") \
                    or c in _BOX_FAMILY_SET:
                # string labels + PK (asymmetric) + box counting stats — value only,
                # no (rank) annotation
                row[c] = _b.get(c, lambda v: f"{v}")(v)
            else:
                txt = _b.get(c, lambda v: f"{v}")(v)
                rk = ranks.get(c, {}).get(ssn)
                # Below that metric's OWN qualifying floor that season (e.g. QNFG%/
                # QG%/sQS% need >=25 GP) — mark it explicitly rather than showing a
                # bare number with no indication it's unranked.
                row[c] = f"{txt} ({rk})" if rk is not None else f"{txt} (UR)"
        rows.append(row)

    # Append a "2yr avg (24-26)" row — denominator-based pool of the last two
    # seasons (ranked within the 2yr pool).
    _n2, _q2, _s2 = _pool_goalie_seasons((20242025, 20252026))
    _g2 = _pool_qg_tiered_seasons((20242025, 20252026), qg_scope_suffix)
    _qg_pool_col = "QG_pct_s"
    _src2 = {"NFI-GSAx/60": (_n2, "NFIG60"), "NFI SV%": (_n2, "NFISV"),
             "QNFG%": (_q2, "QNFS_pct"), "QG%": (_s2, "QS_GSAx_pct"),
             qg_label: (_g2, _qg_pool_col)}
    _v2 = {}
    for c, (fr, col) in _src2.items():
        rr = fr[fr["goalie_id"] == gid] if (not fr.empty and col in fr.columns) else pd.DataFrame()
        _v2[c] = rr[col].iloc[0] if len(rr) else np.nan
    if any(pd.notna(v) for v in _v2.values()):
        row = {"Season": "2yr avg (24-26)"}
        if has_gp:
            _gp2 = trend[trend["season"].isin((20242025, 20252026))]["GP"].dropna()
            row["GP"] = f"{int(_gp2.sum())}" if len(_gp2) else "—"
        for c in metric_cols:
            v = _v2.get(c)
            if pd.isna(v):
                row[c] = "—"
                continue
            txt = _b.get(c, lambda v: f"{v}")(v)
            fr, col = _src2[c]
            s = pd.to_numeric(fr[col], errors="coerce")
            row[c] = f"{txt} ({int((s > v).sum()) + 1})"
        rows.append(row)
    _lead = ["Season"] + (["GP"] if has_gp else [])
    return pd.DataFrame(rows, columns=_lead + metric_cols), trend, metric_cols


def _tight_domain(values, pad_frac: float = 0.12, min_pad: float = 0.5):
    """Data-tight y-domain [min-pad, max+pad] so a line's movement is visible."""
    vv = [float(v) for v in values if pd.notna(v)]
    if not vv:
        return None
    lo, hi = min(vv), max(vv)
    pad = max(min_pad, (hi - lo) * pad_frac)
    return [lo - pad, hi + pad]


@st.cache_data(show_spinner=False, ttl=3600)
def load_nfi_sv_baseline() -> dict:
    """{season_str: league-average NFI (net-front) save% (0-1)} — shots-faced-
    weighted mean of NFI_save_pct, the cut-off line for a goalie's NFI SV%."""
    df = load_goalie_nfi_by_season()
    if df.empty or "NFI_save_pct" not in df.columns:
        return {}
    out = {}
    for s, g in df.groupby("season"):
        w = pd.to_numeric(g.get("total_faced"), errors="coerce")
        v = pd.to_numeric(g["NFI_save_pct"], errors="coerce")
        m = v.notna() & (w > 0)
        out[str(s)] = float(np.average(v[m], weights=w[m])) if m.any() else np.nan
    return out


_GSAX_STARTER_N = 32   # top-N goalies by GP each season = "starter" tier (matches sQS%)


@st.cache_data(show_spinner=False, ttl=3600)
def load_gsax_league_avg() -> dict:
    """{(season_str, metric): STARTER-tier (top-32 GP) average GSAx} — the baseline
    the goalie GSAx bar diverges from, so a goalie reads above/below the average
    STARTER (not the whole league). Starter tier matches the sQS% definition.
    Metrics: NFI-GSAx, NFI-GSAx/60, GSAx, GSAx/60."""
    out = {}
    n = load_goalie_nfi_by_season()
    if not n.empty and "games" in n.columns:
        for s, g in n.groupby("season"):
            ss = str(int(s))
            st_ = g.assign(_gp=pd.to_numeric(g["games"], errors="coerce")) \
                   .sort_values("_gp", ascending=False).head(_GSAX_STARTER_N)
            out[(ss, "NFI-GSAx")] = float(pd.to_numeric(st_["GSAx"], errors="coerce").mean())
            p60 = pd.to_numeric(st_.get("GSAx_per60"), errors="coerce")
            w = pd.to_numeric(st_.get("total_faced"), errors="coerce")
            m = p60.notna() & (w > 0)
            out[(ss, "NFI-GSAx/60")] = float(np.average(p60[m], weights=w[m])) if m.any() else np.nan
    q = load_qs_by_season()
    if not q.empty and {"GSAx_total", "GP"}.issubset(q.columns):
        for s, g in q.groupby("season"):
            ss = str(int(s))
            st_ = g.assign(_gp=pd.to_numeric(g["GP"], errors="coerce")) \
                   .sort_values("_gp", ascending=False).head(_GSAX_STARTER_N)
            gt = pd.to_numeric(st_["GSAx_total"], errors="coerce")
            gp = pd.to_numeric(st_["GP"], errors="coerce")
            out[(ss, "GSAx")] = float(gt.mean())
            m = gt.notna() & (gp > 0)
            out[(ss, "GSAx/60")] = float(gt[m].sum() / gp[m].sum()) if m.any() and gp[m].sum() > 0 else np.nan
            if "GSAx_ON_total" in st_.columns:
                go = pd.to_numeric(st_["GSAx_ON_total"], errors="coerce")
                out[(ss, "GSAx-ON")] = float(go.mean())
                mo = go.notna() & (gp > 0)
                out[(ss, "GSAx-ON/60")] = (float(go[mo].sum() / gp[mo].sum())
                                           if mo.any() and gp[mo].sum() > 0 else np.nan)
    return out


def _goalie_consistency_bar(row, qg_label: str, sv_baseline, sqs_baseline=None) -> None:
    """One-year diverging bar (like the player QG bar). QNFG% and QG% (GSAx≥0
    game shares) sit against the 50% line — a clean "beat expected half the time"
    reference. sQS% and NFI SV% each sit against their OWN season league-average
    line (sqs_baseline / sv_baseline) rather than 50%, because both are graded
    against a high save%-based bar where the league average is NOT 50%: sQS%
    averages ~51-53% (a hardcoded 50 would flatter every average goalie), and
    NFI SV% averages ~91%. Bar colour: blue above its own line, orange below."""
    import altair as alt
    # sQS% baseline: real league-average sQS% when supplied, else fall back to 50.
    _sqs_base = (float(sqs_baseline) if sqs_baseline is not None
                 and pd.notna(sqs_baseline) else 50.0)
    specs = [("QNFG%", 50.0, 1.0), ("QG%", 50.0, 1.0), (qg_label, _sqs_base, 1.0)]
    sv_base = sv_baseline * 100.0 if sv_baseline is not None and pd.notna(sv_baseline) else None
    if sv_base is not None and "NFI SV%" in row and pd.notna(row["NFI SV%"]):
        specs.append(("NFI SV%", sv_base, 100.0))
    rows = []
    for m, base, mul in specs:
        if m in row and pd.notna(row[m]):
            v = float(row[m]) * mul
            rows.append({"Metric": m, "value": v, "base": base,
                         "color": _bar_color(50.0 + (v - base))})   # colour by dist from its line
    if not rows:
        return
    d = pd.DataFrame(rows)
    _vals = [r["value"] for r in rows] + [r["base"] for r in rows]
    dom = [int(np.floor(min(_vals))) - 2, int(np.ceil(max(_vals))) + 2]
    _sqs_txt = (f"sQS% vs its **{_sqs_base:.0f}%** league average"
                if sqs_baseline is not None and pd.notna(sqs_baseline)
                else "sQS% vs 50")
    st.caption(f"**{row['Season']}** — QNFG% / QG% vs **50** (beat expected half the "
               f"time); {_sqs_txt}; NFI SV% vs league-average save%.")
    _sort = [r["Metric"] for r in rows]
    bars = alt.Chart(d).mark_bar(size=40).encode(
        x=alt.X("Metric:N", sort=_sort,
                axis=alt.Axis(labelAngle=0, title=None, labelFontWeight="bold")),
        y=alt.Y("base:Q", scale=alt.Scale(domain=dom), title="%"), y2="value:Q",
        color=alt.Color("color:N", scale=None, legend=None),
        tooltip=[alt.Tooltip("Metric:N"),
                 alt.Tooltip("base:Q", title="league avg", format=".1f"),
                 alt.Tooltip("value:Q", format=".1f")])
    # Each bar's baseline (its own league-average / 50 reference) drawn as a short
    # tick at that bar's base — not a full-width line, since the three metrics now
    # have three different baselines (~50 / ~52 / ~91).
    ticks = alt.Chart(d).mark_tick(color=_CHART_THIRD, thickness=2, size=44).encode(
        x=alt.X("Metric:N", sort=_sort), y="base:Q")
    _show_chart(bars + ticks, dl_name=f"Goalie-consistency-{row['Season']}")


def _goalie_gsax_bar(row, qg_scope_suffix: str = "") -> None:
    """One-year GSAx bar, its own chart: total (left) and per-60 (right). Bars
    span from that season's STARTER-tier average (not 0) to the goalie's raw
    GSAx — same y/y2 floating-bar encoding as _goalie_consistency_bar's sQS%
    bar, so a bar that's just above its starter-avg baseline reads as small,
    not as "starting from zero". NFI-GSAx = net-front, GSAx = all-shot
    (all-shot)."""
    import altair as alt
    _avg = load_gsax_league_avg()
    _ssn = str(int(row["season"])) if pd.notna(row.get("season")) else None

    def _panel(metrics, title, fmt):
        rows = []
        for m in metrics:
            if m in row and pd.notna(row[m]):
                base = _avg.get((_ssn, m), 0.0) if _ssn else 0.0
                raw = float(row[m])
                rows.append({"Metric": m, "raw": raw, "avg": base,
                             "color": _BAR_BLUE_STRONG if raw >= base else _BAR_ORG_STRONG})
        if not rows:
            return None
        d = pd.DataFrame(rows)
        order = [r["Metric"] for r in rows]
        _vals = [r["raw"] for r in rows] + [r["avg"] for r in rows]
        _pad = max(0.1, (max(_vals) - min(_vals)) * 0.15) if len(_vals) > 1 else max(0.1, abs(_vals[0]) * 0.2)
        dom = [min(_vals) - _pad, max(_vals) + _pad]
        bars = alt.Chart(d).mark_bar(size=44).encode(
            x=alt.X("Metric:N", sort=order, axis=alt.Axis(labelAngle=-20, title=None)),
            y=alt.Y("avg:Q", title=title, scale=alt.Scale(domain=dom)), y2="raw:Q",
            color=alt.Color("color:N", scale=None, legend=None),
            tooltip=["Metric:N", alt.Tooltip("raw:Q", title="GSAx", format=fmt),
                     alt.Tooltip("avg:Q", title="starter avg", format=fmt)])
        cuts = pd.DataFrame({"y": sorted({r["avg"] for r in rows})})
        line = alt.Chart(cuts).mark_rule(color=_CHART_THIRD, strokeDash=[4, 4]).encode(y="y:Q")
        return (bars + line).properties(width=320, height=300)

    total = _panel(["NFI-GSAx", "GSAx", "GSAx-ON"], "GSAx vs starter avg (total)", ".2f")
    per60 = _panel(["NFI-GSAx/60", "GSAx/60", "GSAx-ON/60"], "GSAx vs starter avg (/60)", ".3f")
    panels = [p for p in (total, per60) if p is not None]
    if not panels:
        return
    st.markdown("<div style='margin-top:0.8rem;'></div>", unsafe_allow_html=True)
    st.caption(f"**{row['Season']}** — GSAx vs **starter-tier average** (total, then per-60).")
    # Note (blue) — the starter-average baseline for the open season, like the sQS% note.
    if _ssn:
        def _fmt(mtot, m60):
            a, b = _avg.get((_ssn, mtot)), _avg.get((_ssn, m60))
            return f"{a:+.1f} tot / {b:+.3f} /60" if a is not None and b is not None else "—"
        st.markdown(
            f"<div style='color:{_CHART_THIRD}; font-size:0.85rem; margin:0.1rem 0 0.4rem;'>"
            f"<b>Starter-tier (top-{_GSAX_STARTER_N} GP) average GSAx, {row['Season']}</b> "
            f"— NFI {_fmt('NFI-GSAx', 'NFI-GSAx/60')}; "
            f"all-shot {_fmt('GSAx', 'GSAx/60')}; on-net {_fmt('GSAx-ON', 'GSAx-ON/60')} "
            f"(the blue baseline).</div>",
            unsafe_allow_html=True)
        _sqs_bl = load_qg_starter_baseline(qg_scope_suffix).get(_ssn)
        if _sqs_bl is not None:
            st.markdown(
                f"<div style='color:{_CHART_THIRD}; font-size:0.85rem; margin:0.1rem 0 0.4rem;'>"
                f"<b>sQS% starter baseline save% ({QG_SCOPE_LABEL})</b> — a game clears sQS% "
                f"when its save% beats this line: {row['Season']} {_sqs_bl:.1f}%.</div>",
                unsafe_allow_html=True)
    # Two separate charts (total, then per-60) — each its own downloadable image.
    if total is not None:
        _show_chart(total, dl_name=f"Goalie-GSAx-total-{row['Season']}", brand_width=340)
    if per60 is not None:
        _show_chart(per60, dl_name=f"Goalie-GSAx-per60-{row['Season']}", brand_width=340)


def _render_goalie_profile(gid: int, qg_scope_suffix: str = "", qg_starter: bool = True,
                           season_label: str = None) -> None:
    """Per-season trend table + line charts for one goalie."""
    qg_label = "sQS%"
    disp, trend, metric_cols = _goalie_profile_table(gid, qg_scope_suffix, qg_starter)
    if disp.empty:
        st.info("No per-season data available for this goalie.")
        return
    st.caption("Each value shows its **(rank)** — league rank among all goalies "
               "that season (2yr row ranks within the 2-season pool). "
               "**Click a season row** to move the shot map and bars to that year.")
    # Click-to-pick-a-year, same as the skater drill-in: the selected row drives
    # the shot map AND the consistency/GSAx bars below.
    _gev = _show_df(disp, width="stretch", hide_index=True, on_select="rerun",
                    selection_mode="single-row", key=f"gl_detail_{int(gid)}")
    _gsel = getattr(getattr(_gev, "selection", None), "rows", None)
    _gseasons = disp["Season"].astype(str).tolist()
    _gyr = (_gseasons[_gsel[0]] if _gsel and 0 <= _gsel[0] < len(_gseasons)
            else _default_qg_year(season_label, _gseasons))

    # Shot map — shots faced (goalie's-eye view), in the goalie's team colours.
    _g = load_goalie_nfi()
    _grow = _g[_g["goalie_id"] == int(gid)] if not _g.empty else _g
    _gname = str(_grow["goalie_name"].iloc[0]) if len(_grow) else f"Goalie {gid}"
    _gteam = (str(_grow["team"].iloc[0]) if len(_grow) and "team" in _grow.columns
              and pd.notna(_grow["team"].iloc[0]) else None)
    # Default to the 2-year average unless a specific season row is clicked.
    _shot_yr = (_gyr if (_gsel and 0 <= _gsel[0] < len(_gseasons))
                else "2yr avg (24-26)")
    _render_shot_chart("goalie", int(gid), _gname, _gteam, _shot_yr,
                       playoffs=False)

    # CHOICE: 3 small multiples. NFI-GSAx/60 is a per-60 rate (~±0.3); NFI SV%
    # is a raw save% (~85-95%) — a very different band from the "beat expected
    # X% of the time" consistency rates (~30-70%), so it gets its own chart
    # rather than squashing the consistency chart's zoomed axis. QNFG%/QG%/
    # sQS% are all "beat a bar X% of the time" rates and share one chart.
    import altair as alt

    def _gchart(title, ys, frame, ydomain=None):
        ys = [c for c in ys if c in frame.columns and frame[c].notna().any()]
        if not ys:
            return
        st.caption(title)
        long = (frame[["Season"] + ys].melt("Season", var_name="Metric",
                value_name="value").dropna(subset=["value"]))
        _yscale = alt.Scale(domain=ydomain) if ydomain else alt.Undefined
        ch = alt.Chart(long).mark_line(point=True, strokeWidth=2.5).encode(
            x=alt.X("Season:N", title=None),
            y=alt.Y("value:Q", title=None, scale=_yscale),
            color=alt.Color("Metric:N", sort=ys, legend=alt.Legend(
                orient="bottom", title=None, symbolType="stroke", symbolStrokeWidth=2.5),
                scale=alt.Scale(domain=ys,
                                range=[_CHART_COLORS.get(c, _CHART_SECOND) for c in ys])),
            tooltip=["Season:N", "Metric:N", alt.Tooltip("value:Q", format=".3f")]
            ).properties(height=300)
        _show_chart(ch, dl_name=title.split(" (")[0].replace(" ", "-"))

    # (1) One-year diverging bars: consistency+SV% (vs 50% / league-avg save%) and
    # GSAx (total + per-60, vs 0) — each on its own chart with blue cut-off lines.
    _bar_cols = [c for c in ("QNFG%", "QG%", qg_label, "NFI SV%", "NFI-GSAx",
                 "GSAx", "GSAx-ON", "NFI-GSAx/60", "GSAx/60", "GSAx-ON/60")
                 if c in trend.columns]
    if _bar_cols:
        _bt = trend.dropna(subset=_bar_cols, how="all")
        if not _bt.empty:
            # Follow the clicked table row; when nothing is selected fall back to
            # the globally-selected Season filter (same pattern as the Player
            # List bar chart's _default_qg_year) rather than always the latest
            # row — previously hardcoded to iloc[-1], so the bars never moved.
            _bt_seasons = _bt["Season"].astype(str).tolist()
            _yr = (_gyr if _gyr in _bt_seasons
                   else _default_qg_year(season_label, _bt_seasons))
            _match = _bt[_bt["Season"].astype(str) == str(_yr)]
            _row = _match.iloc[0] if len(_match) else _bt.iloc[-1]
            _ssn_str = str(int(_row["season"])) if pd.notna(_row.get("season")) else None
            _svb = load_nfi_sv_baseline().get(_ssn_str) if _ssn_str else None
            _sqsb = load_sqs_league_avg(qg_scope_suffix).get(_ssn_str) if _ssn_str else None
            _goalie_consistency_bar(_row, qg_label, _svb, sqs_baseline=_sqsb)
            _goalie_gsax_bar(_row, qg_scope_suffix)

    # (2) Consistency % over time (no GSAx) — QNFG%, QG%, sQS% on one axis.
    _cons = [c for c in ("QNFG%", "QG%", qg_label) if c in trend.columns]
    if _cons:
        _cv = pd.concat([trend[c] for c in _cons], ignore_index=True).tolist()
        _gchart("Consistency % over time (QNFG%, QG%, sQS%)", _cons, trend,
                ydomain=_tight_domain(_cv, min_pad=1.0))

    # (3) GSAx over time — NFI-GSAx (net-front) vs GSAx (all-shot),
    # shown both per-60 and cumulative.
    _gs60 = [c for c in ("NFI-GSAx/60", "GSAx/60", "GSAx-ON/60") if c in trend.columns]
    if _gs60:
        _v = pd.concat([trend[c] for c in _gs60], ignore_index=True).tolist()
        _gchart("GSAx per 60 over time (NFI-GSAx/60, GSAx/60, GSAx-ON/60)", _gs60, trend,
                ydomain=_tight_domain(_v, min_pad=0.05))
    _gsc = [c for c in ("NFI-GSAx", "GSAx", "GSAx-ON") if c in trend.columns]
    if _gsc:
        _v = pd.concat([trend[c] for c in _gsc], ignore_index=True).tolist()
        _gchart("GSAx cumulative over time (NFI-GSAx, GSAx, GSAx-ON)", _gsc, trend,
                ydomain=_tight_domain(_v, min_pad=1.0))


def _wilson(k: float, n: float, lower: bool = True, z: float = 1.96) -> float:
    """Wilson score-interval bound for k successes in n trials (returns 0-1)."""
    if not n:
        return np.nan
    p = k / n
    denom = 1 + z**2 / n
    center = p + z**2 / (2 * n)
    margin = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return (center - margin) / denom if lower else (center + margin) / denom


@st.cache_data(show_spinner=False, ttl=3600)
def _pool_goalie_seasons(seasons: tuple) -> tuple:
    """Faithful denominator-based pool of the by-season goalie files across
    `seasons`: sum the raw counts, then recompute the rates (so each metric is
    computed over the combined sample — e.g. quality-games / GP across ~164 games,
    GSAx / pooled-TOI). Returns (nfi, qn, qs) shaped like the other goalie
    branches, with per-metric `qualified` flags (NFI-GSAx ≥100·n net-front shots;
    QNFG/QG: any single season with ≥25 GP)."""
    sset = set(seasons)
    n_seasons = len(seasons)
    bs = load_goalie_nfi_by_season()
    nfi = pd.DataFrame()
    if not bs.empty:
        b = bs[bs["season"].isin(sset)].copy()
        # Per-season ES TOI reconstructed from GSAx / per-60, then summed.
        b["_toi"] = np.where(b["GSAx_per60"].abs() > 1e-9,
                             b["GSAx"] / b["GSAx_per60"] * 60.0, np.nan)
        last_team = (b.sort_values("season").drop_duplicates("goalie_id", keep="last")
                     .set_index("goalie_id")["team"])
        g = (b.groupby(["goalie_id", "goalie_name"])
               .agg(GP_nfi=("games", "sum"), total_faced=("total_faced", "sum"),
                    _gsax=("GSAx", "sum"), _toi=("_toi", "sum"),
                    _goals=("total_goals", "sum")).reset_index())
        g["NFIG60"] = np.where(g["_toi"] > 0, g["_gsax"] / g["_toi"] * 60.0, np.nan).round(3)
        g["NFISV"] = np.where(g["total_faced"] > 0,
                              (g["total_faced"] - g["_goals"]) / g["total_faced"],
                              np.nan).round(4)
        g["team"] = g["goalie_id"].map(last_team)
        g["qual_gsax"] = g["total_faced"] >= 100 * n_seasons
        nfi = g[["goalie_id", "goalie_name", "team", "GP_nfi", "total_faced",
                 "NFIG60", "NFISV", "qual_gsax"]]
    q0 = load_qnfs_by_season()
    qn = pd.DataFrame()
    if not q0.empty:
        b = q0[q0["season"].isin(sset)]
        g = (b.groupby(["goalie_id", "goalie_name"])
               .agg(GP_qn=("GP", "sum"), _q=("quality_games", "sum"),
                    _maxgp=("GP", "max")).reset_index())
        g["QNFS_pct"] = g["_q"] / g["GP_qn"] * 100
        g["QNFS_lo"] = g.apply(lambda r: _wilson(r["_q"], r["GP_qn"], True) * 100, axis=1)
        g["QNFS_hi"] = g.apply(lambda r: _wilson(r["_q"], r["GP_qn"], False) * 100, axis=1)
        g["qual_qn"] = g["_maxgp"] >= 25
        qn = g[["goalie_id", "goalie_name", "GP_qn", "QNFS_pct", "QNFS_lo",
                "QNFS_hi", "qual_qn"]]
    s0 = load_qs_by_season()
    qs = pd.DataFrame()
    if not s0.empty:
        b = s0[s0["season"].isin(sset)]
        _agg = dict(GP_qs=("GP", "sum"), _q=("quality_games", "sum"),
                    _maxgp=("GP", "max"))
        if "GSAx_total" in b.columns:
            _agg["GSAx"] = ("GSAx_total", "sum")   # all-shot GSAx pools additively
        if "GSAx_ON_total" in b.columns:
            _agg["GSAx-ON"] = ("GSAx_ON_total", "sum")   # on-net GSAx pools additively
        g = b.groupby(["goalie_id", "goalie_name"]).agg(**_agg).reset_index()
        g["QS_GSAx_pct"] = g["_q"] / g["GP_qs"] * 100
        g["QS_GSAx_lo"] = g.apply(lambda r: _wilson(r["_q"], r["GP_qs"], True) * 100, axis=1)
        g["qual_qs"] = g["_maxgp"] >= 25
        qs = g[[c for c in ["goalie_id", "goalie_name", "GP_qs", "QS_GSAx_pct",
                            "QS_GSAx_lo", "GSAx", "GSAx-ON", "qual_qs"] if c in g.columns]]
    return nfi, qn, qs


@st.cache_data(show_spinner=False, ttl=3600)
def _pool_qg_tiered_seasons(seasons: tuple, scope_suffix: str) -> pd.DataFrame:
    """Faithful denominator-based pool of the sQS% by-season file across
    `seasons` (same sum-then-recompute pattern as _pool_goalie_seasons): sums
    QGs_games/QGb_games/GP across the pooled seasons, then recomputes the
    rates + Wilson bounds over the combined sample."""
    b0 = load_qg_tiered_by_season(scope_suffix)
    if b0.empty:
        return pd.DataFrame()
    sset = set(seasons)
    b = b0[b0["season"].isin(sset)]
    if b.empty:
        return pd.DataFrame()
    g = (b.groupby(["goalie_id", "goalie_name"])
           .agg(GP_qg=("GP", "sum"), _qs=("QGs_games", "sum"), _qb=("QGb_games", "sum"),
                _maxgp=("GP", "max")).reset_index())
    g["QG_pct_s"] = g["_qs"] / g["GP_qg"] * 100
    g["QG_pct_b"] = g["_qb"] / g["GP_qg"] * 100
    g["QG_pct_s_lo"] = g.apply(lambda r: _wilson(r["_qs"], r["GP_qg"], True) * 100, axis=1)
    g["qual_qg"] = g["_maxgp"] >= 25
    return g[["goalie_id", "goalie_name", "GP_qg", "QG_pct_s", "QG_pct_b", "QG_pct_s_lo", "qual_qg"]]


def render_goalies() -> None:
    st.markdown(
        f"<h2 style='color:{PALETTE['text']}; margin-bottom:0.2rem;'>Goalie List</h2>",
        unsafe_allow_html=True,
    )
    season_label, game_type = render_scoped_filters("goalies", show_situation=True)
    if _block_ref_only(season_label):
        return
    _set_dl_title(None)                    # only drill-in charts get a name
    playoffs = game_type == "Playoffs"
    if playoffs:
        st.caption("Playoff view — all playoff games (2022-23 → 2025-26) pooled. "
                   "Small playoff samples: all goalies are ranked (no qualifying floor).")

    # sQS% (Starter Quality Start) — save%-based, judged against that season's
    # starter-tier baseline, over ALL SITUATIONS. QNFG% and QG% stay 5v5-only.
    # sQS% isn't built for playoffs, so each playoff game is judged against that
    # season's REGULAR-SEASON starter baseline (compute_qg_tiered_playoffs.py).
    qg_starter, qg_scope_suffix = True, QG_SCOPE
    if playoffs:
        st.caption("**sQS%** covers **all situations**; **QNFG% and QG% are 5v5-only**. "
                   "Each playoff game is graded against **that season's regular-season "
                   "starter baseline**.")
    else:
        _sit = _situation_toggle_state()
        _sit_note = (f" Shot map filtered to **{_sit}**." if _sit != "All situations" else
                     " Shot map shows **all situations**.")
        st.caption("**sQS%** covers **all situations**; "
                   "**QNFG% and QG% are 5v5-only**. "
                   "Leaderboard metrics stay at their native scope." + _sit_note)

    # State the sQS% starter baseline save% for the open season(s).
    _bl = load_qg_starter_baseline(qg_scope_suffix)
    if _bl:
        _sk = SEASON_KEY.get(season_label, "pooled")
        _bl_seasons = (POOLED_SEASONS if _sk in ("pooled",) or playoffs
                       else POOLED_2YR_SEASONS if _sk == "pooled_2yr" else [_sk])
        _bl_parts = [f"{SEASON_DISPLAY.get(s, s)} {_bl[s]:.1f}%"
                     for s in _bl_seasons if s in _bl]
        if _bl_parts:
            st.markdown(
                f"<div style='color:{_CHART_THIRD}; font-size:0.85rem; margin:0.1rem 0 0.4rem;'>"
                f"<b>sQS% starter baseline save% ({QG_SCOPE_LABEL})</b> — a game clears "
                "sQS% when its save% beats this line: " + " · ".join(_bl_parts) + "</div>",
                unsafe_allow_html=True)

    is_2yr = (not playoffs) and SEASON_KEY.get(season_label) == "pooled_2yr"
    is_pooled = (not playoffs) and SEASON_KEY.get(season_label, "pooled") == "pooled"
    if is_2yr:
        # Faithful denominator-based pool of 2024-25 + 2025-26 (counts summed,
        # rates recomputed over the combined ~164-game sample).
        nfi, qn, qs = _pool_goalie_seasons(tuple(int(s) for s in POOLED_2YR_SEASONS))
        qgt = _pool_qg_tiered_seasons(tuple(int(s) for s in POOLED_2YR_SEASONS), qg_scope_suffix)
    elif playoffs:
        n = load_goalie_nfi_playoffs()
        nfi = (n[[c for c in ["goalie_id", "goalie_name", "team", "games", "total_faced", "GSAx_per60", "NFI_save_pct"] if c in n.columns]]
               .rename(columns={"games": "GP_nfi", "GSAx_per60": "NFIG60", "NFI_save_pct": "NFISV"})
               if not n.empty else pd.DataFrame())
        q = load_qnfs_playoffs()
        qn = (q[["goalie_id", "goalie_name", "GP", "QNFS_pct", "QNFS_lo", "QNFS_hi"]]
              .rename(columns={"GP": "GP_qn"}) if not q.empty else pd.DataFrame())
        s = load_qs_playoffs()
        qs = (s[[c for c in ["goalie_id", "goalie_name", "GP", "QS_GSAx_pct", "QS_GSAx_lo", "GSAx_total", "GSAx_ON_total"] if c in s.columns]]
              .rename(columns={"GP": "GP_qs", "GSAx_total": "GSAx", "GSAx_ON_total": "GSAx-ON"}) if not s.empty else pd.DataFrame())
        t = load_qg_tiered_playoffs(qg_scope_suffix)
        qgt = (t[["goalie_id", "goalie_name", "GP", "QG_pct_s", "QG_pct_b"]]
              .rename(columns={"GP": "GP_qg"}) if not t.empty else pd.DataFrame())
    elif is_pooled:
        n = load_goalie_nfi()
        nfi = (n[[c for c in ["goalie_id", "goalie_name", "team", "games", "total_faced", "GSAx_per60", "NFI_save_pct", "qualified"] if c in n.columns]]
               .rename(columns={"games": "GP_nfi", "GSAx_per60": "NFIG60", "NFI_save_pct": "NFISV", "qualified": "qual_gsax"})
               if not n.empty else pd.DataFrame())
        q = load_qnfs_pooled()  # keep EVERY goalie; qualification gates ranking only
        qn = (q[[c for c in ["goalie_id", "goalie_name", "GP", "QNFS_pct", "QNFS_lo", "QNFS_hi", "qualified"] if c in q.columns]]
              .rename(columns={"GP": "GP_qn", "qualified": "qual_qn"}) if not q.empty else pd.DataFrame())
        s = load_qs_pooled()
        qs = (s[[c for c in ["goalie_id", "goalie_name", "GP", "QS_GSAx_pct", "QS_GSAx_lo", "GSAx_total", "GSAx_ON_total", "qualified"] if c in s.columns]]
              .rename(columns={"GP": "GP_qs", "GSAx_total": "GSAx", "GSAx_ON_total": "GSAx-ON", "qualified": "qual_qs"}) if not s.empty else pd.DataFrame())
        t = load_qg_tiered_pooled(qg_scope_suffix)  # keep EVERY goalie; qualification gates ranking only
        qgt = (t[[c for c in ["goalie_id", "goalie_name", "GP", "QG_pct_s", "QG_pct_b", "qualified"] if c in t.columns]]
               .rename(columns={"GP": "GP_qg", "qualified": "qual_qg"}) if not t.empty else pd.DataFrame())
    else:
        sk = GOALIE_SEASON_INT.get(season_label)
        bs = load_goalie_nfi_by_season()
        nfi = (bs[bs["season"] == sk][[c for c in ["goalie_id", "goalie_name", "team", "games", "total_faced", "GSAx_per60", "NFI_save_pct", "qualified"] if c in bs.columns]]
               .rename(columns={"games": "GP_nfi", "GSAx_per60": "NFIG60", "NFI_save_pct": "NFISV", "qualified": "qual_gsax"})
               if (not bs.empty and sk) else pd.DataFrame())
        q0 = load_qnfs_by_season()
        qn = (q0[q0["season"] == sk][[c for c in ["goalie_id", "goalie_name", "GP", "QNFS_pct", "QNFS_lo", "QNFS_hi", "qualified"] if c in q0.columns]]
              .rename(columns={"GP": "GP_qn", "qualified": "qual_qn"}) if (not q0.empty and sk) else pd.DataFrame())
        s0 = load_qs_by_season()
        qs = (s0[s0["season"] == sk][[c for c in ["goalie_id", "goalie_name", "GP", "QS_GSAx_pct", "QS_GSAx_lo", "GSAx_total", "GSAx_ON_total", "qualified"] if c in s0.columns]]
              .rename(columns={"GP": "GP_qs", "GSAx_total": "GSAx", "GSAx_ON_total": "GSAx-ON", "qualified": "qual_qs"}) if (not s0.empty and sk) else pd.DataFrame())
        t0 = load_qg_tiered_by_season(qg_scope_suffix)
        qgt = (t0[t0["season"] == sk][[c for c in ["goalie_id", "goalie_name", "GP", "QG_pct_s", "QG_pct_b", "qualified"] if c in t0.columns]]
               .rename(columns={"GP": "GP_qg", "qualified": "qual_qg"}) if (not t0.empty and sk) else pd.DataFrame())

    frames = [f for f in (nfi, qn, qs, qgt) if not f.empty]
    if not frames:
        st.info("No goalie data available for this view.")
        return

    # Name lookup across sources; merge metrics on goalie_id (drop name first to
    # avoid suffix collisions, then map a single canonical name back).
    name_src = pd.concat([f[["goalie_id", "goalie_name"]] for f in frames
                          if "goalie_name" in f.columns], ignore_index=True)
    name_src = name_src.dropna()
    # Some source files carry the goalie_id string in place of a real name (scrape
    # gaps, e.g. Arsenii Sergeev "8482949"). Drop those so a bare number can't win
    # as the canonical name (they also sort to the top of the search box).
    name_src = name_src[~name_src["goalie_name"].astype(str).str.fullmatch(r"\d+")]
    name_map = name_src.drop_duplicates("goalie_id").set_index("goalie_id")["goalie_name"]
    # Backfill any still-unresolved ids from the shared player-name table.
    _pn = load_player_names()
    if _pn:
        _all_ids = set().union(*[set(f["goalie_id"].dropna().astype(int))
                                 for f in frames if "goalie_id" in f.columns])
        for _g in _all_ids - set(name_map.index):
            if int(_g) in _pn:
                name_map.loc[_g] = _pn[int(_g)]
    frames2 = [f.drop(columns=[c for c in ["goalie_name"] if c in f.columns]) for f in frames]
    base = frames2[0]
    for r in frames2[1:]:
        base = base.merge(r, on="goalie_id", how="outer")

    base["Goalie"] = base["goalie_id"].map(name_map)
    gp_cols = [c for c in ("GP_nfi", "GP_qn", "GP_qs", "GP_qg") if c in base.columns]
    base["GP"] = base[gp_cols].bfill(axis=1).iloc[:, 0] if gp_cols else np.nan
    base["Team"] = base["team"] if "team" in base.columns else np.nan
    # All-shot GSAx per 60 ≈ cumulative all-shot GSAx / GP (goalies play
    # ~full games, so per-game ≈ per-60) — same approximation the drill-in uses.
    if "GSAx" in base.columns:
        _gpn = pd.to_numeric(base["GP"], errors="coerce")
        base["GSAx/60"] = np.where(_gpn > 0, base["GSAx"] / _gpn, np.nan)
    if "GSAx-ON" in base.columns:
        _gpn = pd.to_numeric(base["GP"], errors="coerce")
        base["GSAx-ON/60"] = np.where(_gpn > 0, base["GSAx-ON"] / _gpn, np.nan)
    _gid_of = dict(zip(base["Goalie"], base["goalie_id"]))   # name → id for drill-in

    c1, c2, c3, c4 = st.columns([1.8, 1.1, 1.1, 0.9])
    with c1:
        _gnames = sorted(base["Goalie"].dropna().unique().tolist())
        goalie_pick = st.selectbox(
            "Find a goalie", _gnames, index=None, placeholder="",
            key="goalies_name_pick",
            on_change=lambda: st.session_state.update(goalies_team="All"),
            help="Type to search by name; pick one to see their detail (trend + charts).")
    with c2:
        # Min Shots Faced FILTERS the list (hides small-sample goalies by default);
        # ranking is gated separately by each metric's qualified flag.
        # Live (in-progress) season: near-zero defaults so early-season goalies show.
        _is_live = (not playoffs) and SEASON_KEY.get(season_label) == "20262027"
        if _is_live:
            _shdef, _shkey, _shmax = 10, "goalies_minshots_live", 3000
        elif playoffs:
            _shdef, _shkey, _shmax = 50, "goalies_minshots_playoffs", 1500
        elif is_pooled:
            _shdef, _shkey, _shmax = 500, "goalies_minshots_pooled", 3000
        elif is_2yr:
            _shdef, _shkey, _shmax = 300, "goalies_minshots_2yr", 3000
        else:
            _shdef, _shkey, _shmax = 150, "goalies_minshots_season", 3000
        min_shots = st.slider("Min Shots Faced", 0, _shmax, _shdef, 50, key=_shkey)
    with c3:
        # Min GP — a SEPARATE, adjustable floor from the fixed 25-GP bar each of
        # QNFG%/QG%/sQS% requires to be individually ranked. Lowering this just
        # brings a low-GP goalie onto the leaderboard (still showing "(UR)" on
        # whichever of their columns don't clear that metric's own floor) — it
        # does not change what counts as "qualified" for ranking.
        _gpmax = 30 if playoffs else (100 if (is_pooled or is_2yr) else 82)
        _gpkey = ("goalies_mingp_live" if _is_live else
                  f"goalies_mingp_{'playoffs' if playoffs else ('pooled' if is_pooled else ('2yr' if is_2yr else 'season'))}")
        min_gp = st.slider("Min GP", 0, _gpmax, (1 if _is_live else min(25, _gpmax)), 1, key=_gpkey)
    with c4:
        _gteam_opts = ["All"] + sorted(base["Team"].dropna().unique().tolist())
        # Picking a team exits any drill-in and clears the goalie search (mutually
        # exclusive views).
        goalie_team = st.selectbox(
            "Team", _gteam_opts, key="goalies_team",
            on_change=lambda: st.session_state.update(_gl_drill=None, goalies_name_pick=None))

    # Drill-in (via "Find a goalie" OR a clicked row) — either collapses the
    # leaderboard to just that goalie's detail.
    def _goalie_drill(gid, label):
        _set_dl_title(label)                     # name downloaded charts
        st.markdown(f"### {label}")
        if playoffs:
            _render_goalie_playoff_summary(int(gid), qg_scope_suffix, qg_starter)
        else:
            _render_goalie_profile(int(gid), qg_scope_suffix, qg_starter, season_label)

    if goalie_pick is not None:
        st.session_state["_gl_drill"] = None     # an explicit search overrides a click
        gid = _gid_of.get(goalie_pick)
        if gid is not None and pd.notna(gid):
            st.button("← Back to leaderboard", key="gl_back_search",
                      on_click=lambda: st.session_state.update(goalies_name_pick=None))
            _goalie_drill(int(gid), goalie_pick)
        return
    _gl_drill = st.session_state.get("_gl_drill")
    if _gl_drill is not None:
        if st.button("← Back to leaderboard", key="gl_back"):
            st.session_state["_gl_drill"] = None
            st.rerun()
        _goalie_drill(int(_gl_drill), name_map.get(int(_gl_drill), str(_gl_drill)))
        return

    # Per-metric qualification — the Min Shots Faced / Min GP sliders ARE the
    # qualifying floor (each metric is ranked only over goalies clearing its own
    # `qual_*` bar; others render "(UR)"). Playoffs have no floor → rank everyone.
    if playoffs:
        for _qc in ("qual_gsax", "qual_qn", "qual_qs", "qual_qg"):
            base[_qc] = True
    else:
        base["qual_gsax"] = (base.get("total_faced", pd.Series(np.nan, index=base.index))
                             .fillna(0) >= min_shots)
        for _qc, _col in (("qual_qn", "GP_qn"), ("qual_qs", "GP_qs"), ("qual_qg", "GP_qg")):
            base[_qc] = (base.get(_col, pd.Series(np.nan, index=base.index))
                        .fillna(0) >= min_gp)

    # Ranking pool = ALL goalies (set before the Min-Shots filter so it never
    # changes ranks a second time via visibility); each metric is ranked only
    # over goalies that clear ITS qualifying bar (per the `qual_*` flags above)
    # — others render "(UR)". The Min-Shots/Min-GP sliders then also filter which
    # rows are shown, and the Team filter narrows further.
    rank_pool = base.copy()
    base = base[base["total_faced"].fillna(0) >= min_shots]
    base = base[base["GP"].fillna(0) >= min_gp]
    if goalie_team != "All":
        base = base[base["Team"] == goalie_team]
    if base.empty:
        st.info("No goalies match the current filters.")
        return

    def _qnfs_ci(r):
        if pd.isna(r.get("QNFS_lo")) or pd.isna(r.get("QNFS_hi")):
            return np.nan
        return f"({r['QNFS_lo']:.1f}–{r['QNFS_hi']:.1f})"
    base["QNFG 95% CI"] = base.apply(_qnfs_ci, axis=1)
    _gren = {
        "NFIG60": "NFI-GSAx/60", "NFISV": "NFI SV%", "QNFS_pct": "QNFG%",
        "QS_GSAx_pct": "QG%", "QS_GSAx_lo": "QG (95% lower)",
    }
    base = base.rename(columns=_gren)
    rank_pool = rank_pool.rename(columns=_gren)

    # sQS%: both are always in the data (computed for every goalie
    # against both baselines); the toggle just picks which ONE is displayed,
    # under a header naming exactly which baseline is active.
    _qg_active, _qg_other = ("QG_pct_s", "QG_pct_b") if qg_starter else ("QG_pct_b", "QG_pct_s")
    _qg_label = "sQS%"
    for _df in (base, rank_pool):
        if _qg_active in _df.columns:
            _df.rename(columns={_qg_active: _qg_label}, inplace=True)
        if _qg_other in _df.columns:
            _df.drop(columns=[_qg_other], inplace=True)

    # Goalies qualified for any metric lead (sorted by NFI-GSAx/60); pure-noise
    # small samples sink to the bottom rather than topping the leaderboard.
    _qual_cols = [c for c in ("qual_gsax", "qual_qn", "qual_qs", "qual_qg") if c in base.columns]
    base["_qual_any"] = base[_qual_cols].any(axis=1)
    base = base.sort_values(["_qual_any", "NFI-GSAx/60"], ascending=[False, False],
                            na_position="last").reset_index(drop=True)

    cols = ["Goalie", "Team", "GP", "NFI-GSAx/60", "GSAx/60", "GSAx",
            "GSAx-ON/60", "GSAx-ON",
            "NFI SV%", "QNFG%", "QG%", _qg_label]
    disp = base[[c for c in cols if c in base.columns]].copy()

    fmt = {}
    if "NFI-GSAx/60" in disp:
        fmt["NFI-GSAx/60"] = lambda x: "—" if pd.isna(x) else f"{x:+.3f}"
    if "GSAx/60" in disp:
        fmt["GSAx/60"] = lambda x: "—" if pd.isna(x) else f"{x:+.3f}"
    if "GSAx" in disp:
        fmt["GSAx"] = lambda x: "—" if pd.isna(x) else f"{x:+.1f}"
    if "GSAx-ON/60" in disp:
        fmt["GSAx-ON/60"] = lambda x: "—" if pd.isna(x) else f"{x:+.3f}"
    if "GSAx-ON" in disp:
        fmt["GSAx-ON"] = lambda x: "—" if pd.isna(x) else f"{x:+.1f}"
    if "NFI SV%" in disp:
        fmt["NFI SV%"] = lambda x: "—" if pd.isna(x) else f"{x * 100:.1f}%"
    for c in ("QNFG%", "QG%", "QG (95% lower)", _qg_label):
        if c in disp:
            fmt[c] = lambda x: "—" if pd.isna(x) else f"{x:.1f}%"
    if "GP" in disp:
        fmt["GP"] = lambda x: "—" if pd.isna(x) else f"{int(x):,}"

    # Each metric ranked only over goalies qualified for THAT metric (others UR).
    # NFI SV% shares NFI-GSAx's qualifying cohort — same CNFI+MNFI shots-faced
    # denominator, just an unadjusted rate instead of an xG-relative one.
    # GSAx (all-shot GSAx) comes from the same QS/quality-start pipeline as
    # QG%, so it's gated on that pipeline's own cohort (qual_qs, ≥25 GP) — same
    # source, same floor, and consistent with the drill-in's per-metric ranks.
    _metric_qual = {"NFI-GSAx/60": "qual_gsax", "NFI SV%": "qual_gsax",
                     "GSAx/60": "qual_qs", "GSAx": "qual_qs",
                     "GSAx-ON/60": "qual_qs", "GSAx-ON": "qual_qs",
                     "QNFG%": "qual_qn", "QG%": "qual_qs", _qg_label: "qual_qg"}
    for _m, _qc in _metric_qual.items():
        if _m not in disp.columns or _qc not in base.columns:
            continue
        _coh = rank_pool[rank_pool[_qc]]
        _tc = (_coh[_coh["Team"] == goalie_team] if goalie_team != "All" else None)
        _apply_ranks(disp, fmt, _coh, [_m], second_cohort=_tc, mark_unranked=True,
                     qualified=base[_qc])
    if goalie_team != "All":
        st.caption(f"Each metric shows **(league rank / {goalie_team} rank)**. Every "
                   f"goalie is listed; a metric is ranked only if the goalie clears its "
                   f"bar — **NFI-GSAx** ≥ {min_shots:,} shots faced, **QNFG / QG / "
                   f"{_qg_label}** ≥ {min_gp} GP — else **(UR)** = unranked. The Min Shots "
                   "Faced / Min GP sliders set these bars directly.")
    else:
        st.caption(f"Each metric shows its **(rank)**. Every goalie is listed; a metric "
                   f"is ranked only if the goalie clears its bar — **NFI-GSAx** "
                   f"≥ {min_shots:,} shots faced, **QNFG / QG / {_qg_label}** ≥ {min_gp} GP "
                   "— else **(UR)** = unranked. The Min Shots Faced / Min GP sliders set "
                   "these bars directly.")
    st.caption("**QG** = goals-saved-above-expected, as a game rate (formerly GQG) — "
               "the share of a goalie's games where their all-shot GSAx ≥ 0 (beat "
               "expected on a danger/xG-weighted basis), not raw save%.")
    st.caption("**NFI SV%** = raw (unadjusted) save% on the net-front danger-zone shot "
               "set only (CNFI+MNFI shots faced) — a sanity-check stat, not shot-quality "
               "adjusted like NFI-GSAx.")
    st.caption("**GSAx** = all-shot goals-saved-above-expected (HockeyROI xG; total, and "
               "per-60) — the all-shot counterpart to net-front **NFI-GSAx**; ranked on the "
               "same shot-qualified cohort.")
    st.caption("**GSAx-ON** = GSAx on shots **on goal** only — missed shots never tested "
               "the goalie, so they're left out (xG from a model of shots that reached the "
               "net). Same games as GSAx; more repeatable year to year.")
    if not playoffs:
        _bar_txt = ("that season's" if not (is_pooled or is_2yr)
                    else f"each season's ({'2-season pool' if is_2yr else '4-season pool'})")
        st.caption(
            f"**{_qg_label}** = share of games where per-game save% ({QG_SCOPE_LABEL} shots "
            f"on goal) cleared {_bar_txt} **{'starter' if qg_starter else 'backup'}-tier** "
            f"baseline — the volume-weighted save% of that season's top-32-GP (starter) or "
            f"next-32-GP (backup) goalies. A traditional Quality Start, but against a "
            f"population-specific bar recomputed every season instead of one fixed "
            f"league-average line. Toggle above switches baseline/scope; the leaderboard "
            f"always shows the currently-selected one."
        )
    _sort_hint()
    st.caption("Click a row to open that goalie's detail (collapses the list).")
    _ggen = st.session_state.get("_gl_tbl_gen", 0)
    _gevent = _show_df(disp.style.format(fmt, na_rep="—"), hide_index=True,
                       on_select="rerun", selection_mode="single-row",
                       key=f"goalies_tbl_{_ggen}")
    _goalie_scope = "all playoffs (2022-2026 pooled)" if playoffs else season_label
    st.caption(
        f"{len(disp)} goalies (≥ {min_shots:,} shots faced, ≥ {min_gp} GP) · "
        f"{_goalie_scope} · sorted by NFI-GSAx/60 descending · (UR) = below that "
        "metric's own ranking floor — lower Min GP / Min Shots Faced to bring more "
        "goalies onto the list"
    )
    if playoffs:
        st.markdown(
            f"<p style='color:{PALETTE['text_secondary']}; font-size:0.82rem; max-width:62rem;'>"
            "Pooled across all playoff games (2022-23 → 2025-26). Every goalie with "
            "playoff data is shown and ranked — no qualifying floor is applied to the "
            "small playoff samples. Per-game metric definitions (QNFG ≥3 net-front "
            "shots/game; QG ≥10 shots/game; sQS% ≥10 shots/game) are retained. "
            "sQS% grade each playoff game against that season's regular-season "
            "baseline, not a fresh playoff-only tier split.</p>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"<p style='color:{PALETTE['text_secondary']}; font-size:0.82rem; max-width:62rem;'>"
            "Goalies above the Min-Shots filter are shown with a value for each "
            "metric (lower it toward 0 to see everyone). A metric is RANKED only "
            "when the goalie clears its qualifying minimum — otherwise the cell "
            "reads (UR), unranked. Floors differ by metric: NFI-GSAx ≥300 net-front "
            "shots pooled / ≥100 per season; QNFG% ≥25 GP/season (≥3 net-front "
            "shots/game); QG ≥25 GP/season (≥10 shots/game); sQS% ≥25 GP/season "
            "(≥10 shots/game). The regenerated data "
            "files carry a <code>qualified</code> flag per metric for downstream "
            "analysis.</p>",
            unsafe_allow_html=True,
        )

    # Row click → drill into that goalie (collapse the list); bump the table key
    # so it re-renders without a stale selection when we come back.
    _grows = getattr(getattr(_gevent, "selection", None), "rows", None)
    if _grows:
        _cgid = base.iloc[_grows[0]]["goalie_id"]
        if pd.notna(_cgid):
            st.session_state["_gl_drill"] = int(_cgid)
            st.session_state["_gl_tbl_gen"] = _ggen + 1
            st.rerun()

    # League-wide goalie scatters (below the leaderboard), same style as the
    # player-tab scatters: every qualified goalie a dot, hover to identify.
    _render_goalie_scatters(base, _qg_label,
                            "Playoffs" if playoffs else season_label)


def _render_goalie_scatters(base: pd.DataFrame, qg_label: str, year_label: str) -> None:
    """Three league-wide goalie scatters, mirroring the player-tab scatters:
      1. NFI-GSAx/60 (net-front impact rate) vs QNFG% (net-front consistency)
      2. GSAx (all-shot impact) vs QG% (all-shot consistency)
      3. NFI SV% (raw net-front save%) vs sQS% (starter-quality consistency)
    Each answers "impact vs how consistently they deliver it." Dots are
    league-wide (hover to identify), name_col=Goalie. NFI SV% is a 0-1 rate;
    scale to % for readability."""
    if base is None or base.empty:
        return
    d = base.copy()
    if "NFI SV%" in d.columns:
        d["NFI SV% (disp)"] = pd.to_numeric(d["NFI SV%"], errors="coerce") * 100
    st.markdown(
        f"<h3 style='margin:0.6rem 0 0.2rem; color:{PALETTE['text']};'>"
        f"Goalie Scatters — {year_label}</h3>", unsafe_allow_html=True)
    st.caption("Impact (x) vs consistency (y). Every qualified goalie is a dot — "
               "hover to identify. Top-right = high impact **and** reliable.")

    specs = [
        ("NFI-GSAx/60", "QNFG%", "NFI-GSAx/60 (net-front impact per 60)",
         "QNFG% (net-front quality-game rate)", "goalie-nfigsax-vs-qnfg",
         "Net-front danger: shot-quality impact per 60 vs how often the goalie "
         "clears expected on net-front shots."),
        ("GSAx/60", "QG%", "GSAx/60 (all-shot impact per 60)",
         "QG% (all-shot quality-game rate)", "goalie-gsax-vs-qg",
         "All shots: goals-saved-above-expected per 60 vs the share of "
         "games beating expected."),
        ("NFI SV% (disp)", "sQS%", "NFI SV% (net-front raw save%)",
         f"{qg_label} (starter-quality game rate)", "goalie-nfisv-vs-sqs",
         "Raw net-front save% vs how often the goalie delivers a "
         "starter-quality game."),
    ]
    # Each scatter on its OWN full-width row (not squeezed into one row).
    for xc, yc, xt, yt, dl, cap in specs:
        if xc in d.columns and yc in d.columns:
            _scatter_with_labels(d, xc, yc, xt, yt, dl, cap,
                                 team_scoped=False, name_col="Goalie",
                                 year_label=year_label)


def _playoff_sv_baseline(n: pd.DataFrame) -> float:
    """Simple shots-weighted average NFI save% across ALL playoff goalies (no
    starter-tier subset) — playoffs are only 16 teams, so there's no
    meaningful bench population to exclude the way the regular-season
    top-32-GP starter tier does. Same weighting method as
    load_nfi_sv_baseline(), just the whole playoff pool instead of one
    regular season. Used as the cutoff line for both NFI SV% and (for display
    only) the sQS% baseline note."""
    if n.empty or "NFI_save_pct" not in n.columns:
        return np.nan
    w = pd.to_numeric(n.get("total_faced"), errors="coerce")
    v = pd.to_numeric(n["NFI_save_pct"], errors="coerce")
    m = v.notna() & (w > 0)
    return float(np.average(v[m], weights=w[m])) if m.any() else np.nan


def _render_goalie_playoff_summary(gid: int, qg_scope_suffix: str = "", qg_starter: bool = True) -> None:
    """Pooled all-playoffs metric summary for one goalie (playoff Detail view)."""
    qg_label = "sQS%"
    qg_col = "QG_pct_s"
    n, q, s = load_goalie_nfi_playoffs(), load_qnfs_playoffs(), load_qs_playoffs()
    g = load_qg_tiered_playoffs(qg_scope_suffix)

    def pick(df, col):
        if df.empty or col not in df.columns:
            return np.nan
        r = df[df["goalie_id"] == gid]
        return r[col].iloc[0] if len(r) else np.nan

    name = next((str(v) for v in (pick(n, "goalie_name"), pick(q, "goalie_name"),
                                  pick(s, "goalie_name")) if pd.notna(v)), str(gid))

    def fmt(v, kind):
        if pd.isna(v):
            return "—"
        if kind == "gsax":
            return f"{v:+.3f}"
        if kind == "pct":
            return f"{v:.1f}%"
        if kind == "sv":
            return f"{v * 100:.1f}%"
        return f"{int(v):,}"

    # League rank (all playoff goalies, no floor) alongside each performance
    # value, same "(rank)" convention as every other ranked column in the app.
    def rk(df, col, val, lower=False):
        if df.empty or col not in df.columns or pd.isna(val):
            return None
        return _league_rank(df[col], val, lower=lower)

    v_gsax60 = pick(n, "GSAx_per60")
    v_sv = pick(n, "NFI_save_pct")
    v_qnfg = pick(q, "QNFS_pct")
    v_qg = pick(s, "QS_GSAx_pct")
    v_sqs = pick(g, qg_col)

    def with_rank(txt, r):
        return f"{txt} ({r})" if r is not None else txt

    items = [
        ("NFI-GSAx/60", with_rank(fmt(v_gsax60, "gsax"), rk(n, "GSAx_per60", v_gsax60))),
        ("NFI SV%", with_rank(fmt(v_sv, "sv"), rk(n, "NFI_save_pct", v_sv))),
        ("QNFG%", with_rank(fmt(v_qnfg, "pct"), rk(q, "QNFS_pct", v_qnfg))),
        ("QG%", with_rank(fmt(v_qg, "pct"), rk(s, "QS_GSAx_pct", v_qg))),
        (qg_label, with_rank(fmt(v_sqs, "pct"), rk(g, qg_col, v_sqs))),
        ("Games (GSAx)", fmt(pick(n, "games"), "int")),
        ("Shots faced", fmt(pick(n, "total_faced"), "int")),
    ]
    st.caption(f"**{name}** · pooled playoffs · **(rank)** among all playoff goalies.")
    _show_df(pd.DataFrame(items, columns=["Metric", "Value"]),
                 width="stretch", hide_index=True)

    # Consistency % bar — QNFG%/QG% vs 50, sQS% vs the all-playoff-goalie average
    # sQS%, and NFI SV% vs a simple all-playoff-goalie shots-weighted average
    # save% (16 teams' worth of playoff goalies — no top-N "starter tier" subset).
    _sv_bl = _playoff_sv_baseline(n)
    # League-average playoff sQS% (GP-weighted where GP is available).
    _sqs_bl = np.nan
    if not g.empty and "QG_pct_s" in g.columns:
        _sv = pd.to_numeric(g["QG_pct_s"], errors="coerce")
        _w = pd.to_numeric(g.get("GP"), errors="coerce") if "GP" in g.columns else None
        _mm = _sv.notna() & ((_w > 0) if _w is not None else True)
        if _mm.any():
            _sqs_bl = (float(np.average(_sv[_mm], weights=_w[_mm])) if _w is not None
                       else float(_sv[_mm].mean()))
    if pd.notna(_sv_bl):
        st.markdown(
            f"<div style='color:{_CHART_THIRD}; font-size:0.85rem; margin:0.1rem 0 0.4rem;'>"
            f"<b>Playoff save% baseline</b> (shots-weighted average, all playoff "
            f"goalies) — {_sv_bl * 100:.1f}%. Used as the cutoff for NFI SV%; "
            f"{qg_label} uses the all-playoff-goalie average sQS%"
            + (f" ({_sqs_bl:.0f}%)" if pd.notna(_sqs_bl) else "") + ".</div>",
            unsafe_allow_html=True)
    if any(pd.notna(v) for v in (v_qnfg, v_qg, v_sqs, v_sv)):
        _row = pd.Series({"Season": "Playoffs", "QNFG%": v_qnfg,
                          "QG%": v_qg, qg_label: v_sqs, "NFI SV%": v_sv})
        _goalie_consistency_bar(_row, qg_label, _sv_bl,
                               sqs_baseline=_sqs_bl if pd.notna(_sqs_bl) else None)


# ---------------------------------------------------------------------------
# Trade Analyzer tab — side-by-side player detail data (no charts), up to 5
# ---------------------------------------------------------------------------
TRADE_MAX_PLAYERS = 5


def _render_trade_goalies(playoffs: bool) -> None:
    """Goalie side of the Trade Analyzer — side-by-side goalie detail tables."""
    names = {}
    for _ld in (load_goalie_nfi_by_season, load_qnfs_by_season, load_qs_by_season):
        d = _ld()
        if not d.empty and "goalie_name" in d.columns:
            for gid, nm in zip(d["goalie_id"], d["goalie_name"]):
                if pd.notna(gid) and pd.notna(nm):
                    names[int(gid)] = str(nm)
    if not names:
        st.error("Goalie data not found.")
        return
    gid_list = sorted(names, key=lambda g: names[g])
    st.caption(f"Compare up to {TRADE_MAX_PLAYERS} goalies' detail data side by side "
               + ("(pooled playoff view)." if playoffs else "(no charts)."))
    sel = st.multiselect(
        f"Goalies (max {TRADE_MAX_PLAYERS})", gid_list,
        format_func=lambda g: names.get(g, str(g)),
        max_selections=TRADE_MAX_PLAYERS, key="trade_goalies")
    if not sel:
        st.caption(f"Pick up to {TRADE_MAX_PLAYERS} goalies to compare.")
        return
    qg_starter, qg_scope_suffix, _ = _qg_toggle_state()
    if playoffs:
        for gid in sel:
            _render_goalie_playoff_summary(int(gid), qg_scope_suffix, qg_starter)
        return
    st.caption("Each value shows its **(rank)** — league rank among all goalies "
               "that season (2yr row ranks within the 2-season pool).")
    for gid in sel:
        st.markdown(f"**{names.get(int(gid), str(gid))}**")
        disp, _, _ = _goalie_profile_table(int(gid), qg_scope_suffix, qg_starter)
        if disp.empty:
            st.info("No per-season data available for this goalie.")
        else:
            _show_df(disp, width="stretch", hide_index=True)


def render_trade_analyzer() -> None:
    st.markdown(
        f"<h2 style='color:{PALETTE['text']}; margin-bottom:0.2rem;'>Trade Analyzer</h2>",
        unsafe_allow_html=True,
    )
    season_label, game_type = render_scoped_filters("trade")
    if _block_ref_only(season_label):
        return
    _set_dl_title(None)
    playoffs = game_type == "Playoffs"

    if st.radio("Compare", ["Skaters", "Goalies"], horizontal=True,
                key="trade_mode") == "Goalies":
        _render_trade_goalies(playoffs)
        return

    if playoffs:
        frame, _ = _build_players_frame(season_label, playoffs=True)
        src = (frame[["player_id", "player_name", "position"]]
               if not frame.empty else pd.DataFrame())
    else:
        nfi = load_nfi_player()
        # Most-recent name/position per player, spanning every season (so retired
        # or traded players are still selectable — useful for trade comparisons).
        src = (nfi.sort_values("season").drop_duplicates("player_id", keep="last")
               [["player_id", "player_name", "position"]]
               if not nfi.empty else pd.DataFrame())
    if src.empty:
        st.error("Player data not found.")
        return

    popts = (src.dropna(subset=["player_id"]).drop_duplicates("player_id")
             .sort_values("player_name"))
    pid_list = [int(x) for x in popts["player_id"].tolist()]
    plabel = {int(r.player_id): f"{r.player_name} ({r.position})"
              for r in popts.itertuples()}

    st.caption(f"Compare up to {TRADE_MAX_PLAYERS} players' detail data side by side "
               "(the same numbers as Player Detail — no charts)."
               + (" Pooled playoff view." if playoffs else ""))
    sel = st.multiselect(
        f"Players (max {TRADE_MAX_PLAYERS})", pid_list,
        format_func=lambda i: plabel.get(i, str(i)),
        max_selections=TRADE_MAX_PLAYERS, key="trade_players")
    if not sel:
        st.caption(f"Pick up to {TRADE_MAX_PLAYERS} players to compare.")
        return

    if playoffs:
        for pid in sel:
            _render_player_playoff_summary(frame, int(pid))
        return

    # Data first: per-player detail tables.
    cohort = st.radio("Rank against", ["All skaters", "Same position"],
                      horizontal=True, key="trade_rank_cohort")
    same_pos = cohort != "All skaters"
    _cohort_txt = ("each player's own position group (F vs F, D vs D)"
                   if same_pos else "all skaters")
    st.caption(f"Each value shows **(league / team)** rank — among {_cohort_txt} "
               "league-wide, then within the player's own team that season. "
               "NFI-S/60 (shots against): lowest = #1.")
    for pid in sel:
        st.markdown(f"**{plabel.get(int(pid), str(pid))}**")
        disp, _, _ = _player_profile_table(int(pid), same_pos=same_pos, team="__own__")
        if disp.empty:
            st.info("No per-season data available for this player.")
        else:
            _show_df(disp, width="stretch", hide_index=True)

    # Then the side-by-side comparison charts — one panel per player. Bars = the
    # filter's year; the secondary line image = QG % over time. NFI and xG are
    # split into separate charts (each family read on its own basis) rather
    # than mixed together, matching the single-player drill-in's split.
    _seasons_all = [SEASON_DISPLAY.get(s, s) for s in PROFILE_SEASONS] + ["2yr avg (24-26)"]
    _cmp_yr = _default_qg_year(season_label, _seasons_all)
    _trends, _pv, _zv, _cv, _rtv = {}, {}, {}, {}, {}
    for pid in sel:
        _nm = plabel.get(int(pid), str(pid))
        _tr = _player_trend(int(pid))
        if not _tr.empty:
            _trends[_nm] = _tr
            _pv[_nm] = _player_qg_vals(int(pid), _tr, _cmp_yr)
            _zv[_nm] = _player_zone_vals(int(pid), _tr, _cmp_yr)
            _cv[_nm] = _player_ccg_vals(int(pid), _tr, _cmp_yr)
            _rtv[_nm] = _player_rating_vals(int(pid), _tr, _cmp_yr)
    if _pv:
        _set_dl_title(" vs ".join(_pv.keys()))
        # Same 12-metric Raw+Rel paired set (and Attack/Suppress/Overall order)
        # as the single-player drill-in bars, faceted one panel per player.
        _qg_bar_chart_compare(
            _pv, _cmp_yr, metrics=_QG_BAR_ORDER_NFI,
            caption="**NFI** Quality-Games % vs the **50% baseline** "
                    "(Raw next to its Relative counterpart), one panel per player.",
            dl_name="Trade-QG-bars-NFI", title="NFI Quality Games %")
        _qg_bar_chart_compare(
            _pv, _cmp_yr, metrics=_QG_BAR_ORDER_XG,
            caption="**xG** Quality-Games % vs the "
                    "**50% baseline** (Raw next to its Relative counterpart), one panel "
                    "per player.", dl_name="Trade-QG-bars-xG",
            title="xG Quality Games %")
        # Player Ratings bar — right after QG (column order): Elite Rating + PP
        # Rating on the 50-baseline diverging bar, one panel per player. (Elite
        # Exposure + PK stay year-over-year, in the YoY line graphs / scatter.)
        if any(any(pd.notna(v) for v in rv.values()) for rv in _rtv.values()):
            _qg_bar_chart_compare(
                _rtv, _cmp_yr, metrics=_RATING_BAR_METRICS,
                caption="**Player Ratings** vs the **50 baseline** — Elite Rating (overall "
                        "5v5 value) and PP Rating (power-play value), both 0-100 with 50 = "
                        "positional average, one panel per player.",
                dl_name="Trade-Rating-bars", title="Player Ratings", ydomain=[0, 100])
        # CCG bars — after the QG (NFI + xG) bars, faceted per player.
        if any(any(pd.notna(v) for v in cv.values()) for cv in _cv.values()):
            _ccg_bar_chart_compare(
                _cv, _cmp_yr,
                caption="**CCG** per 60 vs a **0** baseline (CCG/60 = rate; "
                        "Rel-CCG/60 = vs teammates), one panel per player.",
                dl_name="Trade-CCG-bars", title="Chaos Created Goals / 60")
        # Zone Impact bar (OZI/DZI/NZI/TZI, 0-100, 50 = position average) — same
        # metric the drill-in shows, faceted per player.
        if any(any(pd.notna(v) for v in zv.values()) for zv in _zv.values()):
            _qg_bar_chart_compare(
                _zv, _cmp_yr, metrics=_ZONE_BAR_METRICS_ORDER,
                caption="**Zone Impact** index (OZI/DZI/NZI/TZI) vs the "
                        "**50 baseline** (50 = league-average for the position), one panel "
                        "per player.", dl_name="Trade-Zone-bars", title="Zone Impact Index")
    # Year-over-year line graphs behind a toggle (off by default), mirroring the
    # player drill-in — lead with the bars + scatters, reveal the season-by-season
    # lines on demand. Same full metric set as the drill-in (Quality Games, xG,
    # Net-Front Impact, Zone Impact, EDGE), one panel per player.
    if _trends:
        st.checkbox("Show year-over-year graphs", key="trade_show_yoy", value=False)
        if st.session_state.get("trade_show_yoy"):
            _set_dl_title(" vs ".join(_trends.keys()))
            # Quality Games (split NFI / xG by model)
            _qg_line_chart_compare(
                _trends, cols=_QG_LINE_ORDER_NFI,
                caption="**NFI** Quality Games % over time, per player — colour = aspect "
                        "(overall/offense/defense/relative); relative (**Rel**) dashed.",
                dl_name="Trade-QG-line-NFI")
            _qg_line_chart_compare(
                _trends, cols=_QG_LINE_ORDER_XG,
                caption="**xG** Quality Games % over time, per player — colour = "
                        "aspect (overall/offense/defense/relative); relative (**Rel**) dashed.",
                dl_name="Trade-QG-line-xG")
            # xG family
            _trade_line_compare(_trends, ["xGF/60", "xGA/60"],
                "On-ice xG per 60 (xGF/60, xGA/60) over time, per player.",
                "Trade-xG-per60")
            _trade_line_compare(_trends, ["RelxG%", "RelxG-F%", "RelxG-A%"],
                "Relative xG % (RelxG%, RelxG-F%, RelxG-A%) over time, per player.",
                "Trade-RelxG")
            _trade_line_compare(_trends, ["PDOxG"],
                "PDOxG (5v5) — luck net of shot quality — over time, per player.",
                "Trade-PDOxG-line")
            # Net-Front Impact family
            _trade_line_compare(_trends, ["RelNFI%", "RelNFI-A%", "RelNFI-S%"],
                "RelNFI family (RelNFI%, RelNFI-A%, RelNFI-S%) over time, per player.",
                "Trade-RelNFI")
            _trade_line_compare(_trends, ["NFI-A/60", "NFI-S/60"],
                "Raw net-front rate per 60 (NFI-A/60, NFI-S/60) over time, per player.",
                "Trade-NFI-rate")
            _trade_line_compare(_trends, ["NFI%"],
                "NFI% (net-front share) over time, per player.", "Trade-NFI-pct")
            # Zone Impact + zone starts
            _zone_line_chart_compare(_trends)
            _trade_line_compare(_trends, ["OZ Start%", "DZ Start%"],
                "OZ / DZ Start% (5v5 faceoffs, 50 = even) over time, per player.",
                "Trade-ZoneStart")
            # Elite Exposure (part of Player Ratings)
            _trade_line_compare(_trends, ["Elite Exposure%", "Elite Support%", "Elite xGF%"],
                "Elite Exposure over time (Elite Exposure%, Elite Support%, Elite xGF%), per player.",
                "Trade-EliteExposure")
            # EDGE tracking
            _trade_line_compare(_trends, ["EDGE OZ%", "EDGE DZ%"],
                "EDGE Zone-Time % (OZ, DZ) over time, per player.", "Trade-EDGE-zone")
            _trade_line_compare(_trends, ["EDGE Top Speed"],
                "EDGE Top Speed (mph) over time, per player.", "Trade-EDGE-topspeed")
            _trade_line_compare(_trends, ["EDGE Bursts 20+"],
                "EDGE Speed Bursts (20+ mph, season total) over time, per player.",
                "Trade-EDGE-bursts")
            _trade_line_compare(_trends, ["EDGE Distance (mi)"],
                "EDGE Distance Skated (mi) over time, per player.", "Trade-EDGE-dist")

    # Scatters — ONLY the selected trade players (not their whole teams). All
    # five scatter types show; the two xG-based ones (PDO/xG%, NFI%/xG%) render
    # Raw xG% | Rel xG% side by side in one faceted image. Axis convention
    # matches the leaderboard scatters (xG on x, the paired metric on y).
    if sel:
        # Full league-wide frame (unfiltered) drives the axis DOMAINS so a
        # 2-player comparison is placed in real context — the same axis numbers
        # the leaderboard/team scatters use — instead of auto-zooming to just the
        # picked players and exaggerating a small real gap. _sf is the subset
        # actually plotted.
        _full = _team_scatter_frame(season_label or "4yr (2022-2026)")
        _sf = (_full[_full["player_id"].isin([int(p) for p in sel])]
               if not _full.empty else _full)
        st.markdown(f"<h3 style='color:{PALETTE['text']}; margin-top:1.5rem;'>Selected "
                    "Players — Scatters</h3>", unsafe_allow_html=True)
        st.caption("Only the selected players are plotted, but the axes span the full "
                   "league range (same scale as the leaderboard) so a small real gap "
                   "isn't exaggerated. The xG-based scatters show **Raw xG%**, **xG RAPM%** and "
                   "**Rel xG%**; the others have no xG variant." + _RAPM_NOTE)
        _tyl = season_label or "4yr (2022-2026)"
        if {"PDOxG", "xG%", "RelxG%"}.issubset(_sf.columns):
            st.markdown(f"<h4 style='color:{PALETTE['text']}; margin-top:1rem;'>PDOxG vs "
                        "xG%</h4>", unsafe_allow_html=True)
            _trade_rawrel_scatter(_sf, "PDOxG", "PDOxG", "Trade-PDOxG-vs-xG", _full)
        if {"NFI%", "xG%", "RelxG%"}.issubset(_sf.columns):
            st.markdown(f"<h4 style='color:{PALETTE['text']}; margin-top:1rem;'>NFI% vs "
                        "xG%</h4>", unsafe_allow_html=True)
            _trade_rawrel_scatter(_sf, "NFI%", "NFI%", "Trade-NFI-vs-xG", _full)
        # Exposure vs xGF% by matchup difficulty — Elite, then Mid, then Easy,
        # selected players on league-scaled axes.
        for _tier, _lbl in (("elite", "Elite Exposure vs Elite xGF%"),
                            ("mid", "Mid Exposure vs Mid xGF%"),
                            ("easy", "Easy Exposure vs Easy xGF%")):
            st.markdown(f"<h4 style='color:{PALETTE['text']}; margin-top:1rem;'>{_lbl}</h4>",
                        unsafe_allow_html=True)
            _ctx_scatter(_tyl, only_pids=[int(p) for p in sel], tier=_tier)
            st.markdown(f"<h4 style='color:{PALETTE['text']}; margin-top:1rem;'>"
                        f"{_lbl.replace('xGF%', 'RAPM xGF%')}</h4>", unsafe_allow_html=True)
            _ctx_scatter(_tyl, only_pids=[int(p) for p in sel], tier=_tier, rapm=True)
        if {"PDOxG", "NFI%"}.issubset(_sf.columns):
            st.markdown(f"<h4 style='color:{PALETTE['text']}; margin-top:1rem;'>PDOxG vs "
                        "NFI%</h4>", unsafe_allow_html=True)
            _pdo_nfi_scatter(_sf, True, dl_suffix="-trade", domain_df=_full, year_label=_tyl)
        if {"EDGE DZ%", "EDGE OZ%"}.issubset(_sf.columns):
            st.markdown(f"<h4 style='color:{PALETTE['text']}; margin-top:1rem;'>EDGE: "
                        "D-Zone vs O-Zone Time%</h4>", unsafe_allow_html=True)
            _edge_zone_scatter(_sf, True, dl_suffix="-trade", domain_df=_full, year_label=_tyl)
        if {"NZ FO%", "OZ Start%"}.issubset(_sf.columns):
            st.markdown(f"<h4 style='color:{PALETTE['text']}; margin-top:1rem;'>Zone "
                        "Starts: O-Zone Share vs Neutral-Zone Share</h4>", unsafe_allow_html=True)
            _zone_start_scatter(_sf, True, dl_suffix="-trade", domain_df=_full, year_label=_tyl)
        if {"EDGE OZ%", "DZ Start%"}.issubset(_sf.columns):
            st.markdown(f"<h4 style='color:{PALETTE['text']}; margin-top:1rem;'>EZI: "
                        "EDGE O-Zone Time vs D-Zone Starts</h4>", unsafe_allow_html=True)
            _ezi_scatter(_sf, True, dl_suffix="-trade", domain_df=_full, year_label=_tyl)
        if {"EDGE Top Speed", "EDGE Bursts 20+"}.issubset(_sf.columns):
            _edge_speed_scatter(_sf, True, dl_suffix="-trade", domain_df=_full, year_label=_tyl,
                               league_df=_full)


def _trade_rawrel_scatter(df_sel: pd.DataFrame, y_col: str, y_title: str,
                          dl_name: str, full_df: pd.DataFrame = None) -> None:
    """Three SEPARATE scatters for the selected trade players — Raw xG%, xG RAPM%
    and Rel xG%, each its own image with its own download button (previously one
    faceted image; split per user request so each half can be viewed/posted on
    its own). x = the xG measure (raw xG% or RelxG%), y = y_col (PDO or NFI%),
    matching the leaderboard scatters' xG-on-x orientation. full_df (the
    league-wide frame) sets each axis domain so the picked players sit in real
    context rather than auto-zoomed to their own span."""
    import altair as alt
    if df_sel is None or df_sel.empty or not {y_col, "xG%", "RelxG%", "Player"}.issubset(df_sel.columns):
        st.caption("No data for the selected players in this scope.")
        return
    _dom = full_df if (full_df is not None and not full_df.empty) else df_sel
    _ydom = _tight_domain(_dom[y_col].dropna() if y_col in _dom else df_sel[y_col].dropna(),
                          pad_frac=0.15, min_pad=1e-6)
    for meas, col, suf in (("Raw xG%", "xG%", "-raw"), ("xG RAPM%", "xG RAPM%", "-rapm"),
                           ("Rel xG%", "RelxG%", "-rel")):
        rows = [{"Player": r["Player"], "yv": float(r[y_col]), "xv": float(r[col]),
                "_label": str(r["Player"]).split()[-1]}
               for _, r in df_sel.iterrows() if pd.notna(r.get(y_col)) and pd.notna(r.get(col))]
        if not rows:
            continue
        d = pd.DataFrame(rows)
        _xdom = _tight_domain(_dom[col].dropna() if col in _dom else d["xv"],
                              pad_frac=0.15, min_pad=1e-6)
        st.markdown(f"<h5 style='color:{PALETTE['text']}; margin-top:0.6rem;'>{meas}</h5>",
                   unsafe_allow_html=True)
        base = alt.Chart(d).encode(
            x=alt.X("xv:Q", title=meas, scale=alt.Scale(domain=_xdom, zero=False)),
            y=alt.Y("yv:Q", title=y_title, scale=alt.Scale(domain=_ydom, zero=False)))
        pts = base.mark_circle(size=150, opacity=0.8, color=PALETTE["blue"]).encode(
            tooltip=[alt.Tooltip("Player:N"), alt.Tooltip("xv:Q", format=".2f", title=meas),
                     alt.Tooltip("yv:Q", format=".3f", title=y_title)])
        txt = base.mark_text(align="left", dx=8, dy=-4, fontSize=12, fontWeight="bold",
                             color=PALETTE["orange"]).encode(text="_label:N")
        chart = (pts + txt).properties(width=340, height=320)
        _show_chart(chart, dl_name=dl_name + suf, brand_width=340)


# ---------------------------------------------------------------------------
# Referees tab — penalty-call tendencies (league-wide, 2023-24 → 2026-27)
# ---------------------------------------------------------------------------
REF_SEASON_INT = {"2026-27": 20262027, "2025-26": 20252026, "2024-25": 20242025, "2023-24": 20232024}
REF_TYPES = ["Tripping", "Roughing", "Hooking", "Holding", "Slashing", "Interference"]
REF_MIN_GAMES = 40


def _ref_floor(df: pd.DataFrame) -> int:
    """Games a referee needs to be listed: 40, or 20 when only the live season is shown."""
    return 20 if set(df["season"].unique()) == {20262027} else REF_MIN_GAMES


@st.cache_data(show_spinner=False, ttl=3600)
def load_ref_penalties() -> pd.DataFrame:
    """League-wide penalties (2023-24 → 2026-27), exploded to one row per
    (penalty, individual referee). The source `referee` field lists both
    officials comma-joined; we split so each penalty is attributed to both."""
    fp = REPO_ROOT / "Referees" / "output" / "all_teams_penalties_3seasons.csv"
    if not fp.exists():
        return pd.DataFrame()
    df = pd.read_csv(fp)
    df["season"] = df["season"].astype(int)
    df["ref"] = df["referee"].astype(str).str.split(r"\s*,\s*")
    df = df.explode("ref")
    df["ref"] = df["ref"].str.strip()
    return df[df["ref"] != ""].copy()


REF_TEAM_MIN_GAMES = 5   # smaller floor — a ref works any one team only a handful of times


def _ref_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per referee: games, pen/game, home-pen%, per-game type rates."""
    rows = []
    for ref, g in df.groupby("ref"):
        games = g["game_id"].nunique()
        pens = len(g)
        ha = g["home_or_away"]
        home = int((ha == "home").sum())
        away = int((ha == "away").sum())
        row = {"Referee": ref, "Games": games, "Pen/Game": pens / games if games else np.nan,
               "Home Pen%": (home / (home + away) * 100) if (home + away) else np.nan,
               "Away Pen%": (away / (home + away) * 100) if (home + away) else np.nan}
        for t in REF_TYPES:
            row[f"{t}/G"] = (g["penalty_type"] == t).sum() / games if games else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _delta_fmt(avg, dec=2, pct=False):
    """Styler formatter: 'value (±Δ vs avg)'. Keeps the cell numeric (so the
    column still header-sorts on the real value) while appending the bracket."""
    suf = "%" if pct else ""
    def f(x):
        if pd.isna(x):
            return "—"
        return f"{x:.{dec}f}{suf} ({x - avg:+.{dec}f})"
    return f


def _ref_league_avg(df: pd.DataFrame) -> dict:
    """Per-referee table → league-average rate for every metric column,
    computed over referees clearing the min-games floor (mirrors the league
    table's own highlighted LEAGUE AVERAGE row). Shared by the league table
    and the single-referee bar chart so both quote the same number."""
    tbl = _ref_table(df)
    tbl = tbl[tbl["Games"] >= _ref_floor(df)]
    metric_cols = ["Pen/Game", "Home Pen%", "Away Pen%"] + [f"{t}/G" for t in REF_TYPES]
    return {c: float(tbl[c].mean()) for c in metric_cols if c in tbl.columns}


def _ref_bar_chart(ref: str, df: pd.DataFrame, season_label: str,
                   side: str = "All", team: str = None) -> None:
    """One referee's penalty-call rate per game, by type, as grouped bars from a
    0 baseline: a BLUE bar for the referee (darker blue the higher the rate) next
    to an ORANGE comparison-average bar. The comparison is the LEAGUE average with
    no team filter, or the TEAM average (all referees' rate against that team) when
    a team is selected. `side` (All/Home/Away) restricts to penalties on the home/
    away team (no team) or to the team's home/away games (team filtered)."""
    import altair as alt
    order = list(REF_TYPES)   # one group per penalty type (no overall "All" bar)
    sc = side.lower()   # "home" / "away" / "all"

    if team:
        # Team view: penalties called AGAINST the team; side picks the team's
        # home vs away games. Comparison = the team's own average (all refs).
        gscope = df[(df["home_team"] == team) | (df["away_team"] == team)]
        if sc == "home":
            gscope = gscope[gscope["home_team"] == team]
        elif sc == "away":
            gscope = gscope[gscope["away_team"] == team]
        ref_games = gscope[gscope["ref"] == ref]["game_id"].nunique()
        ref_pens = gscope[(gscope["ref"] == ref) & (gscope["penalized_team"] == team)]
        # Team average = POOLED penalties-taken-per-game (matches the per-team
        # Table B's "penalties taken per game"): unique penalties (exploded → /2)
        # over the team's distinct games in scope.
        avg_pens = gscope[gscope["penalized_team"] == team]
        avg_games = gscope["game_id"].nunique()
        avg_label, scope_txt = f"{team} average", f" vs **{team}**"

        def _avg_rate(pt):
            ap = avg_pens if pt is None else avg_pens[avg_pens["penalty_type"] == pt]
            return ((len(ap) / 2) / avg_games) if avg_games else np.nan
    else:
        # League view: every penalty in the referee's games; side picks penalties
        # on the home vs away team.
        dside = df if sc == "all" else df[df["home_or_away"] == sc]
        ref_games = df[df["ref"] == ref]["game_id"].nunique()
        ref_pens = dside[dside["ref"] == ref]
        avg_label, scope_txt = "League average", ""
        # League average = MEAN of each qualifying referee's own per-game rate
        # (refs with >= REF_MIN_GAMES) — the same basis as the league table's
        # highlighted LEAGUE AVERAGE row, so the bar matches the table.
        _ref_g = df.groupby("ref")["game_id"].nunique()
        _qrefs = _ref_g[_ref_g >= _ref_floor(df)].index

        def _avg_rate(pt):
            sub = dside if pt is None else dside[dside["penalty_type"] == pt]
            cnt = sub.groupby("ref").size()
            rates = [cnt.get(r, 0) / _ref_g[r] for r in _qrefs]
            return float(np.mean(rates)) if rates else np.nan

    if not ref_games:
        st.caption(f"{ref} has no games in this selection.")
        return
    rows = []
    for cat in order:
        pt = None if cat == "All" else cat
        rp = ref_pens if pt is None else ref_pens[ref_pens["penalty_type"] == pt]
        rows.append({"Metric": cat, "Series": "This referee",
                     "value": len(rp) / ref_games})
        rows.append({"Metric": cat, "Series": avg_label, "value": _avg_rate(pt)})
    d = pd.DataFrame(rows).dropna(subset=["value"])
    if d.empty:
        st.caption(f"No data for {ref} in this selection.")
        return

    # Both series are shaded light→dark by their rate — referee bars light-blue→
    # navy, average bars light-orange→burnt-orange. A SHARED max (over every bar)
    # drives the darkness, so shade = absolute rate and is comparable across the
    # two colours (a darker bar always means a higher per-game rate).
    _vmax = float(d["value"].max()) if len(d) else 0.0
    def _col(r):
        t = (r["value"] / _vmax) if _vmax > 0 else 0.0
        t = min(max(t, 0.0), 1.0)
        if r["Series"] == "This referee":
            return _hex_lerp("#BCD0E2", PALETTE["text"], t)   # light blue → navy
        # light orange → the original brand orange; a tight range so the fade is
        # subtle (the light end is already a fairly saturated orange, not a pale
        # peach) — keeps all average bars clearly in the brand-orange family.
        return _hex_lerp("#FFB88F", PALETTE["orange"], t)
    d["color"] = d.apply(_col, axis=1)
    _series_order = ["This referee", avg_label]

    # Legend labels: the blue swatch is the referee; the orange swatch is the
    # comparison average (league or team). The chart's own legend carries the
    # colour key, so the caption no longer spells the colours out.
    _avg_leg = "League average" if not team else f"{team} average"
    _leg_relabel = {"This referee": ref, avg_label: _avg_leg}
    d["Legend"] = d["Series"].map(_leg_relabel)
    _leg_order = [ref, _avg_leg]

    _side_txt = "" if sc == "all" else f" — {side} only"
    st.caption(f"**{ref}**{scope_txt} — penalty calls per game by type{_side_txt}. "
               "Each penalty type shows this referee next to the "
               f"{'league' if not team else team} average; darker shading = a higher rate.")
    _base = alt.Chart(d).encode(
        x=alt.X("Metric:N", sort=order,
                scale=alt.Scale(paddingInner=0.35, paddingOuter=0.2),
                axis=alt.Axis(labelAngle=0, title=None, labelFontWeight="bold")),
        # paddingInner=0 → the referee bar and the average bar in each group touch
        # (no gap); the gap between penalty types comes from the x band padding.
        xOffset=alt.XOffset("Series:N", sort=_series_order,
                            scale=alt.Scale(paddingInner=0.0, paddingOuter=0.0)),
        y=alt.Y("value:Q", title="Per game", scale=alt.Scale(zero=True)))
    bars = _base.mark_bar().encode(
        color=alt.Color("color:N", scale=None, legend=None),   # per-datum blue gradient
        tooltip=[alt.Tooltip("Metric:N"), alt.Tooltip("Legend:N", title=""),
                 alt.Tooltip("value:Q", format=".2f", title="Per game")])
    # Invisible layer whose sole job is to render a 2-swatch colour legend (the
    # bars use per-datum hex fills for the gradient, which can't emit a legend).
    _leg = alt.Chart(pd.DataFrame({"Legend": _leg_order})).mark_square(opacity=0).encode(
        color=alt.Color("Legend:N", sort=_leg_order,
                        scale=alt.Scale(domain=_leg_order,
                                        range=[PALETTE["blue"], PALETTE["orange"]]),
                        legend=alt.Legend(orient="top", title=None, symbolType="square",
                                          symbolSize=160, labelFontSize=12)))
    _ttl = f"{ref}{(' vs ' + team) if team else ''}"
    _ttl += f"{('' if sc == 'all' else ' (' + side + ')')} — Penalty Calls per Game — {season_label}"
    chart = alt.layer(bars, _leg).resolve_scale(color="independent").properties(
        title=alt.TitleParams(text=_ttl, color=PALETTE["text"], fontSize=13))
    _dl = f"Ref-bars-{ref.replace(' ', '-')}{('-' + team) if team else ''}{('' if sc == 'all' else '-' + side)}"
    _show_chart(chart, dl_name=_dl)


def _render_ref_league(df: pd.DataFrame, season_label: str):
    """League-wide referee table. The top row is the highlighted LEAGUE AVERAGE
    (plain values); every referee cell shows its value with an inline
    (± vs league average) bracket. Click a referee's row to drill into their
    penalty-call bar chart below. Returns the clicked referee's name, or None."""
    tbl = _ref_table(df)
    tbl = tbl[tbl["Games"] >= _ref_floor(df)].copy()
    if tbl.empty:
        st.info(f"No referees meet the {_ref_floor(df)}-game floor for this view.")
        return None
    metric_cols = ["Pen/Game", "Home Pen%", "Away Pen%"] + [f"{t}/G" for t in REF_TYPES]
    avg = _ref_league_avg(df)
    pct_cols = {"Home Pen%", "Away Pen%"}

    tbl = tbl.sort_values("Pen/Game", ascending=False).reset_index(drop=True)

    def _plain(v, c):
        if pd.isna(v):
            return "—"
        dec = 1 if c in pct_cols else 2
        return f"{v:.{dec}f}{'%' if c in pct_cols else ''}"

    def _val(v, c):
        if pd.isna(v):
            return "—"
        dec = 1 if c in pct_cols else 2
        return f"{v:.{dec}f}{'%' if c in pct_cols else ''} ({v - avg[c]:+.{dec}f})"

    # Highlighted league-average row first (plain values, no bracket), then refs.
    rows = [{"Referee": "LEAGUE AVERAGE", "Games": f"{int(tbl['Games'].sum()):,}",
             **{c: _plain(avg[c], c) for c in metric_cols}}]
    for _, r in tbl.iterrows():
        rows.append({"Referee": r["Referee"], "Games": f"{int(r['Games']):,}",
                     **{c: _val(r[c], c) for c in metric_cols}})
    disp = pd.DataFrame(rows, columns=["Referee", "Games"] + metric_cols)

    def _bold_avg(row):
        is_avg = row["Referee"] == "LEAGUE AVERAGE"
        return [f"font-weight:700; color:{PALETTE['blue']};" if is_avg else "" for _ in row]

    st.caption(
        "For every referee, the number in brackets is that referee "
        "**(± vs the league average)** — e.g. Pen/Game `7.92 (+1.06)` means 1.06 more "
        "penalties per game than the league-average referee. Home Pen% = share of a "
        "referee's penalties assessed to the home team."
    )
    st.caption("Click a referee's row to see their penalty-call bar chart below.")
    _event = _show_df(disp.style.apply(_bold_avg, axis=1), width="stretch", hide_index=True,
                      on_select="rerun", selection_mode="single-row", key="ref_league_tbl")
    _sel = getattr(getattr(_event, "selection", None), "rows", None)
    if _sel and 0 <= _sel[0] < len(disp):
        _clicked = disp["Referee"].iloc[_sel[0]]
        if _clicked != "LEAGUE AVERAGE":
            return _clicked
    return None


def _render_ref_team(df: pd.DataFrame, season_label: str, team: str):
    """Per-team view: (A) what each referee calls AGAINST this team — every rate
    (overall and per penalty type) carries a two-sided bracket (Δ vs league avg /
    Δ vs that ref's own average); (B) the team's penalties-taken per game by type,
    each with a (Δ vs league avg) bracket."""
    dft = df[(df["home_team"] == team) | (df["away_team"] == team)].copy()
    games_T = dft["game_id"].nunique()
    if games_T == 0:
        st.info(f"No referee data for {team} in this view.")
        return
    distinct_games = df["game_id"].nunique()
    against = dft[dft["penalized_team"] == team]          # penalties on this team

    # League baseline = average penalties against a single team per game. df is
    # exploded (one row per referee → every penalty twice), so unique penalties =
    # rows / 2, and team-games = 2 × distinct games. Per type, restrict the count.
    def _league_base(ptype=None):
        sub = df if ptype is None else df[df["penalty_type"] == ptype]
        return (len(sub) / 2) / (2 * distinct_games) if distinct_games else np.nan
    L_overall = _league_base()
    L_type = {t: _league_base(t) for t in REF_TYPES}

    # Per-referee baselines over the FULL scope (all teams). A ref's total rows /
    # (2 × games) = their average penalties against a single team per game.
    ref_games_all = df.groupby("ref")["game_id"].nunique()
    ref_base_overall = (df.groupby("ref").size() / (2 * ref_games_all)).to_dict()
    ref_type_counts = df.groupby(["ref", "penalty_type"]).size().to_dict()

    def _two_sided(rate, lg, ref_own):
        if pd.isna(rate):
            return "—"
        own = f"{rate - ref_own:+.2f}" if pd.notna(ref_own) else "—"
        return f"{rate:.2f} ({rate - lg:+.2f} / {own})"

    # ---- Table A: referees in TEAM's games ----
    st.markdown(f"**Referees in {team}'s games — penalties called against {team}**")
    rate_col = f"Pen/G vs {team}"
    rows = []
    for ref, g in dft.groupby("ref"):
        games_RT = g["game_id"].nunique()
        if games_RT < REF_TEAM_MIN_GAMES:
            continue
        ag = against[against["ref"] == ref]
        rate = len(ag) / games_RT
        g_ref = ref_games_all.get(ref, np.nan)
        rec = {"Referee": ref, "Games": int(games_RT), "_sort": rate,
               rate_col: _two_sided(rate, L_overall, ref_base_overall.get(ref))}
        for t in REF_TYPES:
            rt = (ag["penalty_type"] == t).sum() / games_RT
            rb_t = (ref_type_counts.get((ref, t), 0) / (2 * g_ref)
                    if pd.notna(g_ref) and g_ref else np.nan)
            rec[f"{t}/G"] = _two_sided(rt, L_type[t], rb_t)
        rows.append(rec)

    if not rows:
        st.info(f"No referee worked ≥{REF_TEAM_MIN_GAMES} games involving {team} "
                "in this view.")
    else:
        ta = pd.DataFrame(rows).sort_values("_sort", ascending=False)
        if ta.empty:
            st.info(f"No referee worked ≥{REF_TEAM_MIN_GAMES} games involving {team}.")
        else:
            cols = ["Referee", "Games", rate_col] + [f"{t}/G" for t in REF_TYPES]
            st.caption(
                "Each cell is `rate (Δ vs league average / Δ vs that referee's own "
                "average)`. **First bracket number:** how this referee's rate against "
                f"{team} compares to the league-wide average rate against any team. "
                "**Second number:** how it compares to that same referee's own average "
                f"rate against all teams — positive means the referee calls more against "
                f"{team} than they normally do."
            )
            st.caption("Click a referee's row to see their Home/Away bar chart vs "
                      f"{team} below.")
            ta_disp = ta[cols].reset_index(drop=True)
            _event = _show_df(ta_disp, width="stretch", hide_index=True,
                              on_select="rerun", selection_mode="single-row",
                              key=f"ref_team_tbl_{team}")
            _sel = getattr(getattr(_event, "selection", None), "rows", None)

    # ---- Table B: TEAM penalties taken per game by type ----
    st.markdown(f"**{team} penalties taken per game**")
    brows = []
    for t in REF_TYPES:
        rate = ((against["penalty_type"] == t).sum() / 2) / games_T
        lt = L_type[t]
        brows.append({"Penalty": t,
                      "Per game": f"{rate:.2f} ({rate - lt:+.2f})" if pd.notna(lt) else f"{rate:.2f}"})
    rate_all = (len(against) / 2) / games_T
    brows.append({"Penalty": "All penalties",
                  "Per game": f"{rate_all:.2f} ({rate_all - L_overall:+.2f})"
                  if pd.notna(L_overall) else f"{rate_all:.2f}"})
    st.caption(
        "Each cell is `rate (Δ vs league average)` — a positive bracket means "
        f"{team} takes more of that penalty per game than a league-average team."
    )
    _show_df(pd.DataFrame(brows), width="stretch", hide_index=True)

    if rows and not ta.empty and _sel and 0 <= _sel[0] < len(ta_disp):
        return ta_disp["Referee"].iloc[_sel[0]]
    return None


# ============================================================================ #
# Goal Anatomy — NHL EDGE per-goal tracking (2023-24+). Raw counts only.
# Built by GoalTracking/scripts (01 fetch → 02 features → 03 aggregate).
# ============================================================================ #
_GA_DIR = REPO_ROOT / "Data" / "goal_tracking_by_season"
GA_SEASON_INT = {"2026-27": 20262027, "2025-26": 20252026,
                 "2024-25": 20242025, "2023-24": 20232024}
GA_INT_LABEL = {v: k for k, v in GA_SEASON_INT.items()}
GA_GROUPS = {
    "Scoring": [("goals", "Goals"), ("contested_goals", "Defender on him"),
                ("wide_open_goals", "Wide open"), ("avg_space_ft", "Avg space (ft)"),
                ("rush_goals", "Rush"), ("one_timer_goals", "One-timers"),
                ("screened_goals", "Screened"), ("rebound_goals", "Rebounds"),
                ("tip_goals", "Tips")],
    "Playmaking": [("tracked_passes_to_goals", "Goal-play passes"),
                   ("impact_passes", "Impact passes"), ("assists_3rd_4th", "3rd/4th assists"),
                   ("low_impact_official_assists", "Low-impact assists"),
                   ("cross_slot_passes", "Cross-slot passes"),
                   ("zone_entry_passes", "Zone-entry passes")],
    "Net front": [("hd_presence", "HD presence"), ("goals", "Goals")],
    "Defending": [("man_scored", "His man scored"), ("pass_allowed", "Pass allowed"),
                  ("closest_at_release", "Closest at release")],
}
GA_GOALIE_COLS = [("goals_against", "Goals against"), ("screened_ga", "Screened"),
                  ("rush_ga", "Rush"), ("one_timer_ga", "One-timers"),
                  ("cross_slot_ga", "Cross-slot"), ("rebound_ga", "Rebounds"),
                  ("tip_ga", "Tips"), ("wide_open_ga", "Wide open"),
                  ("clean_look_ga", "Clean look")]
GA_TEAM_COLS = [("goals", "Goals"), ("rush", "Rush"), ("one_timer", "One-timers"),
                ("screened", "Screened"), ("rebound", "Rebounds"), ("cross_slot", "Cross-slot"),
                ("tips", "Tips"), ("contested", "Defender on him"), ("wide_open", "Wide open"),
                ("avg_space_ft", "Avg space (ft)")]


@st.cache_data(show_spinner=False, ttl=3600)
def load_goal_anatomy(kind: str) -> pd.DataFrame:
    fp = _GA_DIR / f"agg_{kind}.csv"
    if not fp.exists():
        return pd.DataFrame()
    df = pd.read_csv(fp)
    df["season"] = df["season"].astype(int)
    return df


def _ga_seasons(season_label: str, game_type: str):
    """Global Season filter → tracking seasons (coverage 2023-24+) and a note."""
    if game_type == "Playoffs":
        return sorted(GA_SEASON_INT.values()), "all playoffs 2024–2026 with tracking"
    key = SEASON_KEY.get(season_label)
    if season_label in GA_SEASON_INT:
        return [GA_SEASON_INT[season_label]], season_label
    if key == "pooled_2yr":
        return [20242025, 20252026], "2024-25 + 2025-26"
    if key in ("ref_pooled", "pooled"):
        return [20232024, 20242025, 20252026], "2023-24 to 2025-26 (tracking starts 2023-24)"
    return [], ""


def _ga_pool(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Sum raw counts over the selected seasons; average space is goal-weighted."""
    if df.empty:
        return df
    d = df.copy()
    w = "goals" if "goals" in d.columns else None
    if "avg_space_ft" in d.columns and w:
        d["_sp"] = d["avg_space_ft"].fillna(0) * d[w].fillna(0)
    num = [c for c in d.columns if c not in by + ["season", "game_type", "name", "team",
                                                   "avg_space_ft", "side"]
           and pd.api.types.is_numeric_dtype(d[c])]
    d = d.sort_values("season")
    out = d.groupby(by, as_index=False).agg(
        **{c: (c, "sum") for c in num},
        **({"name": ("name", "last")} if "name" in d.columns else {}),
        **({"team": ("team", "last")} if "team" in d.columns and "team" not in by else {}))
    if "_sp" in out.columns:
        out["avg_space_ft"] = np.where(out[w] > 0, out["_sp"] / out[w].where(out[w] > 0), np.nan)
        out = out.drop(columns="_sp")
    return out


def render_goal_anatomy() -> None:
    st.markdown(
        f"<h2 style='color:{PALETTE['text']}; margin-bottom:0.2rem;'>Goal Anatomy</h2>",
        unsafe_allow_html=True)
    season_label, game_type = render_scoped_filters("goal_anatomy")
    _set_dl_title(None)
    seasons, note = _ga_seasons(season_label, game_type)
    if not seasons:
        st.info(f"Goal tracking isn't available for **{season_label}** (NHL EDGE tracking "
                "starts in 2023-24). Pick 2023-24 or later, or a pooled view.")
        return
    gt = "playoff" if game_type == "Playoffs" else "regular"
    st.markdown(
        f"<p style='color:{PALETTE['text_secondary']}; font-size:0.85rem; font-style:italic; "
        f"max-width:62rem;'>How every goal was built, from NHL EDGE player &amp; puck tracking "
        f"(~8 seconds before each goal, 10 frames/sec). <b>Raw counts</b>, {note}. "
        "Empty-net goals excluded. Tracking only exists for goals, so these describe goal "
        "plays only — not every shot or every shift.</p>", unsafe_allow_html=True)

    view = st.radio("Who", ["Players", "Goalies", "Teams"], horizontal=True,
                    key="ga_view", label_visibility="collapsed")
    if view == "Players":
        df = load_goal_anatomy("players")
        df = df[df["season"].isin(seasons) & (df["game_type"] == gt)]
        df = _ga_pool(df, ["player_id"])
        c0, c1, c2 = st.columns([1.2, 1.6, 1.0])
        with c0:
            grp = st.selectbox("Stat group", list(GA_GROUPS), key="ga_group")
        with c1:
            q = st.text_input("Search a player", key="ga_search")
        with c2:
            tms = ["All"] + sorted(df["team"].dropna().unique().tolist()) if not df.empty else ["All"]
            tm = st.selectbox("Team", tms, key="ga_team")
        cols = GA_GROUPS[grp]
        if q:
            df = df[df["name"].str.contains(q, case=False, na=False)]
        if tm != "All":
            df = df[df["team"] == tm]
        show = df[["name", "team"] + [c for c, _ in cols if c in df.columns]].rename(
            columns={"name": "Player", "team": "Team", **dict(cols)})
        sort_col = cols[0][1]
        show = show[show[sort_col] > 0] if sort_col in show.columns else show
        show = show.sort_values(sort_col, ascending=False)
        fmt = {"Avg space (ft)": "{:.1f}"}
        _show_df(show.style.format(fmt, na_rep="—"), width="stretch", hide_index=True, height=560)
        st.caption({
            "Scoring": "**Defender on him** = nearest defender within 5 ft when the shot was "
                       "released. **Wide open** = nearest defender 10+ ft away. **Avg space** = "
                       "average distance to the nearest defender at release. **Rush** = puck "
                       "entered the offensive zone ≤4 s before the shot. **One-timer** = shot "
                       "within 0.1 s of receiving a pass. **Screened** = a skater in the "
                       "shot lane. **Rebound** = within 3 s of a team-mate's shot.",
            "Playmaking": "**Goal-play passes** = tracked passes in the sequence before a "
                          "goal. **Impact passes** = those that moved the play (zone entry, "
                          "breakout, cross-slot, big lateral pass, or a jump in shot danger). "
                          "**3rd/4th assists** = impact passes from the 3rd or 4th player back "
                          "in the chain (never on the scoresheet). **Low-impact assists** = "
                          "official assists where the tracked pass did none of those things.",
            "Net front": "**HD presence** = goals by a team-mate (not his own) where he was "
                         "standing in the high-danger area (home plate) when the shot was released.",
            "Defending": "**His man scored** = he was the defender closest to the scorer "
                         "through the last 1.5 s before the shot (within 15 ft on average). "
                         "**Pass allowed** = he was the defender closest to the passer when "
                         "the pass to the scorer was made. **Closest at release** = nearest "
                         "defender to the shooter at the moment of the shot.",
        }[grp])
    elif view == "Goalies":
        df = load_goal_anatomy("goalies")
        df = _ga_pool(df[df["season"].isin(seasons) & (df["game_type"] == gt)], ["goalie_id"])
        show = df[["name", "team"] + [c for c, _ in GA_GOALIE_COLS if c in df.columns]].rename(
            columns={"name": "Goalie", "team": "Team", **dict(GA_GOALIE_COLS)})
        _show_df(show.sort_values("Goals against", ascending=False), width="stretch",
                 hide_index=True, height=560)
        st.caption("How the goals a goalie allowed were built (raw counts). **Wide open** = "
                   "shooter had no defender within 10 ft at release. **Clean look** = no screen, "
                   "rush, rebound, cross-slot pass or tip, and shot from outside the home-plate "
                   "area: the goals a goalie would most expect to stop.")
    else:
        df = load_goal_anatomy("teams")
        df = df[df["season"].isin(seasons) & (df["game_type"] == gt)]
        side = st.radio("Side", ["Goals for", "Goals against"], horizontal=True, key="ga_side")
        df = _ga_pool(df[df["side"] == ("for" if side == "Goals for" else "against")], ["team"])
        show = df[["team"] + [c for c, _ in GA_TEAM_COLS if c in df.columns]].rename(
            columns={"team": "Team", **dict(GA_TEAM_COLS)})
        _show_df(show.sort_values("Goals", ascending=False).style.format(
            {"Avg space (ft)": "{:.1f}"}, na_rep="—"), width="stretch", hide_index=True, height=560)


def _render_player_goal_anatomy(pid: int) -> None:
    """Player profile: per-season Goal Anatomy counts with (league rank)."""
    df = load_goal_anatomy("players")
    if df.empty:
        st.info("Goal tracking data not found.")
        return
    df = df[df["game_type"] == "regular"]
    me = df[df["player_id"] == int(pid)].sort_values("season", ascending=False)
    if me.empty:
        st.info("No tracked goal plays for this player (tracking covers 2023-24 onward).")
        return
    cols = []
    for g in GA_GROUPS.values():
        for c, lbl in g:
            if c not in [x for x, _ in cols] and c in df.columns:
                cols.append((c, lbl))
    rows = []
    for _, r in me.iterrows():
        lg = df[df["season"] == r["season"]]
        row = {"Season": GA_INT_LABEL.get(int(r["season"]), str(r["season"]))}
        for c, lbl in cols:
            v = r[c]
            if pd.isna(v):
                row[lbl] = "—"; continue
            lower = c in ("man_scored", "pass_allowed", "closest_at_release",
                          "low_impact_official_assists")
            if c == "avg_space_ft":
                row[lbl] = f"{v:.1f}"
            else:
                rk = int((lg[c] > v).sum() + 1) if not lower else None
                row[lbl] = f"{int(v)} ({rk})" if rk and v > 0 else f"{int(v)}"
        rows.append(row)
    st.caption("**Goal Anatomy** (NHL EDGE goal tracking, regular season) — raw counts, "
               "**(rank)** league-wide that season. Defending counts are shown without a "
               "rank (more isn't better, and they grow with ice time). Definitions are on "
               "the Goal Anatomy tab.")
    _show_df(pd.DataFrame(rows), width="stretch", hide_index=True)


def _render_team_goal_anatomy(team: str, playoffs: bool) -> None:
    """Team profile: per-season goals for / against by type (raw counts)."""
    df = load_goal_anatomy("teams")
    if df.empty:
        st.info("Goal tracking data not found.")
        return
    df = df[(df["team"] == team) & (df["game_type"] == ("playoff" if playoffs else "regular"))]
    if df.empty:
        st.info("No tracked goals for this team in this scope (tracking covers 2023-24 onward).")
        return
    for side, lbl in (("for", "Goals for"), ("against", "Goals against")):
        d = df[df["side"] == side].sort_values("season", ascending=False)
        show = d[["season"] + [c for c, _ in GA_TEAM_COLS if c in d.columns]].rename(
            columns={**dict(GA_TEAM_COLS)})
        show.insert(0, "Season", show.pop("season").map(lambda s: GA_INT_LABEL.get(int(s), str(s))))
        st.caption(f"**{lbl}** — how they were built (raw counts)")
        _show_df(show.style.format({"Avg space (ft)": "{:.1f}"}, na_rep="—"),
                 width="stretch", hide_index=True)
    st.caption("Definitions are on the Goal Anatomy tab. Empty-net goals excluded.")


def render_referees() -> None:
    st.markdown(
        f"<h2 style='color:{PALETTE['text']}; margin-bottom:0.2rem;'>Referees</h2>",
        unsafe_allow_html=True,
    )
    season_label, game_type = render_scoped_filters("referees")
    _set_dl_title(None)
    # The Referees tab reads the SHARED global Season filter (the same one shown on
    # every tab).
    # Referee data only exists 2023-24+, so it supports the single seasons it has
    # plus its own "3yr (Referees only)" pool; for any other selection (2022-23,
    # 2yr, 4yr, Playoffs) it shows a "not available" notice.
    if game_type == "Playoffs":
        st.info("Referee data covers regular-season games only — switch Game type "
                "to Regular Season.")
        return
    # Map the global selection to referee seasons. Coverage is 2023-24+; the 2yr
    # pool (2024-25 + 2025-26) and the 3yr Referees pool are both inside coverage,
    # while 2022-23 and the 4yr pool include years with no referee data.
    if season_label == REF_ONLY_LABEL:
        _sel = {REF_SEASON_INT[s] for s in ("2023-24", "2024-25", "2025-26")}
    elif SEASON_KEY.get(season_label) == "pooled_2yr":
        _sel = {REF_SEASON_INT["2024-25"], REF_SEASON_INT["2025-26"]}
    elif season_label in REF_SEASON_INT:
        _sel = {REF_SEASON_INT[season_label]}
    else:
        st.info(f"Referee data isn't available for **{season_label}** "
                "(coverage is 2023-24 onward). Pick a single season from 2023-24 on, "
                f"the 2yr pool, or **{REF_ONLY_LABEL}** in the Season filter up top.")
        return

    df = load_ref_penalties()
    if df.empty:
        st.error("Referee data not found "
                 "(`Referees/output/all_teams_penalties_3seasons.csv`).")
        return
    df = df[df["season"].isin(_sel)]
    if df.empty:
        st.info("No referee data for this selection.")
        return

    st.markdown(
        f"<p style='color:{PALETTE['text_secondary']}; font-size:0.85rem; font-style:italic; "
        f"max-width:62rem;'>Each game has two referees and the NHL doesn't publish which "
        "official called a given penalty — so these are the penalty environment in games each "
        "referee worked (with a partner), not penalties personally assigned.</p>",
        unsafe_allow_html=True,
    )

    teams = sorted({t for t in set(df["home_team"]) | set(df["away_team"])
                    if isinstance(t, str) and len(t) == 3})
    _refs_all = sorted(df["ref"].dropna().unique().tolist())
    c0, c1, c2 = st.columns([1.6, 0.9, 1.1])
    with c0:
        ref_pick = st.selectbox(
            "Find a referee", _refs_all, index=None, placeholder="", key="refs_search",
            help="Type to search by name; pick one to see their penalty-call chart.")
    with c1:
        side_sel = st.radio("Home / Away", ["All", "Home", "Away"], horizontal=True,
                            key="refs_side",
                            help="Filters the drill-in bar chart. With no team, Home/Away = "
                                 "penalties on the home vs away team. With a team, = the "
                                 "team's home vs away games.")
    with c2:
        team_sel = st.selectbox("Team", ["All teams"] + teams, key="refs_team")

    if ref_pick:
        st.session_state["_ref_drill"] = ref_pick

    if team_sel == "All teams":
        _clicked = _render_ref_league(df, season_label)
    else:
        _clicked = _render_ref_team(df, season_label, team_sel)
    if _clicked:
        st.session_state["_ref_drill"] = _clicked

    _drill = st.session_state.get("_ref_drill")
    if _drill and _drill not in _refs_all:
        _drill = None
        st.session_state["_ref_drill"] = None
    if _drill:
        st.markdown("---")
        _h, _b = st.columns([4, 1])
        with _h:
            st.markdown(f"### {_drill}")
        with _b:
            st.button("✕ Clear", key="refs_drill_clear",
                      on_click=lambda: st.session_state.update(
                          _ref_drill=None, refs_search=None))
        _set_dl_title(_drill)
        _team_arg = None if team_sel == "All teams" else team_sel
        _ref_bar_chart(_drill, df, season_label, side=side_sel, team=_team_arg)


# ---------------------------------------------------------------------------
# Global sidebar (Season + Game type — apply to every tab)
# ---------------------------------------------------------------------------
POOLED_4YR_LABEL = "4yr (2022-2026)"


def render_scoped_filters(scope: str, show_situation: bool = False) -> tuple[str, str]:
    """Season + game-type filters rendered INSIDE each tab (next to that tab's own
    filters), but kept GLOBAL: every tab writes to and reads from the same shared
    session_state, so changing the season on one tab changes it everywhere. Each
    tab gets its own widget keys (Streamlit renders every tab each run, so a single
    shared key would collide); on_change callbacks push the pick to the shared keys
    and each run pre-seeds this scope's widgets from them to stay in sync.

    Playoffs only ship the pooled view (single-playoff-year samples are too small),
    so when Playoffs is selected the Season box is locked to the 4-year pooled view,
    with the user's regular-season pick preserved for when they switch back."""
    st.session_state.setdefault("g_game_type", "Regular Season")
    st.session_state.setdefault("g_season_pick", "2026-27")   # live season is the default view
    _gt_key, _ss_key = f"g_gt_{scope}", f"g_ssn_{scope}"
    # Pre-seed this scope's widgets from the shared value (before instantiation).
    st.session_state[_gt_key] = st.session_state["g_game_type"]
    is_playoffs = st.session_state["g_game_type"] == "Playoffs"
    if not is_playoffs:
        st.session_state[_ss_key] = st.session_state["g_season_pick"]
    season_opts = list(SEASON_KEY.keys())

    def _sync_gt():
        st.session_state["g_game_type"] = st.session_state[_gt_key]

    def _sync_ssn():
        st.session_state["g_season_pick"] = st.session_state[_ss_key]

    _sit_key = f"g_sit_{scope}"

    def _sync_sit():
        st.session_state["g_situation"] = st.session_state[_sit_key]

    if show_situation:
        st.session_state.setdefault("g_situation", "5v5")
        st.session_state[_sit_key] = st.session_state["g_situation"]
        cols = st.columns([1.2, 1.7, 1.5])
    else:
        cols = st.columns([1.2, 2.4])
    c1, c2 = cols[0], cols[1]
    with c1:
        if is_playoffs:
            st.selectbox("Season", season_opts,
                         index=season_opts.index(POOLED_4YR_LABEL),
                         disabled=True, key=f"g_ssn_locked_{scope}")
            season = POOLED_4YR_LABEL
        else:
            season = st.selectbox("Season", season_opts, key=_ss_key,
                                  on_change=_sync_ssn)
    with c2:
        game_type = st.radio("Game type", ["Regular Season", "Playoffs"],
                             horizontal=True, key=_gt_key, on_change=_sync_gt)
    if show_situation:
        with cols[2]:
            _sit_help = ("Filters shot maps and the 'Sit' metric columns "
                         "(PP=5v4+5v3+4v3, PK=4v5+3v5+3v4). NFI/QG/Zone stay 5v5."
                         if scope != "goalies" else
                         "Filters the goalie shot map by situation "
                         "(PP=5v4+5v3+4v3, PK=4v5+3v5+3v4). "
                         "Leaderboard metrics stay at their native scope.")
            st.selectbox("Situation", list(SITUATION_BUCKETS), key=_sit_key,
                         on_change=_sync_sit, help=_sit_help)
    if game_type == "Playoffs":
        st.caption("Playoffs pool all seasons (2022-23 → 2024-25); the Season filter "
                   "is locked to the pooled view. Season & game type apply to all tabs.")
    else:
        st.caption("Season and game type apply across all tabs.")
    return season, game_type


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
# ---- URL-persisted UI state -------------------------------------------------
# session_state is per-session, so a Cloud redeploy (i.e. every push) or a plain
# browser refresh wipes it and silently snaps the user's picks back to defaults:
# the metric-family pills revert to "Quality Games" and the Box Score columns
# vanish with no explanation. Mirroring the few selections that matter into the
# query string fixes that — the browser tab keeps its URL across a redeploy, so
# the picks come back with it. It also makes a filtered view shareable by link.
_QP_KEYS = {                      # session_state key -> short query-param name
    "players_display_seg": "fam",
    "g_season_pick": "ssn",
    "g_game_type": "gt",
    "g_situation": "sit",
}


def _qp_restore() -> None:
    """Seed session_state from the URL, once per session and before any widget
    using these keys is instantiated. Values are validated, so a hand-edited or
    stale URL can never crash the app — bad values are simply ignored."""
    if st.session_state.get("_qp_loaded"):
        return
    st.session_state["_qp_loaded"] = True
    qp = st.query_params
    valid = {
        "players_display_seg": set(PLAYER_FAMILY_COLS),
        "g_season_pick": set(SEASON_KEY),
        "g_game_type": {"Regular Season", "Playoffs"},
        "g_situation": set(SITUATION_BUCKETS),
    }
    for sk, pk in _QP_KEYS.items():
        if pk not in qp:
            continue
        if sk == "players_display_seg":
            picked = [v for v in qp.get_all(pk) if v in valid[sk]]
            if picked:
                st.session_state[sk] = picked
        elif qp[pk] in valid[sk]:
            st.session_state[sk] = qp[pk]


def _qp_save() -> None:
    """Write the current picks back to the URL. Only writes on an actual change
    — reassigning identical values would churn the URL every rerun."""
    qp = st.query_params
    for sk, pk in _QP_KEYS.items():
        if sk not in st.session_state:
            continue
        val = st.session_state[sk]
        if sk == "players_display_seg":
            new = list(val or [])
            if list(qp.get_all(pk)) != new:
                if new:
                    qp[pk] = new
                elif pk in qp:
                    del qp[pk]
        elif qp.get(pk) != str(val):
            qp[pk] = str(val)


def main() -> None:
    st.set_page_config(
        page_title="HockeyROI — NHL Impact Analytics",
        page_icon="🏒",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_css()
    _qp_restore()      # restore picks from the URL before any widget is built
    # The Vega "···" actions menu is KEPT — its "Save as PNG"/"Save as SVG" is now
    # how a chart is downloaded (rendered client-side in the browser, so it costs
    # the server nothing; the brand is baked into every chart's spec so the saved
    # image carries it). Fullscreen (expand) is also kept. Only Streamlit's OWN
    # native chart-hover toolbar button (aria-label="Show data") stays hidden — it
    # renders the chart's full source DataFrame as a table, including every column
    # passed to alt.Chart(d) even when only 2-4 are actually plotted, so hovering
    # never exposes more than what's drawn. Scoped to charts; st.dataframe toolbars
    # are untouched.
    _css = (
        "[data-testid='stElementContainer']:has([data-testid='stVegaLiteChart']) "
        "button[aria-label='Show data']{display:none !important;}"
    )
    st.markdown(f"<style>{_css}</style>", unsafe_allow_html=True)
    render_header()
    st.markdown("<div style='margin-bottom:0.5rem;'></div>", unsafe_allow_html=True)

    # The Season + Game-type filter now lives at the top of each tab (rendered by
    # render_scoped_filters), grouped with that tab's own filters but kept in sync
    # across tabs — rather than a standalone row above the tabs.
    (player_list_tab, goalie_list_tab,
     trade_tab, teams_tab, ga_tab, refs_tab, meth_tab) = st.tabs(TAB_LABELS)
    with player_list_tab:
        render_players()
    with goalie_list_tab:
        render_goalies()
    with trade_tab:
        render_trade_analyzer()
    with teams_tab:
        render_teams()
    with ga_tab:
        render_goal_anatomy()
    with refs_tab:
        render_referees()
    with meth_tab:
        render_methodology()

    render_footer()
    _qp_save()         # mirror the picks back into the URL


if __name__ == "__main__":
    main()
