"""
STRATUM-F1 — Interactive Strategy Dashboard

A Streamlit UI for exploring the "Strategy Cliff" and the pit-window
optimizer's recommendations for a chosen driver and decision lap.

Run with:
    streamlit run dashboard.py
"""

import logging
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Ensure project root is importable when launched via `streamlit run`.
_PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT_ROOT))

from src.ingestion.load_session import load_race_session
from src.canonical.build_race_state import build_race_state
from src.features.strategy_features import add_strategy_features
from src.simulation.tyre_model import TyreDegradationModel
from src.simulation.optimizer import PitWindowOptimizer, StrategyCandidate
from src.llm.prompt_builder import StrategyPromptBuilder
from src.llm.grounding import check_answer, sim_output, withheld_message
from src.llm.reasoner import get_reasoner, LLMUnavailableError

logging.basicConfig(level=logging.WARNING)

st.set_page_config(page_title="STRATUM-F1 Strategy", page_icon="🏎️", layout="wide")


# ──────────────────────────────────────────────────────────────
# Design tokens & helpers
# ──────────────────────────────────────────────────────────────
# Official F1 tyre colours — used only where compound identity carries
# meaning (the cliff lines and the stint swatches), never as decoration.
TYRE_COLORS = {
    "SOFT": "#ef4136",
    "MEDIUM": "#f3c414",
    "HARD": "#e7e7ea",
    "INTERMEDIATE": "#3aa655",
    "WET": "#2f80ed",
}
RED = "#e10600"
GRID = "#20242b"
MUTED = "#8b919c"

APP_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@500;600&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

:root{
  --ink:#0e1117; --surface:#15181e; --line:#242932; --text:#e9eaec; --muted:#8b919c; --red:#e10600;
}
html, body, [class*="css"], .stMarkdown{ font-family:'IBM Plex Sans',sans-serif; }

/* trim default chrome */
#MainMenu, footer {visibility:hidden;}
header[data-testid="stHeader"]{background:transparent;}
.block-container{padding-top:1.4rem; padding-bottom:4rem; max-width:1040px;}

/* wordmark */
.hero h1{font-weight:600; font-size:1.45rem; letter-spacing:-.01em; margin:0; color:var(--text);}
.hero p{color:var(--muted); font-size:.95rem; line-height:1.5; margin:.4rem 0 0; max-width:60ch;}
.hero-rule{height:1px; background:var(--line); margin-top:16px;}

/* context line */
.ctx{display:flex; flex-wrap:wrap; margin:16px 0 2px; font-size:.84rem; color:var(--muted);}
.ctx span{padding:0 14px; border-left:1px solid var(--line);}
.ctx span:first-child{padding-left:0; border-left:none;}
.ctx .v{color:var(--text);}

/* section headers — hairline rule carries the separation */
.sec{font-weight:600; font-size:1.05rem; color:var(--text);
  margin:34px 0 2px; padding-top:18px; border-top:1px solid var(--line);}
.sub{color:var(--muted); font-size:.88rem; line-height:1.5; margin:0 0 12px; max-width:72ch;}

/* recommendation — the one place red and scale are spent */
.rec{background:var(--surface); border-left:2px solid var(--red);
  padding:16px 20px; margin:6px 0 2px;}
.rec .k{color:var(--muted); font-size:.82rem;}
.rec .v{font-family:'IBM Plex Mono',monospace; font-weight:600; font-size:2.1rem;
  color:var(--text); line-height:1.1; margin:.1rem 0 .55rem;}
.rec .meta{display:flex; flex-wrap:wrap; gap:4px 28px; margin-top:.6rem;
  font-size:.88rem; color:var(--muted);}
.rec .meta .v2{color:var(--text); font-family:'IBM Plex Mono',monospace;}

/* compound stint swatches */
.cmp{display:inline-flex; align-items:center; flex-wrap:wrap; gap:16px;}
.cmp .t{display:inline-flex; align-items:center; gap:7px; font-size:.9rem; color:var(--text);}
.cmp .t i{width:9px; height:9px; border-radius:2px; display:inline-block;}

/* risk — a coloured word, no pill */
.risk{font-weight:600;}
.risk.low{color:#49b265;} .risk.med{color:#d8a60a;} .risk.high{color:var(--red);}

/* stat row — hairline dividers, no boxes */
.stats{display:flex; flex-wrap:wrap; margin:8px 0;}
.stat{flex:1 1 150px; padding:2px 22px; border-left:1px solid var(--line);}
.stat:first-child{padding-left:0; border-left:none;}
.stat .k{color:var(--muted); font-size:.82rem;}
.stat .v{font-family:'IBM Plex Mono',monospace; font-weight:600; font-size:1.55rem;
  color:var(--text); margin-top:3px; line-height:1.1;}
.stat .cs{color:var(--muted); font-size:.8rem; margin-top:3px;}

/* undercut verdict — left rule encodes the call */
.callout{padding:12px 16px; margin:4px 0; font-size:.92rem; line-height:1.55;
  color:var(--text); background:var(--surface); border-left:2px solid var(--line);}
.callout.go{border-left-color:#49b265;}
.callout.hold{border-left-color:#d8a60a;}
.callout b{font-weight:600;}

/* empty state */
.empty{padding:6px 0;}
.empty h2{font-weight:600; font-size:1.15rem; color:var(--text); margin:0 0 6px;}
.empty p{color:var(--muted); font-size:.92rem; line-height:1.6; max-width:62ch; margin:0;}

/* sidebar */
section[data-testid="stSidebar"]{background:#0b0d12; border-right:1px solid var(--line);}

/* controls */
button[data-baseweb="tab"]{font-weight:500;}
.stButton>button{border-radius:4px; font-weight:600;}
</style>
"""


def compound_swatch(comp: str) -> str:
    col = TYRE_COLORS.get(comp.upper(), MUTED)
    return f'<span class="t"><i style="background:{col}"></i>{comp.title()}</span>'


def risk_word(risk: float) -> str:
    if risk < 0.15:
        cls, label = "low", "Low"
    elif risk < 0.30:
        cls, label = "med", "Medium"
    else:
        cls, label = "high", "High"
    return f'<span class="risk {cls}">{label} risk</span> ({risk:.2f})'


def section(title: str, sub: str | None = None) -> None:
    st.markdown(f'<div class="sec">{title}</div>', unsafe_allow_html=True)
    if sub:
        st.markdown(f'<div class="sub">{sub}</div>', unsafe_allow_html=True)


def render_stats(items: list[dict]) -> None:
    """items: dicts with k (label), v (value) and optional cs (caption)."""
    html = ['<div class="stats">']
    for it in items:
        cs = f'<div class="cs">{it["cs"]}</div>' if it.get("cs") else ""
        html.append(
            f'<div class="stat"><div class="k">{it["k"]}</div>'
            f'<div class="v">{it["v"]}</div>{cs}</div>'
        )
    html.append("</div>")
    st.markdown("".join(html), unsafe_allow_html=True)


def style_fig(fig: go.Figure, height: int = 380) -> go.Figure:
    """Apply the shared, quiet chart styling."""
    fig.update_layout(
        template="plotly_dark",
        height=height,
        margin=dict(l=8, r=8, t=24, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Sans, sans-serif", color=MUTED, size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#15181e", bordercolor="#242932", font_size=12),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}


# ──────────────────────────────────────────────────────────────
# Cached data pipeline
# ──────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading race data & fitting tyre model…")
def load_pipeline(year: int, gp: str):
    """Load, enrich, and fit the tyre model for a race. Cached per race."""
    race_id = f"{year}_{gp.replace(' ', '_').lower()}"
    session_data = load_race_session(year=year, gp=gp)
    race_state = build_race_state(session_data, race_id=race_id)
    enriched = add_strategy_features(race_state)

    tyre_model = TyreDegradationModel()
    tyre_model.fit_from_race_data(enriched)
    return enriched, tyre_model


def candidates_to_frame(candidates: list[StrategyCandidate]) -> pd.DataFrame:
    """Render a list of strategy candidates as a display DataFrame."""
    rows = []
    for c in candidates:
        rows.append(
            {
                "Stops": len(c.pit_laps),
                "Pit Laps": ", ".join(map(str, c.pit_laps)),
                "Compounds": " → ".join(c.compounds),
                "Δ vs Best (s)": round(c.time_delta, 2),
                "Proj. Finish": f"P{c.expected_finish:.0f}",
                "Risk": round(c.risk, 3),
            }
        )
    return pd.DataFrame(rows)


def cliff_figure(tyre_model: TyreDegradationModel, compounds, max_age: int = 45) -> go.Figure:
    ages = list(range(0, max_age + 1))
    fig = go.Figure()
    for comp in compounds:
        ys = [tyre_model.degradation(comp, a) for a in ages]
        fig.add_trace(
            go.Scatter(
                x=ages, y=ys, mode="lines", name=comp,
                line=dict(color=TYRE_COLORS.get(comp, MUTED), width=3, shape="spline"),
                hovertemplate=f"<b>{comp}</b><br>Age %{{x}} laps<br>+%{{y:.2f}}s<extra></extra>",
            )
        )
    style_fig(fig, height=400)
    fig.update_xaxes(title_text="Tyre age (laps)")
    fig.update_yaxes(title_text="Lap-time penalty (s)")
    return fig


def finish_figure(positions) -> go.Figure:
    counts = pd.Series(positions).value_counts(normalize=True).sort_index()
    pos = [int(p) for p in counts.index]
    prob = [float(v) * 100 for v in counts.values]
    colors = [RED if p <= 3 else "#343a44" for p in pos]
    fig = go.Figure(
        go.Bar(
            x=[f"P{p}" for p in pos], y=prob, marker_color=colors,
            marker_line_width=0,
            hovertemplate="%{x}<br>%{y:.1f}%<extra></extra>",
        )
    )
    style_fig(fig, height=260)
    fig.update_yaxes(title_text="probability (%)")
    return fig


# ──────────────────────────────────────────────────────────────
# Shell: CSS, hero, sidebar
# ──────────────────────────────────────────────────────────────
st.markdown(APP_CSS, unsafe_allow_html=True)
st.markdown(
    '<div class="hero">'
    "<h1>STRATUM-F1</h1>"
    "<p>Race-strategy decisions from the fitted tyre model, the Strategy Cliff "
    "and the pit-window optimizer.</p>"
    "</div>"
    '<div class="hero-rule"></div>',
    unsafe_allow_html=True,
)

st.sidebar.markdown("#### STRATUM-F1")
st.sidebar.caption("Strategic telemetry reasoning for Formula 1")
st.sidebar.divider()

year = st.sidebar.number_input("Season", min_value=2018, max_value=2025, value=2024)
gp = st.sidebar.text_input("Grand Prix", value="Singapore")
driver = st.sidebar.text_input("Driver (3-letter code)", value="NOR").upper()
decision_lap = st.sidebar.number_input("Decision Lap", min_value=1, value=20)
max_stops = st.sidebar.radio("Max stops", options=[1, 2], index=1, horizontal=True)
st.sidebar.divider()
run = st.sidebar.button("Run Analysis", type="primary", use_container_width=True)

# Clicking any other button re-runs this page with `run` False, so remember that
# this race was analysed. Changing a setting goes back to the start.
analysed = (year, gp, driver, decision_lap, max_stops)
if run:
    st.session_state["analysed"] = analysed
if st.session_state.get("analysed") != analysed:
    st.markdown(
        '<div class="empty">'
        "<h2>Set up a race</h2>"
        "<p>Choose the season, Grand Prix, driver and decision lap in the sidebar, "
        "then run the analysis. STRATUM loads the telemetry, fits the tyre-degradation "
        "model, and optimizes the pit window.</p>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.stop()

# ──────────────────────────────────────────────────────────────
# Run the pipeline
# ──────────────────────────────────────────────────────────────
try:
    enriched, tyre_model = load_pipeline(year, gp)
except Exception as exc:  # noqa: BLE001 - surface any load failure to the UI
    st.error(f"Failed to load race data: {exc}")
    st.stop()

if driver not in set(enriched["driver"].unique()):
    st.error(
        f"Driver '{driver}' not found in {year} {gp}. "
        f"Available: {', '.join(sorted(enriched['driver'].unique()))}"
    )
    st.stop()

total_laps = int(enriched["lap"].max())
optimizer = PitWindowOptimizer(race_state=enriched, tyre_model=tyre_model)
optimal = optimizer.find_optimal(
    driver=driver, decision_lap=int(decision_lap), max_stops=int(max_stops), top_n=5
)
best = optimal.get("best_overall", [None])[0]

if best is None:
    st.warning("No viable strategy found for this driver/lap (race may end soon).")
    st.stop()

# ── Context line ─────────────────────────────────────────────
st.markdown(
    '<div class="ctx">'
    f'<span><span class="v">{year} {gp} Grand Prix</span></span>'
    f'<span>Driver <span class="v">{driver}</span></span>'
    f'<span>Lap <span class="v">{int(decision_lap)} / {total_laps}</span></span>'
    f'<span>Max <span class="v">{int(max_stops)}</span> stops</span>'
    "</div>",
    unsafe_allow_html=True,
)

# ── Headline recommendation — the one bold moment ────────────
swatches = "".join(compound_swatch(c) for c in best.compounds)
st.markdown(
    '<div class="rec">'
    '<div class="k">Recommended strategy</div>'
    f'<div class="v">{len(best.pit_laps)}-stop</div>'
    f'<div class="cmp">{swatches}</div>'
    '<div class="meta">'
    f'<span>Pit lap <span class="v2">{", ".join(map(str, best.pit_laps))}</span></span>'
    f'<span>Projected finish <span class="v2">P{best.expected_finish:.0f}</span></span>'
    f"<span>{risk_word(best.risk)}</span>"
    "</div></div>",
    unsafe_allow_html=True,
)

# ── Monte-Carlo outlook ──────────────────────────────────────
dist = optimizer.simulate_finish_distribution(
    driver=driver,
    decision_lap=int(decision_lap),
    pit_laps=best.pit_laps,
    stint_compounds=best.compounds,
)
section(
    "Monte-Carlo outlook",
    f"Simulated finish P{dist['mean_finish']:.1f} "
    f"(likely range P{dist['p10']}–P{dist['p90']}) for the recommended strategy.",
)
render_stats(
    [
        {"k": "Win", "v": f"{dist['p_win'] * 100:.0f}%"},
        {"k": "Podium", "v": f"{dist['p_podium'] * 100:.0f}%"},
        {"k": "Points", "v": f"{dist['p_points'] * 100:.0f}%"},
    ]
)
st.plotly_chart(finish_figure(dist["positions"]), use_container_width=True,
                theme=None, config=PLOTLY_CONFIG)

# ── Rival undercut check ─────────────────────────────────────
section("Undercut check", "Pitting now vs. holding against the car ahead.")
uc = optimizer.evaluate_undercut(driver, int(decision_lap))
if uc.get("verdict") == "N/A":
    st.markdown(
        f'<div class="callout">{uc.get("reason", "No undercut target.")}</div>',
        unsafe_allow_html=True,
    )
else:
    gap_txt = f"{uc['gap_s']:.1f}s" if uc.get("gap_s") is not None else "n/a"
    if uc["verdict"] == "UNDERCUT":
        st.markdown(
            '<div class="callout go">'
            f"<b>Undercut on {uc['rival']} is ON</b> — pitting now onto "
            f"<b>{uc['new_compound']}</b> nets ~<b>{uc['net_s']:.1f}s</b> over "
            f"{uc['response_laps']} laps (fresh-tyre gain {uc['undercut_gain_s']:.1f}s "
            f"vs a {gap_txt} gap)."
            "</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="callout hold">'
            f"<b>Hold vs {uc['rival']}</b> — the undercut gains only "
            f"{uc['undercut_gain_s']:.1f}s, not enough to clear the {gap_txt} gap "
            f"(net {uc['net_s']:.1f}s)."
            "</div>",
            unsafe_allow_html=True,
        )

# ── The Strategy Cliff ───────────────────────────────────────
section(
    "The Strategy Cliff",
    "Cumulative lap-time penalty as tyres age. The steep upturn is the cliff, "
    "where staying out stops paying off.",
)
compounds_present = [
    c for c in ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"]
    if c in set(enriched["compound"].dropna().unique())
]
if not compounds_present:
    compounds_present = ["SOFT", "MEDIUM", "HARD"]
st.plotly_chart(cliff_figure(tyre_model, compounds_present, max_age=45),
                use_container_width=True, theme=None, config=PLOTLY_CONFIG)

with st.expander("Fitted tyre model parameters"):
    st.dataframe(tyre_model.summary(), use_container_width=True)

# ── Optimizer projections ────────────────────────────────────
section("Optimizer projections", "Top-ranked pit strategies for the chosen decision lap.")
tab1, tab2 = st.tabs(["1-Stop", "2-Stop"])
with tab1:
    one_stop = optimal.get("1_stop", [])
    if one_stop:
        st.dataframe(candidates_to_frame(one_stop), use_container_width=True, hide_index=True)
    else:
        st.caption("No viable 1-stop strategies.")
with tab2:
    two_stop = optimal.get("2_stop", [])
    if two_stop:
        st.dataframe(candidates_to_frame(two_stop), use_container_width=True, hide_index=True)
    else:
        st.caption("No 2-stop strategies evaluated.")

# ── Race briefing + live reasoning ───────────────────────────
section("AI strategist", "A grounded briefing of the data above, checked against the simulation before it's shown.")
builder = StrategyPromptBuilder(race_state=enriched, tyre_model=tyre_model)
prompt = builder.build_prompt(
    driver=driver,
    lap=int(decision_lap),
    candidates_1_stop=optimal.get("1_stop", []),
    candidates_2_stop=optimal.get("2_stop", []),
    best_overall=best,
)

with st.expander("View the race briefing sent to the model"):
    st.markdown(prompt)

if st.button("Ask the AI Strategist", use_container_width=True, type="primary"):
    try:
        reasoner = get_reasoner()
        # Not streamed: nothing is shown until it's checked against the simulation.
        with st.spinner("Asking the strategist, then checking the answer…"):
            result = reasoner.reason(prompt)
            check = check_answer(
                result.text, sim_output(optimal, enriched, driver, int(decision_lap))
            )
        if check:
            st.markdown(result.text)
        else:
            st.warning(withheld_message(check))
        if result.input_tokens is not None:
            st.caption(
                f"Model: {result.model} · {result.input_tokens} in / "
                f"{result.output_tokens} out tokens"
            )
    except LLMUnavailableError as exc:
        st.warning(
            f"Live reasoning unavailable: {exc}\n\n"
            "For the free Gemini backend, get a key at "
            "https://aistudio.google.com/apikey and set `GEMINI_API_KEY`."
        )
    except Exception as exc:  # noqa: BLE001
        st.error(f"Reasoning call failed: {exc}")
