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
from src.llm.reasoner import get_reasoner, LLMUnavailableError

logging.basicConfig(level=logging.WARNING)

st.set_page_config(page_title="STRATUM-F1 Strategy", page_icon="🏎️", layout="wide")


# ──────────────────────────────────────────────────────────────
# Design tokens & helpers
# ──────────────────────────────────────────────────────────────
# Official-style F1 tyre colours, used across chips and charts.
TYRE_COLORS = {
    "SOFT": "#ff3b3b",
    "MEDIUM": "#ffd23b",
    "HARD": "#eaecef",
    "INTERMEDIATE": "#43b02a",
    "WET": "#1e88e5",
}
GRID = "#232833"
MUTED = "#9aa0ab"

APP_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Chakra+Petch:wght@600;700&display=swap');

:root{
  --f1-red:#e10600; --bg:#0e1117; --panel:#161a22; --panel-2:#1d2230;
  --line:#2a2f3a; --text:#f5f6f8; --muted:#9aa0ab;
}
html, body, [class*="css"]{ font-family:'Inter',sans-serif; }

/* trim default chrome for a cleaner canvas */
#MainMenu, footer {visibility:hidden;}
header[data-testid="stHeader"]{background:transparent;}
.block-container{padding-top:1.1rem; padding-bottom:3rem; max-width:1180px;}

/* hero */
.hero{
  position:relative; border-radius:16px; padding:22px 26px; margin-bottom:6px;
  background:
     radial-gradient(1100px 140px at 0% 0%, rgba(225,6,0,.28), transparent 62%),
     linear-gradient(135deg,#1b2030 0%, #11141c 62%);
  border:1px solid var(--line); overflow:hidden;
}
.hero::before{content:""; position:absolute; left:0; top:0; bottom:0; width:6px; background:var(--f1-red);}
.hero h1{font-family:'Chakra Petch',sans-serif; font-size:2.0rem; margin:0; letter-spacing:.5px; color:var(--text);}
.hero p{color:var(--muted); margin:.35rem 0 0; font-size:.95rem;}
.hero .tag{display:inline-block; margin-top:.7rem; font-size:.7rem; letter-spacing:.14em;
  text-transform:uppercase; color:#ff6a5a; border:1px solid rgba(225,6,0,.4);
  border-radius:999px; padding:3px 11px;}

/* context strip */
.context{display:flex; gap:10px; flex-wrap:wrap; margin:12px 0 2px;}
.context .pill{font-size:.8rem; color:var(--text); background:var(--panel);
  border:1px solid var(--line); border-radius:999px; padding:4px 12px;}
.context .pill b{color:var(--muted); font-weight:500; margin-right:4px;}

/* section titles */
.sec{display:flex; align-items:center; gap:.55rem; margin:1.7rem 0 .35rem;
  font-weight:700; font-size:1.08rem; color:var(--text);}
.sec .dot{width:8px;height:8px;border-radius:50%;background:var(--f1-red);
  box-shadow:0 0 10px rgba(225,6,0,.7);}
.sub{color:var(--muted); font-size:.85rem; margin:0 0 .7rem;}

/* cards */
.cards{display:flex; gap:14px; flex-wrap:wrap; margin:.2rem 0;}
.card{flex:1 1 150px; background:linear-gradient(180deg,var(--panel-2),var(--panel));
  border:1px solid var(--line); border-radius:14px; padding:14px 16px;
  position:relative; overflow:hidden;}
.card .lbl{font-size:.7rem; letter-spacing:.12em; text-transform:uppercase; color:var(--muted);}
.card .val{font-family:'Chakra Petch',sans-serif; font-size:1.65rem; font-weight:700;
  margin-top:4px; color:var(--text); line-height:1.15;}
.card .cs{font-size:.76rem; color:var(--muted); margin-top:3px;}
.card.accent::after{content:""; position:absolute; left:0; top:0; bottom:0; width:4px; background:var(--f1-red);}

/* recommendation banner */
.banner{background:linear-gradient(135deg, rgba(225,6,0,.17), rgba(225,6,0,.02));
  border:1px solid rgba(225,6,0,.35); border-radius:16px; padding:18px 22px; margin:.2rem 0;}
.banner .eyebrow{font-size:.7rem; letter-spacing:.17em; text-transform:uppercase;
  color:#ff6a5a; font-weight:700;}
.banner .big{font-family:'Chakra Petch',sans-serif; font-size:2.05rem; font-weight:700; margin:.05rem 0 .35rem;}
.banner .row{display:flex; gap:22px; flex-wrap:wrap; align-items:center; margin-top:.5rem;
  color:var(--muted); font-size:.9rem;}
.banner .row b{color:var(--text);}

/* chips */
.chip{display:inline-flex; align-items:center; gap:7px; font-size:.78rem; font-weight:600;
  padding:4px 11px; border-radius:999px; border:1px solid var(--line);
  background:var(--panel); margin-right:7px; color:var(--text);}
.chip .d{width:9px;height:9px;border-radius:50%;}

/* badges */
.badge{font-size:.72rem; font-weight:700; padding:4px 11px; border-radius:999px; letter-spacing:.03em;}
.badge.low{background:rgba(67,176,42,.15); color:#6fd04f; border:1px solid rgba(67,176,42,.4);}
.badge.med{background:rgba(255,210,59,.14); color:#ffd23b; border:1px solid rgba(255,210,59,.4);}
.badge.high{background:rgba(225,6,0,.16); color:#ff5a54; border:1px solid rgba(225,6,0,.45);}

/* probability bars */
.pbar{height:7px; border-radius:999px; background:var(--line); margin-top:9px; overflow:hidden;}
.pbar > span{display:block; height:100%; border-radius:999px;
  background:linear-gradient(90deg,var(--f1-red),#ff7a6b);}

/* callout (undercut) */
.callout{border-radius:14px; padding:14px 18px; margin:.2rem 0; font-size:.92rem; line-height:1.5;
  border:1px solid var(--line); background:var(--panel);}
.callout.go{border-color:rgba(67,176,42,.45); background:rgba(67,176,42,.08);}
.callout.hold{border-color:rgba(255,210,59,.35); background:rgba(255,210,59,.06);}
.callout b{color:var(--text);}

/* sidebar */
section[data-testid="stSidebar"]{background:#0b0e14; border-right:1px solid var(--line);}
section[data-testid="stSidebar"] .stButton>button{border-radius:10px; font-weight:700;}

/* tabs & buttons */
button[data-baseweb="tab"]{font-weight:600;}
.stButton>button{border-radius:10px; font-weight:600;}
</style>
"""


def compound_chip(comp: str) -> str:
    col = TYRE_COLORS.get(comp.upper(), MUTED)
    return f'<span class="chip"><span class="d" style="background:{col}"></span>{comp}</span>'


def risk_badge(risk: float) -> str:
    if risk < 0.15:
        cls, label = "low", "LOW"
    elif risk < 0.30:
        cls, label = "med", "MEDIUM"
    else:
        cls, label = "high", "HIGH"
    return f'<span class="badge {cls}">RISK {label} · {risk:.2f}</span>'


def section(title: str, sub: str | None = None) -> None:
    st.markdown(f'<div class="sec"><span class="dot"></span>{title}</div>', unsafe_allow_html=True)
    if sub:
        st.markdown(f'<div class="sub">{sub}</div>', unsafe_allow_html=True)


def render_cards(items: list[dict]) -> None:
    """items: dicts with lbl, val, optional cs (caption) and accent (bool)."""
    html = ['<div class="cards">']
    for it in items:
        ac = " accent" if it.get("accent") else ""
        cs = f'<div class="cs">{it["cs"]}</div>' if it.get("cs") else ""
        html.append(
            f'<div class="card{ac}"><div class="lbl">{it["lbl"]}</div>'
            f'<div class="val">{it["val"]}</div>{cs}</div>'
        )
    html.append("</div>")
    st.markdown("".join(html), unsafe_allow_html=True)


def render_prob_cards(items: list[tuple[str, float]]) -> None:
    """items: (label, percent 0-100) with a progress bar fill."""
    html = ['<div class="cards">']
    for lbl, pct in items:
        pct = max(0.0, min(100.0, pct))
        html.append(
            f'<div class="card"><div class="lbl">{lbl}</div>'
            f'<div class="val">{pct:.0f}%</div>'
            f'<div class="pbar"><span style="width:{pct:.0f}%"></span></div></div>'
        )
    html.append("</div>")
    st.markdown("".join(html), unsafe_allow_html=True)


def style_fig(fig: go.Figure, height: int = 380) -> go.Figure:
    """Apply the shared dark F1 chart styling."""
    fig.update_layout(
        template="plotly_dark",
        height=height,
        margin=dict(l=12, r=12, t=28, b=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#cfd3db", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#1d2230", bordercolor="#2a2f3a", font_size=12),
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
    colors = ["#e10600" if p <= 3 else "#39414f" for p in pos]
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
    "<h1>STRATUM&#8209;F1 · Race Strategy</h1>"
    "<p>Fit the tyre-degradation model, read the Strategy Cliff, and optimize the pit window.</p>"
    '<span class="tag">Strategic Telemetry Reasoning for Formula 1</span>'
    "</div>",
    unsafe_allow_html=True,
)

st.sidebar.markdown("### 🏎️ STRATUM-F1")
st.sidebar.caption("Strategic Telemetry Reasoning for Formula 1")
st.sidebar.divider()

year = st.sidebar.number_input("Season", min_value=2018, max_value=2025, value=2024)
gp = st.sidebar.text_input("Grand Prix", value="Singapore")
driver = st.sidebar.text_input("Driver (3-letter code)", value="NOR").upper()
decision_lap = st.sidebar.number_input("Decision Lap", min_value=1, value=20)
max_stops = st.sidebar.radio("Max stops", options=[1, 2], index=1, horizontal=True)
st.sidebar.divider()
run = st.sidebar.button("Run Analysis", type="primary", use_container_width=True)

if not run:
    st.markdown(
        '<div class="banner" style="border-color:var(--line); '
        'background:linear-gradient(135deg, rgba(255,255,255,.04), transparent);">'
        '<div class="eyebrow" style="color:var(--muted)">Getting started</div>'
        '<div class="big" style="font-size:1.35rem">Set up a race in the sidebar</div>'
        '<p style="color:var(--muted); margin:.3rem 0 0; font-size:.92rem; line-height:1.55;">'
        "Choose the season, Grand Prix, driver and decision lap, then press "
        "<b style='color:#f5f6f8'>Run Analysis</b>. STRATUM loads the telemetry, fits the "
        "tyre-degradation model, and optimizes the pit window.</p>"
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

# ── Context strip ────────────────────────────────────────────
st.markdown(
    '<div class="context">'
    f'<span class="pill"><b>Driver</b>{driver}</span>'
    f'<span class="pill"><b>Race</b>{year} {gp} GP</span>'
    f'<span class="pill"><b>Decision lap</b>{int(decision_lap)} / {total_laps}</span>'
    f'<span class="pill"><b>Max stops</b>{int(max_stops)}</span>'
    "</div>",
    unsafe_allow_html=True,
)

# ── Headline recommendation banner ───────────────────────────
chips = "".join(compound_chip(c) for c in best.compounds)
st.markdown(
    '<div class="banner">'
    '<div class="eyebrow">Recommended strategy</div>'
    f'<div class="big">{len(best.pit_laps)}-STOP</div>'
    f"<div>{chips}</div>"
    '<div class="row">'
    f'<span>Pit lap(s): <b>{", ".join(map(str, best.pit_laps))}</b></span>'
    f"<span>Projected finish: <b>P{best.expected_finish:.0f}</b></span>"
    f"<span>{risk_badge(best.risk)}</span>"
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
    f"Simulated finish <b>P{dist['mean_finish']:.1f}</b> "
    f"(likely range P{dist['p10']}–P{dist['p90']}) for the recommended strategy.",
)
render_prob_cards(
    [
        ("Win probability", dist["p_win"] * 100),
        ("Podium probability", dist["p_podium"] * 100),
        ("Points probability", dist["p_points"] * 100),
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
    "The Strategy Cliff 📉",
    "Cumulative lap-time penalty as tyres age. The steep upturn is the cliff — "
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
section("Optimizer projections 🧮", "Top-ranked pit strategies for the chosen decision lap.")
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
section("AI Strategist 🤖", "A grounded briefing of the data above, and the model's call.")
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
        # Stream the recommendation token-by-token as the model generates it.
        st.write_stream(reasoner.stream_reason(prompt))
        result = reasoner.last_result
        if result and result.input_tokens is not None:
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
