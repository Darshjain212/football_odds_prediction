"""streamlit run dashboard/app.py"""
import json
import sys
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.storage.database import Archive  # noqa: E402

R = ROOT / "results"
read = lambda name: pd.read_csv(R / name) if (R / name).exists() else None

NAMES = {"A": "Model A: team-only Dixon-Coles",
         "B": "Model B: Dixon-Coles + rolling player stats",
         "C": "Model C: Dixon-Coles + latent player form",
         "Baseline": "Baseline: historical frequencies",
         "Market": "Market: closing average odds"}
named = lambda df, col="model": df.assign(**{col: df[col].map(NAMES).fillna(df[col])})

st.set_page_config(page_title="Football Forecasting Engine", layout="wide")
st.title("Football Forecasting Engine")
st.caption("Probability forecasts for research. Not betting advice.")
fc = Archive(ROOT / "data/processed/forecasts.db").read()
fc["kickoff"] = pd.to_datetime(fc.kickoff, utc=True, format="ISO8601")
upcoming = fc[fc.kickoff > pd.Timestamp.now(tz="UTC")].sort_values("published_at").drop_duplicates(
    "match_id", keep="last").sort_values("kickoff")
upcoming = named(upcoming, "model_name")
tabs = st.tabs(["Upcoming", "Model vs market", "Season", "Performance", "Archive", "Players"])

with tabs[0]:
    if upcoming.empty:
        st.info("No upcoming forecasts yet. Run the update pipeline with current data.")
    else:
        st.dataframe(upcoming[["kickoff", "home", "away", "p_home", "p_draw", "p_away",
                               "model_name", "published_at"]], hide_index=True)

with tabs[1]:
    st.subheader("Backtest: each model against the market")
    mk = read("market.csv")
    if mk is None:
        st.warning("Not yet compared with the market: the backtest had no closing odds.")
    else:
        st.dataframe(named(mk), hide_index=True)
        st.caption("Difference in log loss: below zero favours the model. "
                   "An interval containing zero means no clear difference.")
    st.subheader("Upcoming matches")
    m = upcoming.dropna(subset=["odds_home"]).copy()
    if m.empty:
        st.info("No market odds recorded for upcoming matches.")
    else:
        q = 1 / m[["odds_home", "odds_draw", "odds_away"]]
        q = q.div(q.sum(axis=1), axis=0)
        for k, col in zip(["home", "draw", "away"], q):
            m[f"{k}_gap"] = m[f"p_{k}"] - q[col]
            m[f"market_{k}"] = q[col]
        st.dataframe(m[["home", "away", "model_name", "p_home", "market_home", "home_gap", "p_draw",
                        "market_draw", "draw_gap", "p_away", "market_away", "away_gap"]],
                     hide_index=True)
        st.caption("A disagreement is an observation, not evidence of an edge.")

with tabs[2]:
    t = read("season_forecast.csv")
    if t is None:
        st.info("Run the pipeline to create the season forecast.")
    else:
        meta = json.loads((R / "season_meta.json").read_text())
        if meta["stale"]:
            st.warning(f"Built from old data. Last result used: {meta['last_result'][:10]}")
        st.write(f"Simulated with **{NAMES[meta['model']]}**")
        st.caption(f"{meta['simulations']:,} simulations, created {meta['created_at'][:16]} UTC")
        st.dataframe(t[["team", "title", "top4", "relegation", "expected_points",
                        "expected_position"]], hide_index=True)
        pos = t.set_index("team").filter(like="pos_")
        pos.columns = [int(c[4:]) for c in pos.columns]
        st.plotly_chart(px.imshow(pos, aspect="auto", labels={"x": "Final position", "color": "Probability"}))

with tabs[3]:
    s, c, b = read("summary.csv"), read("calibration.csv"), read("by_season.csv")
    if s is None:
        st.info("Run the walk-forward evaluation first.")
    else:
        st.subheader("Walk-forward backtest (lower is better)")
        s, c, b = named(s), named(c), named(b)
        st.dataframe(s, hide_index=True)
        st.dataframe(b.pivot(index="model", columns="season", values="log_loss"))
        fig = px.line(c[c.n >= 20], x="predicted", y="observed", color="model", markers=True,
                      title="Reliability diagram (bins with 20+ forecasts)")
        fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line={"dash": "dot"})
        st.plotly_chart(fig)
    live = fc.dropna(subset=["hg"]).sort_values("published_at").drop_duplicates("match_id", keep="last")
    if len(live):
        st.subheader("Published forecasts that have been settled")
        from src.evaluation.metrics import log_loss, brier
        y = [0 if h > a else 1 if h == a else 2 for h, a in zip(live.hg, live.ag)]
        p = live[["p_home", "p_draw", "p_away"]].to_numpy()
        a, bb, cc = st.columns(3)
        a.metric("Matches", len(live))
        bb.metric("Log loss", f"{log_loss(p, y).mean():.3f}")
        cc.metric("Brier", f"{brier(p, y).mean():.3f}")

with tabs[4]:
    st.dataframe(named(fc, "model_name"), hide_index=True)

with tabs[5]:
    st.caption(f"Player form estimates come from {NAMES['C']}.")
    ps = read("player_states.csv")
    if ps is None:
        st.info("Run the pipeline to estimate player states.")
    else:
        team = st.selectbox("Team", sorted(ps.team.unique()))
        top = ps[ps.team == team].nlargest(12, "rate")
        st.plotly_chart(px.bar(top, x="player", y="rate", hover_data=["position", "exp_minutes"],
                               title="Estimated latent xG + xA per 90"))
