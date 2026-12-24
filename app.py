"""
Demo: "Will it make it?"     Start with:  .venv/bin/streamlit run app.py

Replays engines that were never used for training, tuning or calibration.
Reads saved results only, so it needs no model, GPU or internet:
  results/demo_flights.csv, results/final/*.csv, results/curves/*.csv
"""
import glob
import random
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

WARN_AT = 30                     # warn when the lower limit drops below this
CAP = 125                        # ranges ending here mean "125 or more"
TICK_SECONDS = 0.4
METHODS = {"plain": "Plain", "ours": "Calibrated (ours)"}
COLOURS = {"plain": "#f2a600", "ours": "#257de0"}
FILLS = {"plain": "rgba(242,166,0,0.22)", "ours": "rgba(37,125,224,0.30)"}
OPERATORS = {"FD001": "FD001: one flying condition, one fault type",
             "FD002": "FD002: six flying conditions, one fault type",
             "FD003": "FD003: one flying condition, two fault types",
             "FD004": "FD004: six flying conditions, two fault types"}
POINT_NAMES = {"local": "Local only", "fedavg": "FedAvg", "fedprox": "FedProx", "pooled": "Pooled",
               "fed_ensemble": "FedAvg, 5 models"}
RANGE_NAMES = {"ensemble": "Deep ensemble", "quantile": "Quantile regression",
               "plain": "Plain conformal", "ours": "Calibrated (ours)"}


# ---------------------------------------------------------------- data
@st.cache_data
def load_flights():
    return pd.read_csv("results/demo_flights.csv")


@st.cache_data
def scoreboard():
    """Score both methods over every demo engine. Each engine counts equally."""
    rows = []
    for (op, unit), d in load_flights().groupby(["op", "unit"]):
        for m in METHODS:
            low, high, limit = d[f"{m}_low"], d[f"{m}_high"], d[f"{m}_limit"]
            at_30 = d.loc[d.rul == WARN_AT, f"{m}_limit"].iloc[0]
            rows.append({"Operator": op, "Method": METHODS[m],
                         "Range was right": 100 * ((d.y >= low) & (d.y <= high)).mean(),
                         "Overestimated life": 100 * (d.y < low).mean(),
                         "Warned in time": 100.0 * (at_30 < WARN_AT),
                         "Flights left at first warning": d.loc[limit < WARN_AT, "rul"].max()})
    table = pd.DataFrame(rows)
    means = table.groupby(["Operator", "Method"], sort=False).mean()
    means["Demo engines"] = table.groupby(["Operator", "Method"], sort=False).size()
    return means.reset_index()


# ---------------------------------------------------------------- state
def reset():
    st.session_state.update(step=0, playing=False, revealed=False, answer=None)


def pick_random():
    engines = load_flights()[["op", "unit"]].drop_duplicates()
    op, unit = random.choice(list(engines.itertuples(index=False, name=None)))
    st.session_state.update(op=op, unit=int(unit))
    reset()


def new_operator():
    st.session_state.unit = int(engines_of(st.session_state.op)[0])
    reset()


def engines_of(op):
    flights = load_flights()
    return sorted(flights.loc[flights.op == op, "unit"].unique())


# ---------------------------------------------------------------- pieces
def text_range(row, m):
    low, high = round(row[f"{m}_low"]), round(row[f"{m}_high"])
    if low >= CAP - 1:
        return f"{CAP} or more"
    return f"{low} or more" if high >= CAP else f"{low} to {high}"


def timeline(engine, step, revealed):
    seen = engine.iloc[:step + 1]
    fig = go.Figure()
    for m, name in METHODS.items():
        fig.add_scatter(x=seen.cycle, y=seen[f"{m}_high"], mode="lines", showlegend=False,
                        line=dict(color=COLOURS[m], width=1), hoverinfo="skip")
        fig.add_scatter(x=seen.cycle, y=seen[f"{m}_low"], mode="lines", name=name, fill="tonexty",
                        fillcolor=FILLS[m], line=dict(color=COLOURS[m], width=1),
                        customdata=seen[f"{m}_high"],
                        hovertemplate="%{y:.0f} to %{customdata:.0f}")
    if revealed:
        fig.add_scatter(x=engine.cycle, y=engine.y, mode="lines", name="True flights left",
                        line=dict(color="#191919", width=2), hovertemplate="%{y:.0f}")
    fig.add_hline(y=WARN_AT, line=dict(color="#666666", width=1, dash="dash"),
                  annotation_text="30 flights", annotation_font_color="#666666")
    # The axis must not give away how long this engine lives, so it grows until reveal.
    last = engine.cycle.max() if revealed else seen.cycle.max()
    fig.update_layout(height=390, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white",
                      hovermode="x unified", legend=dict(orientation="h", y=1.1),
                      xaxis=dict(title="Flights flown", range=[0, max(100, last * 1.08)], showgrid=False),
                      yaxis=dict(title="Flights left", range=[0, CAP + 5], gridcolor="#e7e7e7",
                                 tickvals=[0, 25, 50, 75, 100, 125],
                                 ticktext=["0", "25", "50", "75", "100", "125+"]))
    return fig


def show_reveal(row):
    truth = int(row.rul)
    st.markdown(f"**True flights left: {truth}.** "
                + ("It would have made 30 more flights." if truth >= WARN_AT
                   else "It would not have made 30 more flights."))
    if st.session_state.answer:
        right = (st.session_state.answer == "Yes") == (truth >= WARN_AT)
        st.markdown(f"You said {st.session_state.answer.lower()}: {'good call' if right else 'wrong call'}.")


def verdict(engine, row, m):
    """What the reveal says about one method."""
    right = row[f"{m}_low"] <= row.y <= row[f"{m}_high"]
    warned = engine.loc[engine[f"{m}_limit"] < WARN_AT, "rul"]
    in_time = engine.loc[engine.rul == WARN_AT, f"{m}_limit"].iloc[0] < WARN_AT
    first = f"first warning at {int(warned.max())} flights left" if len(warned) else "no warning at all"
    st.markdown(f"{'✅ Range was right' if right else '❌ Range was wrong'} at this flight")
    st.markdown(f"{'✅ Warned in time' if in_time else '❌ Did not warn in time'} over its whole life: {first}")


def player():
    """The part that redraws on every tick."""
    s = st.session_state
    flights = load_flights()
    engine = flights[(flights.op == s.op) & (flights.unit == s.unit)].reset_index(drop=True)
    if s.playing:
        s.step = min(s.step + s.speed, len(engine) - 1)
        if s.step == len(engine) - 1:
            s.playing = False
            st.rerun()
    row = engine.iloc[s.step]

    st.markdown(f"#### Flight {int(row.cycle)}")
    for column, (m, name) in zip(st.columns(2), METHODS.items()):
        with column.container(border=True):
            st.markdown(f"**{name}**")
            st.markdown(f"### {text_range(row, m)}")
            st.caption(f"flights left. At least {round(row[f'{m}_limit'])} with 90% confidence.")
            if row[f"{m}_limit"] < WARN_AT:
                st.error("Maintenance warning: could be under 30 flights", icon="⚠️")
            else:
                st.success("No warning", icon="✔️")
            if s.revealed:
                verdict(engine, row, m)
    st.plotly_chart(timeline(engine, s.step, s.revealed), key="timeline",
                    config={"displayModeBar": False})
    if s.revealed:
        show_reveal(row)
    else:
        st.radio("Would you let this engine fly 30 more times?", ["Yes", "No"], index=None,
                 horizontal=True, key="answer")


# ---------------------------------------------------------------- tabs
def replay_tab():
    s = st.session_state
    a, b, c = st.columns([3, 2, 1.3], vertical_alignment="bottom")
    a.selectbox("Operator", list(OPERATORS), format_func=OPERATORS.get, key="op", on_change=new_operator)
    b.selectbox("Demo engine", engines_of(s.op), key="unit", on_change=reset)
    c.button("Pick random", on_click=pick_random, width="stretch")

    a, b, c, d = st.columns([1, 1, 1, 2], vertical_alignment="bottom")
    if a.button("Pause" if s.playing else "Play", type="primary", width="stretch", disabled=s.revealed):
        s.playing = not s.playing
        st.rerun()
    if b.button("Reveal", width="stretch", disabled=s.revealed):
        s.update(playing=False, revealed=True)
        st.rerun()
    c.button("Restart", on_click=reset, width="stretch")
    d.select_slider("Speed (flights per step)", [1, 2, 5, 10], key="speed")

    st.fragment(player, run_every=TICK_SECONDS if s.playing else None)()

    st.divider()
    st.markdown("#### Scoreboard: all demo engines")
    board = scoreboard()
    percent = st.column_config.NumberColumn(format="%.0f%%")
    st.dataframe(board, hide_index=True, column_config={
        "Range was right": percent, "Overestimated life": percent, "Warned in time": percent,
        "Flights left at first warning": st.column_config.NumberColumn(format="%.0f")})
    st.caption("Range was right: share of flights where the truth was inside the range (goal: 90%). "
               "Overestimated life: truth was below the whole range. "
               "Warned in time: the warning was on when exactly 30 flights were left. "
               "First warning: average flights left when it first came on; much more than 30 means "
               "engines are pulled in early. With 10 to 26 engines per operator these are "
               "illustrations. The Results tab has the proper test.")


def results_tab():
    points, ranges = pd.read_csv("results/final/points.csv"), pd.read_csv("results/final/ranges.csv")
    st.caption("Official NASA test engines. Mean and standard deviation over 5 seeds.")

    def cell(table, value, digits, scale=1):
        return ((scale * table[f"{value}_mean"]).map(f"{{:.{digits}f}}".format) + " ± "
                + (scale * table[f"{value}_std"]).map(f"{{:.{digits}f}}".format))

    def pivot(table, names, value, digits, columns, order, scale=1):
        t = table.assign(cell=cell(table, value, digits, scale), Method=table.method.map(names))
        return t.pivot(index="Method", columns=columns, values="cell").reindex(names.values())[order]

    ops, bands = list(OPERATORS), ["0-30", "31-60", "61+"]
    official = points[points["view"] == "official"]
    st.markdown("#### Prediction error (RMSE, flights; lower is better)")
    st.dataframe(pivot(official, POINT_NAMES, "rmse", 2, "op", ops))
    st.markdown("#### NASA score (lower is better; late predictions cost more)")
    st.dataframe(pivot(official, POINT_NAMES, "nasa", 0, "op", ops))

    view = st.radio("Ranges scored on", ["official", "all_flights"], horizontal=True, format_func={
        "official": "Last flight of each engine (official)",
        "all_flights": "Every flight of each engine"}.get)
    ranges = ranges[ranges["view"] == view]
    by_op, by_band = ranges[ranges.band == "all"], ranges[(ranges.op == "ALL") & (ranges.band != "all")]
    for title, value, digits, scale in [("Range was right, % (goal: 90)", "coverage", 1, 100),
                                        ("Range width, flights", "width", 1, 1),
                                        ("Overestimated life, %", "overestimates", 1, 100)]:
        st.markdown(f"#### {title}")
        a, b = st.columns([4, 3])
        a.dataframe(pivot(by_op[by_op.op != "ALL"], RANGE_NAMES, value, digits, "op", ops, scale))
        b.dataframe(pivot(by_band, RANGE_NAMES, value, digits, "band", bands, scale))
    st.caption("Left: per operator. Right: all operators, by true flights left.")

    st.markdown("#### Federated training: validation error per round")
    curves = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("results/curves/*_federated.csv"))])
    method = st.radio("Method", ["fedavg", "fedprox"], format_func=POINT_NAMES.get, horizontal=True)
    mean = curves[curves.method == method].groupby(["op", "round"]).val_rmse.mean()
    fig = go.Figure()
    for op, colour in zip(ops, ["#257de0", "#f47230", "#00b894", "#f2a600"]):
        fig.add_scatter(x=mean[op].index, y=mean[op], name=op, mode="lines",
                        line=dict(color=colour, width=2), hovertemplate="%{y:.1f}")
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white",
                      hovermode="x unified", legend=dict(orientation="h", y=1.12),
                      xaxis=dict(title="Round", showgrid=False),
                      yaxis=dict(title="Validation RMSE, flights", gridcolor="#e7e7e7", rangemode="tozero"))
    st.plotly_chart(fig, key="curves", config={"displayModeBar": False})


st.set_page_config(page_title="Will it make it?", layout="wide")
if "op" not in st.session_state:
    st.session_state.update(op="FD001", unit=int(engines_of("FD001")[0]), speed=2)
    reset()
st.title("Will it make it?")
st.caption("How many flights does this engine have left, and how sure are we? "
           "These engines were never used to train or calibrate anything.")
replay, results = st.tabs(["Replay an engine", "Results"])
with replay:
    replay_tab()
with results:
    results_tab()
