"""Dashboard 2 (Plotly Dash): the team's conservative model on the 155,256 held-back test loans.

Who would the model reject, what would that cost, does it beat LendingClub's grade, and why was a loan flagged?
Reads final-code and output/outputs/ written by final-code and output/notebooks/11_test_explain_benchmark.ipynb.

    python "final-code and output/dash_dashboard/app.py"        then open http://127.0.0.1:8050
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, dash_table, dcc, html

OUT = Path(__file__).resolve().parents[1] / "outputs"
DATA = pd.read_parquet(OUT / "test_predictions_final.parquet")
RESULTS = json.loads((OUT / "results_final.json").read_text(encoding="utf-8"))

COST_MISSED = RESULTS["costs"]["missed_default"]
COST_REJECTED = RESULTS["costs"]["rejected_good"]
DEFAULT_CUTOFF = RESULTS["costs"]["frozen_cutoff"]
AUC_MODEL = RESULTS["benchmark"]["Our model (borrower data only)"]["test_AUC"]
AUC_GRADE = RESULTS["benchmark"]["LendingClub sub-grade"]["test_AUC"]

# Same colour meanings as the report figures.
CHARGED_OFF, REPAID, ACCENT, NEUTRAL, LIGHT_RED, LIGHT_BLUE = "#D55E00", "#0072B2", "#1B7F79", "#6E6E6E", "#E8A57D", "#9CB9D6"
FONT = dict(family="Arial, sans-serif", size=13, color="#243447")
PURPOSES = sorted(DATA["purpose"].unique())
GRADES = list("ABCDEFG")

# Chart C: five plain risk groups of equal width on the 0-1 risk score.
RISK_EDGES = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
RISK_GROUPS = ["Very low<br>(0 – 0.2)", "Low<br>(0.2 – 0.4)", "Medium<br>(0.4 – 0.6)", "High<br>(0.6 – 0.8)", "Very high<br>(0.8 – 1)"]
RISK_COLORS = [REPAID, "#6FA8D6", "#BBBBBB", LIGHT_RED, CHARGED_OFF]


def styled(fig, title, height=320):
    fig.update_layout(title=dict(text=title, x=0, font=dict(size=15)), height=height, font=FONT,
                      margin=dict(l=60, r=20, t=50, b=50), paper_bgcolor="white", plot_bgcolor="white")
    fig.update_xaxes(gridcolor="#E6EBEF", zeroline=False)
    fig.update_yaxes(gridcolor="#E6EBEF", zeroline=False)
    return fig


def filtered(purposes, term, grades):
    view = DATA
    if purposes:
        view = view[view["purpose"].isin(purposes)]
    if term != "all":
        view = view[view["term"] == int(term)]
    if grades:
        view = view[view["grade"].isin(grades)]
    return view


def counts(scores, bad, cutoff):
    reject = scores >= cutoff
    return {"caught": int((reject & bad).sum()), "rejected_good": int((reject & ~bad).sum()),
            "missed": int((~reject & bad).sum()), "approved_good": int((~reject & ~bad).sum())}


def loss_curve(scores, bad):
    """Expected loss per application at every cut-off, from sorted scores (fast for any filter)."""
    cutoffs = np.round(np.arange(0.05, 0.951, 0.01), 2)
    s_bad, s_good = np.sort(scores[bad]), np.sort(scores[~bad])
    missed = np.searchsorted(s_bad, cutoffs, side="left")
    rejected_good = len(s_good) - np.searchsorted(s_good, cutoffs, side="left")
    return cutoffs, (missed * COST_MISSED + rejected_good * COST_REJECTED) / max(len(scores), 1)


def card(label, value_id, note_id):
    return html.Div([html.Div(label, className="card-label"), html.Div(id=value_id, className="card-value"),
                     html.Div(id=note_id, className="card-note")], className="card")


app = Dash(__name__, title="Loan risk explorer")
app.index_string = app.index_string.replace("</head>", """<style>
body {font-family: Arial, sans-serif; color:#243447; margin:0; background:#F6F8FA;}
.page {max-width:1320px; margin:0 auto; padding:18px 22px;}
h1 {font-size:22px; margin:0 0 2px;} .sub {color:#526171; font-size:13px; margin-bottom:14px;}
.controls {display:grid; grid-template-columns: 2fr 1.4fr 0.9fr 1.1fr; gap:16px; background:white; padding:12px 16px; border-radius:6px; margin-bottom:12px;}
.label {font-size:12px; font-weight:bold; margin-bottom:4px;}
.cards {display:grid; grid-template-columns: repeat(5, 1fr); gap:12px; margin-bottom:12px;}
.card {background:white; border-radius:6px; padding:10px 14px;}
.card-label {font-size:12px; color:#526171;} .card-value {font-size:24px; font-weight:bold; margin-top:2px;} .card-note {font-size:11.5px; color:#526171;}
.grid2 {display:grid; grid-template-columns: 1fr 1fr; gap:12px; margin-bottom:12px;}
.panel {background:white; border-radius:6px; padding:6px 8px;}
.hint {font-size:11.5px; color:#526171; padding:0 8px 6px;}
.foot {font-size:11.5px; color:#526171; margin-top:6px;}
</style></head>""")

app.layout = html.Div(className="page", children=[
    html.H1("Loan risk explorer: who the model would reject, and what it costs"),
    html.Div(f"The team's conservative logistic-regression model scored on {len(DATA):,} held-back test loans (2007–2016) "
             f"that played no part in training or tuning. Test AUC {AUC_MODEL:.3f} vs. LendingClub sub-grade {AUC_GRADE:.3f}.",
             className="sub"),
    html.Div(className="controls", children=[
        html.Div([html.Div("Reject when the risk score is at least", className="label"),
                  dcc.Slider(id="cutoff", min=0.30, max=0.90, step=0.01, value=DEFAULT_CUTOFF,
                             marks={v: f"{v:.1f}" for v in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]},
                             tooltip={"placement": "bottom", "always_visible": True})]),
        html.Div([html.Div("Loan purpose", className="label"),
                  dcc.Dropdown(id="purpose", options=[{"label": p.replace("_", " "), "value": p} for p in PURPOSES],
                               multi=True, placeholder="All purposes")]),
        html.Div([html.Div("Term", className="label"),
                  dcc.RadioItems(id="term", value="all", inline=True,
                                 options=[{"label": " All", "value": "all"}, {"label": " 36 mo", "value": "36"},
                                          {"label": " 60 mo", "value": "60"}])]),
        html.Div([html.Div("LendingClub grade", className="label"),
                  dcc.Dropdown(id="grade", options=GRADES, multi=True, placeholder="All grades")]),
    ]),
    html.Div(className="cards", children=[
        card("Loans in view", "k-loans", "k-loans-note"),
        card("Rejected by the model", "k-rejected", "k-rejected-note"),
        card("Defaults caught", "k-recall", "k-recall-note"),
        card("Expected loss per application", "k-loss", "k-loss-note"),
        card("Saving vs. approving everyone", "k-saving", "k-saving-note"),
    ]),
    html.Div(className="grid2", children=[
        html.Div(dcc.Graph(id="g-cost", config={"displaylogo": False}), className="panel"),
        html.Div(dcc.Graph(id="g-outcomes", config={"displaylogo": False}), className="panel"),
    ]),
    html.Div(className="grid2", children=[
        html.Div(dcc.Graph(id="g-deciles", config={"displaylogo": False}), className="panel"),
        html.Div([dcc.Graph(id="g-grade", config={"displaylogo": False}),
                  html.Div("Click a grade to filter the whole page to it.", className="hint")], className="panel"),
    ]),
    html.Div([
        html.Div("E. Riskiest loans in view", className="label",
                 style={"padding": "10px 8px 6px", "fontSize": "15px", "fontWeight": "normal"}),
        dash_table.DataTable(id="t-risky", page_size=10, style_table={"overflowX": "auto"},
                             style_cell={"fontFamily": "Arial", "fontSize": 12, "padding": "5px", "textAlign": "left"},
                             style_header={"fontWeight": "bold", "backgroundColor": "#F0F4F7"},
                             style_data_conditional=[{"if": {"filter_query": "{Outcome} = 'Charged off'", "column_id": "Outcome"},
                                                      "color": CHARGED_OFF, "fontWeight": "bold"}]),
    ], className="panel", style={"marginBottom": "12px"}),
    html.Div(f"Costs are the grid search's estimates: ${COST_MISSED:,.0f} per approved loan that is charged off, "
             f"${COST_REJECTED:,.0f} per rejected loan that would have been repaid. Risk scores rank loans from safest to riskiest; "
             "they are not probabilities of default (the model was trained with balanced class weights).",
             className="foot"),
])


@app.callback(Output("grade", "value"), Input("g-grade", "clickData"), State("grade", "value"), prevent_initial_call=True)
def click_grade(click, current):
    if not click:
        return current
    return [click["points"][0]["x"]]


@app.callback(
    [Output(i, "children") for i in ["k-loans", "k-loans-note", "k-rejected", "k-rejected-note", "k-recall", "k-recall-note",
                                      "k-loss", "k-loss-note", "k-saving", "k-saving-note"]]
    + [Output("g-cost", "figure"), Output("g-outcomes", "figure"), Output("g-deciles", "figure"), Output("g-grade", "figure"),
       Output("t-risky", "data"), Output("t-risky", "columns")],
    [Input("cutoff", "value"), Input("purpose", "value"), Input("term", "value"), Input("grade", "value")],
)
def update(cutoff, purposes, term, grades):
    view = filtered(purposes, term, grades)
    n = len(view)
    if n == 0:
        empty = styled(go.Figure(), "No loans match these filters")
        return ["0", "", "–", "", "–", "", "–", "", "–", ""] + [empty] * 4 + [[], []]
    scores, bad = view["risk_score"].to_numpy(), view["charged_off"].to_numpy().astype(bool)
    c = counts(scores, bad, cutoff)
    loss = (c["missed"] * COST_MISSED + c["rejected_good"] * COST_REJECTED) / n
    approve_all = bad.mean() * COST_MISSED
    saving = approve_all - loss
    kpis = [f"{n:,}", f"{bad.mean():.1%} actually charged off",
            f"{(c['caught'] + c['rejected_good']) / n:.1%}", f"{c['caught'] + c['rejected_good']:,} loans",
            f"{c['caught'] / max(bad.sum(), 1):.1%}", f"{c['caught']:,} of {int(bad.sum()):,} defaults",
            f"${loss:,.0f}", f"approve everyone: ${approve_all:,.0f}",
            f"{'+' if saving >= 0 else '−'}${abs(saving):,.0f}",
            "per application" if saving >= 0 else "per application: worse than approving everyone"]

    # A. Cost by cut-off
    cutoffs, losses = loss_curve(scores, bad)
    cost = go.Figure(go.Scatter(x=cutoffs, y=losses, mode="lines", line=dict(color=ACCENT, width=3),
                                hovertemplate="cut-off %{x:.2f}<br>$%{y:,.0f} per application<extra></extra>"))
    cost.add_hline(y=approve_all, line=dict(color=NEUTRAL, dash="dash"),
                   annotation_text=f"approve everyone ${approve_all:,.0f}", annotation_position="top left")
    cost.add_trace(go.Scatter(x=[cutoff], y=[loss], mode="markers", marker=dict(color=CHARGED_OFF, size=12),
                              hovertemplate="current cut-off %{x:.2f}<br>$%{y:,.0f}<extra></extra>"))
    styled(cost, "A. Expected loss per application by cut-off").update_layout(showlegend=False)
    cost.update_xaxes(title="Cut-off"); cost.update_yaxes(title="$ per application", rangemode="tozero")

    # B. Outcomes per 1,000 applicants
    labels = ["Approved, repaid", "Approved, charged off", "Rejected, would have repaid", "Rejected, would have defaulted"]
    values = [1000 * c[k] / n for k in ["approved_good", "missed", "rejected_good", "caught"]]
    outcomes = go.Figure(go.Bar(y=labels, x=values, orientation="h", text=[f"{v:.0f}" for v in values], textposition="outside",
                                marker_color=[REPAID, CHARGED_OFF, LIGHT_BLUE, LIGHT_RED],
                                hovertemplate="%{y}: %{x:.1f} per 1,000<extra></extra>"))
    styled(outcomes, f"B. What cut-off {cutoff:.2f} does to every 1,000 applicants")
    outcomes.update_xaxes(range=[0, 1080], title="Applicants per 1,000"); outcomes.update_yaxes(autorange="reversed")

    # C. Share of loans that defaulted in each risk group
    group = pd.cut(view["risk_score"], RISK_EDGES, labels=RISK_GROUPS, include_lowest=True)
    grp = view.groupby(group, observed=False)["charged_off"].agg(["mean", "size"]).reindex(RISK_GROUPS)
    deciles = go.Figure(go.Bar(x=RISK_GROUPS, y=100 * grp["mean"], customdata=grp["size"],
                               text=[f"{100 * v:.0f}%" if v == v else "" for v in grp["mean"]], textposition="outside",
                               textfont=dict(size=14), marker_color=RISK_COLORS,
                               hovertemplate="%{x}<br>%{y:.1f}% of these loans defaulted<br>%{customdata:,} loans<extra></extra>"))
    styled(deciles, "C. The higher the risk score, the more loans default")
    deciles.update_xaxes(title="Risk group (risk score)", tickfont=dict(size=12))
    deciles.update_yaxes(title="Loans that defaulted (%)", rangemode="tozero")
    deciles.update_yaxes(range=[0, max(100 * grp["mean"].max() * 1.2, 5)] if grp["mean"].notna().any() else None)

    # D. Model vs LendingClub grade: approved vs rejected inside each grade
    g = view.assign(rejected=scores >= cutoff).groupby(["grade", "rejected"])["charged_off"].agg(["mean", "size"]).reset_index()
    grade_fig = go.Figure()
    for flag, name, color in [(False, "Model approves", REPAID), (True, "Model rejects", CHARGED_OFF)]:
        part = g[g["rejected"] == flag].set_index("grade").reindex(GRADES)
        grade_fig.add_trace(go.Bar(x=GRADES, y=100 * part["mean"], name=name, marker_color=color, customdata=part["size"],
                                   hovertemplate="grade %{x}<br>" + name.lower() + ": %{y:.1f}% charged off<br>%{customdata:,} loans<extra></extra>"))
    styled(grade_fig, "D. Same grade, different risk: model approves vs. rejects")
    grade_fig.update_layout(barmode="group", legend=dict(orientation="h", y=1.0, yanchor="bottom", x=1, xanchor="right"), margin=dict(l=60, r=20, t=70, b=50))
    grade_fig.update_xaxes(title="LendingClub grade"); grade_fig.update_yaxes(title="Charged off (%)", rangemode="tozero")

    # E. Riskiest loans in view
    risky = view.nlargest(50, "risk_score")
    table = pd.DataFrame({
        "Risk score": risky["risk_score"].round(2), "Grade": risky["sub_grade"],
        "Purpose": risky["purpose"].str.replace("_", " "), "Amount": risky["loan_amnt"].map("${:,.0f}".format),
        "FICO": risky["fico_avg"].round(0).astype(int),
        "Outcome": np.where(risky["charged_off"] == 1, "Charged off", "Repaid"),
    })
    columns = [{"name": col, "id": col} for col in table.columns]
    return kpis + [cost, outcomes, deciles, grade_fig, table.to_dict("records"), columns]


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8050, debug=False)
