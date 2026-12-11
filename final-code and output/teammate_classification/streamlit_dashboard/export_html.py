"""Export the Streamlit dashboard as one standalone, interactive HTML file (fig.write_html).

    python "final-code and output/teammate_classification/streamlit_dashboard/export_html.py"

Writes borrower_classification.html next to this script. It opens in any browser with no Python,
no install and no server (plotly.js is bundled with include_plotlyjs=True). Every chart and number
comes from the same functions the Streamlit app uses (app.py, performance.py); the controls are
Plotly's own sliders and dropdown, and a small embedded script swaps in precomputed values.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")
import logging
logging.getLogger("streamlit").setLevel(logging.ERROR)

import app  # noqa: E402  (the Streamlit app's own figure builders)
import performance as perf  # noqa: E402

OUT = HERE / "borrower_classification.html"
TEXT, MUTED, GRID = "#243447", "#526171", "#E6EBEF"
FONT = dict(family="Arial, sans-serif", size=12, color=TEXT)
H = 2330            # figure height in pixels; layout below is written in pixels from the top
MODELS = list(perf.MODELS)
SHORT = ["Conservative", "Middle ground", "High recall"]


def py(px):
    """Pixel offset from the top of the figure -> paper y coordinate."""
    return 1 - px / H


def ydom(top, bottom):
    return [py(bottom), py(top)]


fig = go.Figure()
ann, shapes = [], []


def text(x, y_px, s, size=12, color=TEXT, bold=False, xanchor="left", name=None, **kw):
    a = dict(x=x, y=py(y_px), xref="paper", yref="paper", text=f"<b>{s}</b>" if bold else s, showarrow=False,
             xanchor=xanchor, yanchor="top", align="left", font=dict(size=size, color=color, family=FONT["family"]), **kw)
    if name:
        a["name"] = name
    ann.append(a)


def rule(y_px):
    shapes.append(dict(type="line", xref="paper", yref="paper", x0=0, x1=1, y0=py(y_px), y1=py(y_px),
                       line=dict(color="#E0E6EB", width=1)))


# ---------------------------------------------------------------- header
text(0, 8, "Three tuned models, three goals: defaults caught vs. good borrowers turned away", 20, bold=True)
text(0, 40, "Three logistic-regression models, each selected for a different goal: lowest cost, a middle ground, and catching at least "
            "80% of defaults.<br>Their risk scores are nearly identical, so the approval cut-off is what changes the outcome. "
            "Five-fold development-validation means · each classification bar represents 100 borrowers in its actual class.",
     12, MUTED)

# ---------------------------------------------------------------- 1. classification bars (static) + metrics table
rule(92)
text(0, 100, "Borrower classification", 14, bold=True)
cls = app.compact_classification()
panel_x = [[0.0, 0.175], [0.205, 0.38], [0.41, 0.585]]
for i, tr in enumerate(cls.data):
    k = i // 2
    tr = go.Bar(tr)
    tr.update(xaxis="x" if k == 0 else f"x{k + 1}", yaxis="y" if k == 0 else f"y{k + 1}", legend="legend")
    fig.add_trace(tr)
for k in range(3):
    xa, ya = ("xaxis" if k == 0 else f"xaxis{k + 1}"), ("yaxis" if k == 0 else f"yaxis{k + 1}")
    fig.layout[xa] = dict(domain=panel_x[k], anchor="y" if k == 0 else f"y{k + 1}", range=[-.65, 1.65], showgrid=False,
                          zeroline=False, tickfont=dict(size=11), fixedrange=True)
    fig.layout[ya] = dict(domain=ydom(175, 395), anchor="x" if k == 0 else f"x{k + 1}", range=[0, 108], ticksuffix="%",
                          showgrid=False, zeroline=False, tickfont=dict(size=11), fixedrange=True,
                          showticklabels=(k == 0), matches=None if k == 0 else "y")
fig.layout.yaxis.title = dict(text="Borrowers within each<br>actual class (%)", font=dict(size=11))
fig.layout.xaxis2.title = dict(text="Actual loan outcome", font=dict(size=12), standoff=4)
for k, (name, cut) in enumerate(zip(SHORT, [70, 60, 40])):
    mid = sum(panel_x[k]) / 2
    text(mid, 148, f"{name}<br><span style='font-size:11px;color:{MUTED}'>Cutoff {cut}%</span>", 12, xanchor="center")
callout = cls.layout.annotations[3]   # the 6.03% label drawn above its bar in the app
ann.append(dict(x=callout.x, y=callout.y, xref="x", yref="y", text=callout.text, showarrow=False, xshift=10,
                font=dict(size=12, color="#152738"), bgcolor="white", borderpad=1))
text(0, 440, "Catching more defaults also incorrectly flags more fully paid borrowers.", 11, MUTED)

table = app.build_metrics_table()
text(0.63, 100, "Model metrics · mean CV", 14, bold=True)
fig.add_trace(go.Table(
    domain=dict(x=[0.63, 1.0], y=ydom(135, 330)),
    columnwidth=[1.5, 1.15, 1.15, 1.15, 0.95, 1.1, 1.2],
    header=dict(values=[f"<b>{k.replace(' ', '<br>')}</b>" for k in table[0]], fill_color="#F0F4F7", align=["left"] + ["right"] * 6,
                font=dict(size=12, color=TEXT), height=40, line_color="#E0E6EB"),
    cells=dict(values=[[r[k] for r in table] for k in table[0]], align=["left"] + ["right"] * 6,
               fill_color=[["white", "#F8FAFC", "white"]], font=dict(size=12, color=TEXT), height=32, line_color="#E0E6EB")))
text(0.63, 340, "Same three configurations, original CSV rows 117 / 1997 / 2520. Percentages rounded only for display.", 11, MUTED)

# ---------------------------------------------------------------- 2. cost chart with default-rate slider
rule(462)
text(0, 470, "Assumed error cost per 1,000 applications", 14, bold=True)
cost_states = {}
for p in range(101):
    cf, rows = app.compact_cost(p)
    base = app.approve_everyone_cost(p)
    winners = [n for n, r in zip(SHORT, rows) if r["total_cost"] < base]
    verdict = ("Beats approving everyone: " + ", ".join(winners) + ". ") if winners else \
        "No cut-off beats approving everyone at this default rate. "
    cost_states[p] = dict(
        bars=[dict(x=list(t.x), text=list(t.text), customdata=[list(c) for c in t.customdata]) for t in cf.data],
        totals=[r["total_cost"] for r in rows], base=base, range=list(cf.layout.xaxis.range),
        caption=verdict + f"Hypothetical scenario: exactly {p}% default / {100 - p}% fully paid ({10 * p:,} defaults and "
                          f"{1000 - 10 * p:,} fully paid per 1,000 applications), not actual training prevalence.<br>"
                          "Cash-flow assumptions, not net profit; fixed CV rates, not validated population drift.")
P0 = 15
cf, rows = app.compact_cost(P0)
for t in cf.data:
    fig.add_trace(go.Bar(t).update(xaxis="x4", yaxis="y4", legend="legend2"))
COST_BARS = [len(fig.data) - 2, len(fig.data) - 1]
fig.add_trace(go.Scatter(x=cost_states[P0]["totals"], y=[r["model"] for r in rows], mode="text",
                         text=[f"${v:,.2f}" for v in cost_states[P0]["totals"]], textposition="middle right",
                         textfont=dict(size=12, color=TEXT), hoverinfo="skip", showlegend=False, xaxis="x4", yaxis="y4"))
COST_TOTALS = len(fig.data) - 1
fig.layout.xaxis4 = dict(domain=[0.09, 0.97], anchor="y4", range=cost_states[P0]["range"], tickprefix="$", tickformat=",.0f",
                         gridcolor=GRID, fixedrange=True, title=dict(text=cf.layout.xaxis.title.text, font=dict(size=11)),
                         tickfont=dict(size=11))
fig.layout.yaxis4 = dict(domain=ydom(600, 760), anchor="x4", autorange="reversed", fixedrange=True, tickmode="array",
                         tickvals=[r["model"] for r in rows], ticktext=SHORT, tickfont=dict(size=12))
shapes.append(dict(type="line", xref="x4", yref="y4 domain", x0=cost_states[P0]["base"], x1=cost_states[P0]["base"],
                   y0=0, y1=1, line=dict(color=MUTED, dash="dash", width=1.5), name="baseline"))
ann.append(dict(x=cost_states[P0]["base"], y=1, xref="x4", yref="y4 domain", yanchor="bottom", showarrow=False,
                text=f"Approve everyone: ${cost_states[P0]['base']:,.0f}", font=dict(size=11, color=MUTED), name="baseline_label"))
text(0, 812, cost_states[P0]["caption"], 11, MUTED, name="cost_caption")
text(0, 494, "", 12, TEXT, name="pct_label")
COST_SLIDER = dict(name="default_rate", active=P0, x=0.0, len=0.6, y=py(516), yanchor="top", pad=dict(t=0, b=0),
                   currentvalue=dict(visible=False),
                   steps=[dict(method="skip", label=str(p) if p % 10 == 0 else "", value=str(p), args=[]) for p in range(101)],
                   font=dict(size=10), ticklen=3)

# ---------------------------------------------------------------- 3. model performance (model dropdown + cut-off slider)
data = perf.performance_data()
rule(860)
text(0, 868, "Model performance: ROC, precision–recall, F1 and the confusion matrix", 16, bold=True)
text(0, 894, f"Pooled out-of-fold scores for all {data['n']:,} development loans: each loan was scored by a fold model that never "
             f"saw it. {data['n_pos']:,} charged off ({data['base_rate']:.1%}). Pick a model and a cut-off; every chart and "
             "number below updates.", 12, MUTED)
CUTS = [round(c, 2) for c in np.arange(0.05, 0.951, 0.01)]
perf_states = {}
for label in MODELS:
    m = data["models"][label]
    rows_ = {}
    for c in CUTS:
        r = perf._row(m["table"], c)
        rows_[f"{c:.2f}"] = {k: float(r[k]) for k in ["tp", "fp", "fn", "tn", "precision", "recall", "specificity",
                                                         "accuracy", "f1", "flagged"]}
    perf_states[label] = dict(auc=float(m["auc"]), ap=float(m["ap"]), rows=rows_,
                              good=list(100 * m["hist_good"]), bad=list(100 * m["hist_bad"]), default=perf.MODELS[label][1])

CARD_TOP = 1000
CARD_LABELS = ["ROC-AUC", "Avg precision", "Accuracy", "Precision", "Recall", "F1 score", "Specificity"]
for i, lab in enumerate(CARD_LABELS):
    x0 = i / 7
    shapes.append(dict(type="rect", xref="paper", yref="paper", x0=x0 + .004, x1=x0 + 1 / 7 - .004, y0=py(CARD_TOP + 66),
                       y1=py(CARD_TOP), fillcolor="#F6F8FA", line=dict(width=0)))
    text(x0 + .012, CARD_TOP + 8, lab, 12, MUTED)
    text(x0 + .012, CARD_TOP + 28, "", 22, TEXT, name=f"card{i}")

ROC_Y, DIST_Y = ydom(1100, 1500), ydom(1620, 2020)
fig.layout.xaxis5 = dict(domain=[0, 0.47], anchor="y5", range=[0, 1], gridcolor=GRID,
                         title="False-positive rate (good borrowers wrongly flagged)")
fig.layout.yaxis5 = dict(domain=ROC_Y, anchor="x5", range=[0, 1], gridcolor=GRID, title="True-positive rate (defaults caught)")
fig.layout.xaxis6 = dict(domain=[0.53, 1], anchor="y6", range=[0, 1], gridcolor=GRID, title="Recall (share of defaults caught)")
fig.layout.yaxis6 = dict(domain=ROC_Y, anchor="x6", range=[0, 1], gridcolor=GRID, title="Precision (flagged loans that defaulted)")
fig.layout.xaxis7 = dict(domain=[0, 0.47], anchor="y7", range=[0, 1], gridcolor=GRID, title="Model risk score")
fig.layout.yaxis7 = dict(domain=DIST_Y, anchor="x7", gridcolor=GRID, title="% of loans in that outcome", rangemode="tozero")
fig.layout.yaxis9 = dict(overlaying="y7", matches="y7", visible=False, anchor="x7", autorange=False)
fig.layout.xaxis8 = dict(domain=[0.62, 1], anchor="y8", tickfont=dict(size=12))
fig.layout.yaxis8 = dict(domain=DIST_Y, anchor="x8", autorange="reversed", tickfont=dict(size=12))
aucs = [m["auc"] for m in data["models"].values()]
text(0, 1068, f"ROC curve: the three models rank borrowers almost identically (AUC {min(aucs):.3f}–{max(aucs):.3f})", 14)
text(0.53, 1068, "Precision–recall: catching more defaults costs precision", 14)
text(0, 1588, "", 14, name="dist_title")
text(0.53, 1588, "", 14, name="conf_title")

fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#BBBBBB", width=1), name="Random guess (AUC 0.5)",
                         hoverinfo="skip", xaxis="x5", yaxis="y5", legend="legend3"))
for label, m in data["models"].items():
    color, dash = perf.MODEL_STYLE[label]
    fig.add_trace(go.Scatter(x=m["roc"][0], y=m["roc"][1], mode="lines", line=dict(color=color, dash=dash, width=2.5),
                             name=f"{label} (AUC {m['auc']:.3f})", xaxis="x5", yaxis="y5", legend="legend3",
                             hovertemplate="false-positive rate %{x:.3f}<br>true-positive rate %{y:.3f}<extra>" + label + "</extra>"))
fig.add_trace(go.Scatter(x=[0], y=[0], mode="markers", marker=dict(size=13, color=perf.CHARGED_OFF, line=dict(color="white", width=2)),
                         name="", xaxis="x5", yaxis="y5", legend="legend3"))
ROC_MARK = len(fig.data) - 1
shapes.append(dict(type="line", xref="x6 domain", yref="y6", x0=0, x1=1, y0=data["base_rate"], y1=data["base_rate"],
                   line=dict(color="#BBBBBB", dash="dash")))
ann.append(dict(x=1, y=data["base_rate"], xref="x6 domain", yref="y6", yanchor="top", xanchor="right", showarrow=False,
                text=f"base rate {data['base_rate']:.1%} (random guess)", font=dict(size=11, color=MUTED)))
for label, m in data["models"].items():
    color, dash = perf.MODEL_STYLE[label]
    fig.add_trace(go.Scatter(x=m["pr"][0], y=m["pr"][1], mode="lines", line=dict(color=color, dash=dash, width=2.5),
                             name=f"{label} (avg precision {m['ap']:.3f})", xaxis="x6", yaxis="y6", legend="legend4",
                             hovertemplate="recall %{x:.3f}<br>precision %{y:.3f}<extra>" + label + "</extra>"))
fig.add_trace(go.Scatter(x=[0], y=[0], mode="markers", marker=dict(size=13, color=perf.CHARGED_OFF, line=dict(color="white", width=2)),
                         name="", xaxis="x6", yaxis="y6", legend="legend4"))
PR_MARK = len(fig.data) - 1
centers = list((data["models"][MODELS[0]]["hist_bins"][:-1] + data["models"][MODELS[0]]["hist_bins"][1:]) / 2)
fig.add_trace(go.Bar(x=centers, y=[0] * 50, name="Fully paid loans", marker_color=perf.REPAID, opacity=0.6, xaxis="x7", yaxis="y7",
                     legend="legend5", hovertemplate="score %{x:.2f}<br>%{y:.1f}% of fully paid loans<extra></extra>"))
fig.add_trace(go.Bar(x=centers, y=[0] * 50, name="Charged-off loans", marker_color=perf.CHARGED_OFF, opacity=0.6, xaxis="x7",
                     yaxis="y9", legend="legend5", hovertemplate="score %{x:.2f}<br>%{y:.1f}% of charged-off loans<extra></extra>"))
DIST = [len(fig.data) - 2, len(fig.data) - 1]
shapes.append(dict(type="line", xref="x7", yref="y7 domain", x0=0.7, x1=0.7, y0=0, y1=1, line=dict(color=TEXT, width=2), name="cut_line"))
ann.append(dict(x=0.7, y=1, xref="x7", yref="y7 domain", yanchor="bottom", showarrow=False, text="",
                font=dict(size=11, color=TEXT), name="cut_label"))
fig.add_trace(go.Heatmap(z=[[0, 0], [0, 0]], x=["Approved (score below cut-off)", "Rejected (flagged as default)"],
                         y=["Actually fully paid", "Actually charged off"], text=[["", ""], ["", ""]], texttemplate="%{text}",
                         customdata=[["Correctly approved", "Wrongly rejected"], ["Missed default", "Caught default"]],
                         hovertemplate="%{customdata}<br>%{text}<extra></extra>", colorscale=[[0, "#F3F6F9"], [1, "#1B7F79"]],
                         zmin=0, zmax=1, showscale=False, textfont=dict(size=15), xaxis="x8", yaxis="y8"))
CONF = len(fig.data) - 1
text(0, 2090, "", 12, MUTED, name="perf_caption")
text(0, 2150, "<b>Metric definitions & cost assumptions.</b> Threshold converts a model score to a default flag. Accuracy: all correct "
              "decisions; precision: defaults among flagged borrowers; F1: precision/recall harmonic mean;<br>ROC-AUC: ranking across "
              "cutoffs; average precision: precision–recall summary. The top table shows saved mean-fold development CV values; "
              "the performance section uses pooled out-of-fold scores.<br>Wrongly rejected good borrower: $2,296.85; missed default: "
              "2.5 × $2,296.85 = $5,742.125. Expected counts may be fractional. Original cost winner stays first even when scenario "
              "rankings cross. Test set untouched.<br>Scores rank risk; with balanced class weights they are not calibrated "
              "probabilities. Interactive export of the team's Streamlit dashboard (Diljot Singh); runs entirely in the browser.",
     11, MUTED)

CUT_SLIDER = dict(name="cutoff", active=CUTS.index(0.70), x=0.3, len=0.7, y=py(945), yanchor="top", pad=dict(t=0, b=0),
                  currentvalue=dict(visible=False),
                  steps=[dict(method="skip", label=f"{c:.1f}" if abs(c * 10 - round(c * 10)) < 1e-9 else "", value=f"{c:.2f}", args=[])
                         for c in CUTS], font=dict(size=10), ticklen=3)
MODEL_MENU = dict(name="model", type="dropdown", active=0, x=0.0, y=py(940), xanchor="left", yanchor="top", showactive=True,
                  buttons=[dict(method="skip", label=m, args=[m]) for m in MODELS], font=dict(size=13), bgcolor="white")
text(0, 918, "<b>Model</b>", 12, TEXT)
text(0.3, 918, "", 12, TEXT, name="cut_value_label")

legend = lambda x, y_px, **kw: dict(x=x, y=py(y_px), xref="paper", yref="paper", orientation="h", font=dict(size=11),
                                     bgcolor="rgba(255,255,255,0.85)", **kw)
fig.update_layout(
    height=H, autosize=True, font=FONT, paper_bgcolor="white", plot_bgcolor="white", template="plotly_white",
    margin=dict(l=70, r=40, t=0, b=0), barmode="stack", bargap=.12, uniformtext=dict(minsize=12, mode="show"),
    hovermode="closest", annotations=ann, shapes=shapes, sliders=[COST_SLIDER, CUT_SLIDER], updatemenus=[MODEL_MENU],
    legend=legend(0, 122, yanchor="top"), legend2=legend(0.66, 560, yanchor="top"),
    legend3=dict(x=0.46, y=py(1490), xanchor="right", yanchor="bottom", font=dict(size=11), bgcolor="rgba(255,255,255,0.85)"),
    legend4=dict(x=0.99, y=py(1110), xanchor="right", yanchor="top", font=dict(size=11), bgcolor="rgba(255,255,255,0.85)"),
    legend5=dict(x=0.46, y=py(1630), xanchor="right", yanchor="top", font=dict(size=11), bgcolor="rgba(255,255,255,0.85)"),
    title=dict(text=""))
# Overlaid histogram bars on x7 need overlay mode; Plotly sets barmode per figure, so offset groups keep them overlaid.

STATE = dict(cost=cost_states, perf=perf_states, cuts=[f"{c:.2f}" for c in CUTS], models=MODELS,
             idx=dict(cost_bars=COST_BARS, cost_totals=COST_TOTALS, roc_mark=ROC_MARK, pr_mark=PR_MARK, dist=DIST, conf=CONF),
             card_labels=CARD_LABELS)

JS = """
const gd = document.getElementById('{plot_id}');
const S = __STATE__;
const st = {model: S.models[0], cut: '0.70', pct: 15};
const pct = (v, d=1) => (100*v).toFixed(d) + '%';
const fmt = (v) => Math.round(v).toLocaleString('en-US');
function annIdx(name){ return gd.layout.annotations.findIndex(a => a.name === name); }
function shpIdx(name){ return gd.layout.shapes.findIndex(a => a.name === name); }
function render(){
  const d = gd.data, L = gd.layout, I = S.idx;
  // cost chart
  const c = S.cost[st.pct];
  I.cost_bars.forEach((ti, k) => { d[ti].x = c.bars[k].x; d[ti].text = c.bars[k].text; d[ti].customdata = c.bars[k].customdata; });
  d[I.cost_totals].x = c.totals; d[I.cost_totals].text = c.totals.map(v => '$' + v.toLocaleString('en-US', {minimumFractionDigits:2, maximumFractionDigits:2}));
  L.xaxis4.range = c.range;
  const b = shpIdx('baseline'); L.shapes[b].x0 = c.base; L.shapes[b].x1 = c.base;
  const bl = annIdx('baseline_label'); L.annotations[bl].x = c.base; L.annotations[bl].text = 'Approve everyone: $' + fmt(c.base);
  L.annotations[annIdx('cost_caption')].text = c.caption;
  L.annotations[annIdx('pct_label')].text = '<b>Default rate (cost chart only): ' + st.pct + '%</b>';
  L.annotations[annIdx('cut_value_label')].text = '<b>Cut-off: reject when the risk score is at least ' + st.cut + '</b>';
  // performance
  const m = S.perf[st.model], r = m.rows[st.cut], cut = parseFloat(st.cut);
  const cards = [m.auc.toFixed(3), m.ap.toFixed(3), pct(r.accuracy), pct(r.precision), pct(r.recall), r.f1.toFixed(3), pct(r.specificity)];
  cards.forEach((v, i) => { L.annotations[annIdx('card'+i)].text = v; });
  d[I.roc_mark].x = [1 - r.specificity]; d[I.roc_mark].y = [r.recall]; d[I.roc_mark].name = st.model + ' at cut-off ' + st.cut;
  d[I.roc_mark].hovertemplate = 'cut-off ' + st.cut + '<br>false-positive rate %{x:.3f}<br>true-positive rate %{y:.3f}<extra></extra>';
  d[I.pr_mark].x = [r.recall]; d[I.pr_mark].y = [r.precision]; d[I.pr_mark].name = st.model + ' at cut-off ' + st.cut;
  d[I.pr_mark].hovertemplate = 'cut-off ' + st.cut + '<br>recall %{x:.3f}<br>precision %{y:.3f}<extra></extra>';
  d[I.dist[0]].y = m.good; d[I.dist[1]].y = m.bad;
  const ymax = 1.08 * Math.max(...m.good, ...m.bad); L.yaxis7.range = [0, ymax]; L.yaxis7.autorange = false;
  const cl = shpIdx('cut_line'); L.shapes[cl].x0 = cut; L.shapes[cl].x1 = cut;
  const ca = annIdx('cut_label'); L.annotations[ca].x = cut; L.annotations[ca].text = 'cut-off ' + st.cut + ': reject to the right';
  L.annotations[annIdx('dist_title')].text = st.model + ': risk scores, defaulted vs. repaid loans';
  L.annotations[annIdx('conf_title')].text = 'Confusion matrix: ' + st.model + ' at cut-off ' + st.cut;
  const z = [[r.tn, r.fp], [r.fn, r.tp]], rt = [r.tn + r.fp, r.fn + r.tp];
  d[I.conf].z = z.map((row, i) => row.map(v => v / rt[i]));
  d[I.conf].text = z.map((row, i) => row.map(v => fmt(v) + '<br>' + pct(v / rt[i]) + ' of row'));
  L.annotations[annIdx('perf_caption')].text = 'At cut-off ' + st.cut + ' the ' + st.model.toLowerCase() + ' model rejects ' + pct(r.flagged) +
    ' of applicants, catches ' + pct(r.recall) + ' of defaults, and ' + pct(r.precision) + ' of the loans it rejects actually defaulted.';
  L.sliders[0].active = st.pct; L.sliders[1].active = S.cuts.indexOf(st.cut);
  L.updatemenus[0].active = S.models.indexOf(st.model);
  Plotly.react(gd, d, L);
}
gd.on('plotly_sliderchange', e => {
  if (e.slider.name === 'default_rate') st.pct = parseInt(e.step.value); else st.cut = e.step.value;
  render();
});
gd.on('plotly_buttonclicked', e => {
  if (e.menu.name !== 'model') return;
  st.model = e.button.args[0];
  st.cut = S.perf[st.model].default.toFixed(2);   // like the app: each model opens at its own cut-off
  render();
});
window.__dashboard = {gd: gd, st: st, render: render};
render();
""".replace("__STATE__", json.dumps(STATE, separators=(",", ":")))

config = {"displaylogo": False, "responsive": True}
fig.write_html(OUT, include_plotlyjs=True, full_html=True, config=config, post_script=JS,
               default_width="100%", default_height=f"{H}px")
print(OUT, f"{OUT.stat().st_size / 1e6:.1f} MB")
