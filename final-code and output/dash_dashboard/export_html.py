"""Export the Plotly Dash Loan Risk Explorer as one standalone, interactive HTML file (fig.write_html).

    python "final-code and output/dash_dashboard/export_html.py"

Writes loan_risk_explorer.html next to this script. It opens in any browser with no Python, no install
and no server (plotly.js is bundled with include_plotlyjs=True). It uses the same 155,256 held-back test
loans and the same calculations as app.py: the cut-off slider, purpose, term and grade controls are
Plotly's own, and a small embedded script recomputes every card, chart and the table in the browser.
Clicking a grade bar in chart D filters the page to that grade, as in the Dash app.

Differences from the Dash app: purpose and grade pick one value (or all) instead of several at once,
and the riskiest-loans table scrolls instead of paging.
"""
import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE.parent / "outputs"
DATA = pd.read_parquet(OUT_DIR / "test_predictions_final.parquet")
RESULTS = json.loads((OUT_DIR / "results_final.json").read_text(encoding="utf-8"))
OUT = HERE / "loan_risk_explorer.html"

COST_MISSED = RESULTS["costs"]["missed_default"]
COST_REJECTED = RESULTS["costs"]["rejected_good"]
DEFAULT_CUTOFF = RESULTS["costs"]["frozen_cutoff"]
AUC_MODEL = RESULTS["benchmark"]["Our model (borrower data only)"]["test_AUC"]
AUC_GRADE = RESULTS["benchmark"]["LendingClub sub-grade"]["test_AUC"]
CHARGED_OFF, REPAID, ACCENT, NEUTRAL, LIGHT_RED, LIGHT_BLUE = "#D55E00", "#0072B2", "#1B7F79", "#6E6E6E", "#E8A57D", "#9CB9D6"
TEXT, MUTED, GRID = "#243447", "#526171", "#E6EBEF"
FONT = dict(family="Arial, sans-serif", size=13, color=TEXT)
PURPOSES = sorted(DATA["purpose"].unique())
GRADES = list("ABCDEFG")
SUBGRADES = sorted(DATA["sub_grade"].unique())
RISK_GROUPS = ["Very low<br>(0 – 0.2)", "Low<br>(0.2 – 0.4)", "Medium<br>(0.4 – 0.6)", "High<br>(0.6 – 0.8)", "Very high<br>(0.8 – 1)"]
RISK_COLORS = [REPAID, "#6FA8D6", "#BBBBBB", LIGHT_RED, CHARGED_OFF]
CUTS = [round(c, 2) for c in np.arange(0.30, 0.901, 0.01)]

assert ((DATA["fico_avg"] * 2) % 1 == 0).all() and (DATA["loan_amnt"] % 1 == 0).all() and DATA["loan_amnt"].max() < 2 ** 32
b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")
order = np.argsort(-DATA["risk_score"].to_numpy(), kind="stable")   # same order as DataFrame.nlargest(keep="first")
LOANS = dict(
    n=len(DATA),
    score=b64(DATA["risk_score"].to_numpy(np.float64)),
    bad=b64(DATA["charged_off"].to_numpy(np.uint8)),
    purpose=b64(DATA["purpose"].map({p: i for i, p in enumerate(PURPOSES)}).to_numpy(np.uint8)),
    term=b64(DATA["term"].to_numpy(np.uint8)),
    grade=b64(DATA["grade"].map({g: i for i, g in enumerate(GRADES)}).to_numpy(np.uint8)),
    sub=b64(DATA["sub_grade"].map({g: i for i, g in enumerate(SUBGRADES)}).to_numpy(np.uint8)),
    amount=b64(DATA["loan_amnt"].to_numpy(np.uint32)),
    fico2=b64((DATA["fico_avg"] * 2).round().astype(np.uint16).to_numpy()),   # FICO is a whole or half number
    order=b64(order.astype(np.uint32)),
)

H = 1640


def py(px):
    return 1 - px / H


def ydom(top, bottom):
    return [py(bottom), py(top)]


ann, shapes = [], []


def text(x, y_px, s, size=13, color=TEXT, bold=False, xanchor="left", name=None, **kw):
    a = dict(x=x, y=py(y_px), xref="paper", yref="paper", text=f"<b>{s}</b>" if bold else s, showarrow=False,
             xanchor=xanchor, yanchor="top", align="left", font=dict(size=size, color=color, family=FONT["family"]), **kw)
    if name:
        a["name"] = name
    ann.append(a)


def panel(x0, x1, top, bottom):
    shapes.append(dict(type="rect", xref="paper", yref="paper", x0=x0, x1=x1, y0=py(bottom), y1=py(top),
                       fillcolor="#FFFFFF", line=dict(width=0), layer="below"))


fig = go.Figure()
text(0, 6, "Loan risk explorer: who the model would reject, and what it costs", 22, bold=True)
text(0, 40, f"The team's conservative logistic-regression model scored on {len(DATA):,} held-back test loans (2007–2016) that played "
            f"no part in training or tuning. Test AUC {AUC_MODEL:.3f} vs. LendingClub sub-grade {AUC_GRADE:.3f}.", 13, MUTED)

# controls
CTRL = 78
shapes.append(dict(type="rect", xref="paper", yref="paper", x0=-0.03, x1=1.01, y0=py(CTRL + 92), y1=py(CTRL),
                   fillcolor="#FFFFFF", line=dict(width=0), layer="below"))
text(0, CTRL + 8, "", 12, TEXT, name="cut_label")
text(0.50, CTRL + 8, "<b>Loan purpose</b>", 12)
text(0.71, CTRL + 8, "<b>Term</b>", 12)
text(0.86, CTRL + 8, "<b>LendingClub grade</b>", 12)
sliders = [dict(name="cutoff", active=CUTS.index(DEFAULT_CUTOFF), x=0.0, len=0.46, y=py(CTRL + 30), yanchor="top",
                pad=dict(t=0, b=0), currentvalue=dict(visible=False), font=dict(size=10), ticklen=3,
                steps=[dict(method="skip", value=f"{c:.2f}", args=[], label=f"{c:.1f}" if abs(c * 10 - round(c * 10)) < 1e-9 else "")
                       for c in CUTS])]
updatemenus = [
    dict(name="purpose", type="dropdown", active=0, x=0.50, y=py(CTRL + 30), xanchor="left", yanchor="top", bgcolor="white",
         font=dict(size=12), buttons=[dict(method="skip", label="All purposes", args=["all"])]
         + [dict(method="skip", label=p.replace("_", " "), args=[p]) for p in PURPOSES]),
    dict(name="term", type="buttons", direction="right", active=0, x=0.71, y=py(CTRL + 30), xanchor="left", yanchor="top",
         bgcolor="white", font=dict(size=12), showactive=True,
         buttons=[dict(method="skip", label=l, args=[v]) for l, v in [("All", "all"), ("36 mo", "36"), ("60 mo", "60")]]),
    dict(name="grade", type="dropdown", active=0, x=0.86, y=py(CTRL + 30), xanchor="left", yanchor="top", bgcolor="white",
         font=dict(size=12), buttons=[dict(method="skip", label="All grades", args=["all"])]
         + [dict(method="skip", label=f"Grade {g}", args=[g]) for g in GRADES]),
]

# KPI cards
CARDS = [("Loans in view", "loans"), ("Rejected by the model", "rejected"), ("Defaults caught", "recall"),
         ("Expected loss per application", "loss"), ("Saving vs. approving everyone", "saving")]
CT = 186
for i, (label, key) in enumerate(CARDS):
    x0 = -0.03 + i * 1.04 / 5
    shapes.append(dict(type="rect", xref="paper", yref="paper", x0=x0 + .004, x1=x0 + 1.04 / 5 - .004, y0=py(CT + 84), y1=py(CT),
                       fillcolor="#FFFFFF", line=dict(width=0), layer="below"))
    text(x0 + .014, CT + 10, label, 12, MUTED)
    text(x0 + .014, CT + 28, "", 24, TEXT, bold=False, name=f"k_{key}")
    text(x0 + .014, CT + 60, "", 11.5, MUTED, name=f"n_{key}")

# chart panels: A cost, B outcomes, C risk groups, D grade
R1, R2 = (300, 600), (650, 950)
for (x0, x1), (t, b) in [((-0.03, 0.485), R1), ((0.505, 1.01), R1), ((-0.03, 0.485), R2), ((0.505, 1.01), R2)]:
    panel(x0, x1, t, b)
text(0, R1[0] + 8, "A. Expected loss per application by cut-off", 15)
text(0.53, R1[0] + 8, "", 15, name="title_b")
text(0, R2[0] + 8, "C. The higher the risk score, the more loans default", 15)
text(0.53, R2[0] + 8, "D. Same grade, different risk: model approves vs. rejects", 15)
dom = lambda t, b: ydom(t + 50, b - 50)
fig.add_trace(go.Scatter(x=[], y=[], mode="lines", line=dict(color=ACCENT, width=3), xaxis="x", yaxis="y", showlegend=False,
                         hovertemplate="cut-off %{x:.2f}<br>$%{y:,.0f} per application<extra></extra>"))
fig.add_trace(go.Scatter(x=[], y=[], mode="markers", marker=dict(color=CHARGED_OFF, size=12), xaxis="x", yaxis="y",
                         showlegend=False, hovertemplate="current cut-off %{x:.2f}<br>$%{y:,.0f}<extra></extra>"))
shapes.append(dict(type="line", xref="x domain", yref="y", x0=0, x1=1, y0=0, y1=0, line=dict(color=NEUTRAL, dash="dash"), name="approve_all"))
ann.append(dict(x=0, y=0, xref="x domain", yref="y", xanchor="left", yanchor="bottom", showarrow=False, text="",
                font=dict(size=12, color=NEUTRAL), name="approve_all_label"))
B_LABELS = ["Approved, repaid", "Approved, charged off", "Rejected, would have repaid", "Rejected, would have defaulted"]
fig.add_trace(go.Bar(y=B_LABELS, x=[0] * 4, orientation="h", text=[""] * 4, textposition="outside", xaxis="x2", yaxis="y2",
                     marker_color=[REPAID, CHARGED_OFF, LIGHT_BLUE, LIGHT_RED], showlegend=False,
                     hovertemplate="%{y}: %{x:.1f} per 1,000<extra></extra>"))
fig.add_trace(go.Bar(x=RISK_GROUPS, y=[0] * 5, customdata=[0] * 5, text=[""] * 5, textposition="outside", textfont=dict(size=14),
                     marker_color=RISK_COLORS, xaxis="x3", yaxis="y3", showlegend=False,
                     hovertemplate="%{x}<br>%{y:.1f}% of these loans defaulted<br>%{customdata:,} loans<extra></extra>"))
for name, color in [("Model approves", REPAID), ("Model rejects", CHARGED_OFF)]:
    fig.add_trace(go.Bar(x=GRADES, y=[None] * 7, customdata=[0] * 7, name=name, marker_color=color, xaxis="x4", yaxis="y4",
                         hovertemplate="grade %{x}<br>" + name.lower() + ": %{y:.1f}% charged off<br>%{customdata:,} loans<extra></extra>"))
ann.append(dict(x=0.53, y=py(R2[0] + 30), xref="paper", yref="paper", xanchor="left", yanchor="top", showarrow=False,
                text="Click a grade to filter the whole page to it.", font=dict(size=11.5, color=MUTED)))
fig.add_trace(go.Table(
    domain=dict(x=[0.0, 0.98], y=ydom(1050, 1520)), columnwidth=[1, 1, 2, 1.2, 1, 1.2],
    header=dict(values=[f"<b>{c}</b>" for c in ["Risk score", "Grade", "Purpose", "Amount", "FICO", "Outcome"]],
                fill_color="#F0F4F7", align="left", font=dict(size=12, color=TEXT), height=30, line_color="#E0E6EB"),
    cells=dict(values=[[]] * 6, align="left", font=dict(size=12, color=[TEXT] * 6), height=28, line_color="#E0E6EB", fill_color="white")))
panel(-0.03, 1.01, 1000, 1530)
text(0, 1010, "E. Riskiest loans in view (top 50; scroll the table)", 15)
text(0, 1546, f"Costs are the grid search's estimates: ${COST_MISSED:,.0f} per approved loan that is charged off, ${COST_REJECTED:,.0f} "
              "per rejected loan that would have been repaid. Risk scores rank loans from safest to riskiest; they are not probabilities "
              "of default<br>(the model was trained with balanced class weights). Interactive export of the team's Plotly Dash "
              "dashboard (Dhruvin Patel); runs entirely in the browser.", 11.5, MUTED)

ax = lambda d, **kw: dict(domain=d, gridcolor=GRID, zeroline=False, **kw)
fig.update_layout(
    height=H, autosize=True, font=FONT, paper_bgcolor="#F6F8FA", plot_bgcolor="white", template="plotly_white",
    margin=dict(l=60, r=40, t=10, b=0), barmode="group", hovermode="closest", showlegend=True,
    legend=dict(orientation="h", x=0.99, xanchor="right", y=py(R2[0] + 24), yanchor="top", font=dict(size=12), bgcolor="rgba(0,0,0,0)"),
    xaxis=ax([0.03, 0.47], anchor="y", title="Cut-off"), yaxis=ax(dom(*R1), anchor="x", title="$ per application", rangemode="tozero"),
    xaxis2=ax([0.70, 0.99], anchor="y2", range=[0, 1080], title="Applicants per 1,000"),
    yaxis2=ax(dom(*R1), anchor="x2", autorange="reversed"),
    xaxis3=ax([0.03, 0.47], anchor="y3", title="Risk group (risk score)", tickfont=dict(size=12)),
    yaxis3=ax(dom(*R2), anchor="x3", title="Loans that defaulted (%)"),
    xaxis4=ax([0.56, 0.99], anchor="y4", title="LendingClub grade"),
    yaxis4=ax(dom(*R2), anchor="x4", title="Charged off (%)", rangemode="tozero"),
    annotations=ann, shapes=shapes, sliders=sliders, updatemenus=updatemenus)

CONST = dict(loans=LOANS, purposes=PURPOSES, grades=GRADES, subgrades=SUBGRADES, cuts=[f"{c:.2f}" for c in CUTS],
             cost_missed=COST_MISSED, cost_rejected=COST_REJECTED, default_cut=f"{DEFAULT_CUTOFF:.2f}", cards=[k for _, k in CARDS])

JS = r"""
const gd = document.getElementById('{plot_id}');
const C = __CONST__;
function dec(s, T){ const b = atob(s), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return new T(u.buffer); }
const L0 = C.loans, N = L0.n;
const score = dec(L0.score, Float64Array), bad = dec(L0.bad, Uint8Array), purpose = dec(L0.purpose, Uint8Array),
      term = dec(L0.term, Uint8Array), grade = dec(L0.grade, Uint8Array), sub = dec(L0.sub, Uint8Array),
      amount = dec(L0.amount, Uint32Array), fico2 = dec(L0.fico2, Uint16Array), order = dec(L0.order, Uint32Array);
const st = {cut: C.default_cut, purpose: 'all', term: 'all', grade: 'all'};
const CUTS_CURVE = []; for (let k = 5; k <= 95; k++) CUTS_CURVE.push(k / 100);
const EDGES = [0, 0.2, 0.4, 0.6, 0.8, 1.0];
const rint = x => { const f = Math.floor(x), d = x - f; return d > 0.5 ? f + 1 : d < 0.5 ? f : (f % 2 === 0 ? f : f + 1); };  // numpy/pandas round-half-even
const p1 = v => (100 * v).toFixed(1) + '%';
const money = v => '$' + Math.round(v).toLocaleString('en-US');
function inView(i){
  return (st.purpose === 'all' || C.purposes[purpose[i]] === st.purpose) && (st.term === 'all' || String(term[i]) === st.term)
      && (st.grade === 'all' || C.grades[grade[i]] === st.grade);
}
function annIdx(n){ return gd.layout.annotations.findIndex(a => a.name === n); }
function setAnn(n, t){ gd.layout.annotations[annIdx(n)].text = t; }
function render(){
  const d = gd.data, L = gd.layout, cut = parseFloat(st.cut);
  const idx = []; for (let i = 0; i < N; i++) if (inView(i)) idx.push(i);
  const n = idx.length;
  setAnn('cut_label', '<b>Reject when the risk score is at least ' + st.cut + '</b>');
  setAnn('title_b', 'B. What cut-off ' + st.cut + ' does to every 1,000 applicants');
  L.sliders[0].active = C.cuts.indexOf(st.cut);
  L.updatemenus[0].active = st.purpose === 'all' ? 0 : C.purposes.indexOf(st.purpose) + 1;
  L.updatemenus[1].active = ['all', '36', '60'].indexOf(st.term);
  L.updatemenus[2].active = st.grade === 'all' ? 0 : C.grades.indexOf(st.grade) + 1;
  if (n === 0) {
    C.cards.forEach(k => { setAnn('k_' + k, k === 'loans' ? '0' : '–'); setAnn('n_' + k, ''); });
    setAnn('n_loans', 'No loans match these filters');
    d[0].x = []; d[0].y = []; d[1].x = []; d[1].y = []; d[2].x = [0, 0, 0, 0]; d[2].text = ['', '', '', ''];
    d[3].y = [0, 0, 0, 0, 0]; d[3].text = ['', '', '', '', '']; d[4].y = Array(7).fill(null); d[5].y = Array(7).fill(null);
    d[6].cells.values = [[], [], [], [], [], []];
    Plotly.react(gd, d, L); return;
  }
  let nb = 0, caught = 0, rejGood = 0;
  const sb = [], sg = [];
  for (const i of idx) { const b = bad[i] === 1, r = score[i] >= cut; if (b) { nb++; sb.push(score[i]); if (r) caught++; } else { sg.push(score[i]); if (r) rejGood++; } }
  const missed = nb - caught, approvedGood = (n - nb) - rejGood;
  const loss = (missed * C.cost_missed + rejGood * C.cost_rejected) / n, approveAll = (nb / n) * C.cost_missed, saving = approveAll - loss;
  setAnn('k_loans', n.toLocaleString('en-US')); setAnn('n_loans', p1(nb / n) + ' actually charged off');
  setAnn('k_rejected', p1((caught + rejGood) / n)); setAnn('n_rejected', (caught + rejGood).toLocaleString('en-US') + ' loans');
  setAnn('k_recall', p1(caught / Math.max(nb, 1))); setAnn('n_recall', caught.toLocaleString('en-US') + ' of ' + nb.toLocaleString('en-US') + ' defaults');
  setAnn('k_loss', money(loss)); setAnn('n_loss', 'approve everyone: ' + money(approveAll));
  setAnn('k_saving', (saving >= 0 ? '+' : '−') + money(Math.abs(saving)));
  setAnn('n_saving', saving >= 0 ? 'per application' : 'per application: worse than approving everyone');
  // A. loss by cut-off (sorted scores + binary search, as in app.loss_curve)
  sb.sort((a, b) => a - b); sg.sort((a, b) => a - b);
  const left = (arr, v) => { let lo = 0, hi = arr.length; while (lo < hi) { const m = (lo + hi) >> 1; if (arr[m] < v) lo = m + 1; else hi = m; } return lo; };
  d[0].x = CUTS_CURVE; d[0].y = CUTS_CURVE.map(c => (left(sb, c) * C.cost_missed + (sg.length - left(sg, c)) * C.cost_rejected) / n);
  d[1].x = [cut]; d[1].y = [loss];
  const s = L.shapes.findIndex(x => x.name === 'approve_all'); L.shapes[s].y0 = approveAll; L.shapes[s].y1 = approveAll;
  const a = annIdx('approve_all_label'); L.annotations[a].y = approveAll; L.annotations[a].text = 'approve everyone ' + money(approveAll);
  // B. outcomes per 1,000
  const per = [approvedGood, missed, rejGood, caught].map(v => 1000 * v / n);
  d[2].x = per; d[2].text = per.map(v => String(rint(v)));
  // C. risk groups
  const gn = [0, 0, 0, 0, 0], gb = [0, 0, 0, 0, 0];
  for (const i of idx) { let g = 0; while (g < 4 && score[i] > EDGES[g + 1]) g++; gn[g]++; gb[g] += bad[i]; }
  const rate = gn.map((c, g) => c ? 100 * gb[g] / c : null);
  d[3].y = rate; d[3].customdata = gn; d[3].text = rate.map(v => v === null ? '' : rint(v) + '%');
  const rmax = Math.max(...rate.filter(v => v !== null)); L.yaxis3.range = [0, Math.max(rmax * 1.2, 5)]; L.yaxis3.autorange = false;
  // D. approve vs reject within grade
  for (const [t, flag] of [[4, false], [5, true]]) {
    const cn = Array(7).fill(0), cb = Array(7).fill(0);
    for (const i of idx) if ((score[i] >= cut) === flag) { cn[grade[i]]++; cb[grade[i]] += bad[i]; }
    d[t].y = cn.map((c, g) => c ? 100 * cb[g] / c : null); d[t].customdata = cn;
  }
  // E. riskiest 50
  const top = []; for (let k = 0; k < N && top.length < 50; k++) { const i = order[k]; if (inView(i)) top.push(i); }
  const out = top.map(i => bad[i] ? 'Charged off' : 'Repaid');
  d[6].cells.values = [top.map(i => (rint(score[i] * 100) / 100).toFixed(2)), top.map(i => C.subgrades[sub[i]]),
    top.map(i => C.purposes[purpose[i]].replace(/_/g, ' ')), top.map(i => '$' + amount[i].toLocaleString('en-US')),
    top.map(i => rint(fico2[i] / 2)), out];
  d[6].cells.font = {size: 12, color: [Array(top.length).fill('#243447'), Array(top.length).fill('#243447'), Array(top.length).fill('#243447'),
    Array(top.length).fill('#243447'), Array(top.length).fill('#243447'), out.map(o => o === 'Charged off' ? '#D55E00' : '#243447')]};
  Plotly.react(gd, d, L);
}
gd.on('plotly_sliderchange', e => { st.cut = e.step.value; render(); });
gd.on('plotly_buttonclicked', e => { st[e.menu.name] = e.button.args[0]; render(); });
gd.on('plotly_click', e => { const p = e.points[0]; if (p && p.data.xaxis === 'x4') { st.grade = p.x; render(); } });
window.__dashboard = {gd: gd, st: st, render: render};
render();
""".replace("__CONST__", json.dumps(CONST, separators=(",", ":")))

fig.write_html(OUT, include_plotlyjs=True, full_html=True, post_script=JS, config={"displaylogo": False, "responsive": True},
               default_width="100%", default_height=f"{H}px")
print(OUT, f"{OUT.stat().st_size / 1e6:.1f} MB")
