"""Model-performance section for the Streamlit dashboard: ROC, precision-recall, threshold metrics,
confusion matrix and score distributions for the three models.

Source: the team's out-of-fold scores (classification_oof_scores/.../oof_scores.parquet). Each of the
621,020 development loans was scored by a fold model that never saw it, so these curves are honest
development estimates. The held-back test set is shown in dashboard 2.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parent.parent
OOF = ROOT / "classification_oof_scores" / "run_20261127T030506Z" / "oof_scores.parquet"

MODELS = {  # label: (score column, the model's own cut-off from the grid search)
    "Conservative": ("conservative_score", 0.70),
    "Middle ground": ("middle_score", 0.60),
    "High recall": ("high_recall_score", 0.40),
}
MODEL_STYLE = {"Conservative": ("#1B7F79", "solid"), "Middle ground": ("#E69F00", "dash"), "High recall": ("#6E6E6E", "dot")}
CHARGED_OFF, REPAID = "#D55E00", "#0072B2"
FONT = dict(family="Arial, sans-serif", size=13, color="#243447")
THRESHOLDS = np.round(np.arange(0.01, 1.0, 0.01), 2)


def _thin(*arrays, keep=1500):
    """Keep at most `keep` evenly spaced points of a long curve (for drawing only)."""
    n = len(arrays[0])
    idx = np.unique(np.linspace(0, n - 1, min(n, keep)).astype(int))
    return [a[idx] for a in arrays]


@st.cache_data(show_spinner="Computing ROC and precision-recall curves...")
def performance_data():
    frame = pd.read_parquet(OOF, columns=["charged_off"] + [c for c, _ in MODELS.values()])
    y = frame["charged_off"].to_numpy().astype(bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    out = {"n": len(y), "n_pos": n_pos, "n_neg": n_neg, "base_rate": n_pos / len(y), "models": {}}
    for label, (col, _) in MODELS.items():
        s = frame[col].to_numpy()
        fpr, tpr, _ = roc_curve(y, s)
        prec, rec, _ = precision_recall_curve(y, s)
        fpr, tpr = _thin(fpr, tpr)
        rec, prec = _thin(rec[::-1], prec[::-1])
        pos, neg = np.sort(s[y]), np.sort(s[~y])
        tp = n_pos - np.searchsorted(pos, THRESHOLDS, side="left")      # flagged (score >= cut-off) and charged off
        fp = n_neg - np.searchsorted(neg, THRESHOLDS, side="left")      # flagged and fully paid
        fn, tn = n_pos - tp, n_neg - fp
        precision = np.divide(tp, tp + fp, out=np.zeros(len(THRESHOLDS)), where=(tp + fp) > 0)
        recall = tp / n_pos
        f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(len(THRESHOLDS)), where=(precision + recall) > 0)
        table = pd.DataFrame({"threshold": THRESHOLDS, "tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision,
                              "recall": recall, "specificity": tn / n_neg, "accuracy": (tp + tn) / len(y), "f1": f1,
                              "flagged": (tp + fp) / len(y)})
        hist_bins = np.linspace(0, 1, 51)
        out["models"][label] = {
            "auc": roc_auc_score(y, s), "ap": average_precision_score(y, s), "roc": (fpr, tpr), "pr": (rec, prec),
            "table": table,
            "hist_bins": hist_bins,
            "hist_bad": np.histogram(s[y], bins=hist_bins)[0] / n_pos,
            "hist_good": np.histogram(s[~y], bins=hist_bins)[0] / n_neg,
        }
    return out


def _layout(fig, title, height=380):
    fig.update_layout(template="plotly_white", title=dict(text=title, x=0, font=dict(size=15)), height=height, font=FONT,
                      margin=dict(l=60, r=20, t=55, b=125),
                      legend=dict(orientation="h", yanchor="top", y=-0.2, x=0))
    return fig


def _row(table, threshold):
    return table.iloc[int(np.argmin(np.abs(table["threshold"].to_numpy() - threshold)))]


def roc_figure(data, selected, threshold):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#BBBBBB", width=1), name="Random guess (AUC 0.5)",
                             hoverinfo="skip"))
    for label, m in data["models"].items():
        color, dash = MODEL_STYLE[label]
        fig.add_trace(go.Scatter(x=m["roc"][0], y=m["roc"][1], mode="lines", line=dict(color=color, dash=dash, width=2.5),
                                 name=f"{label} (AUC {m['auc']:.3f})",
                                 hovertemplate="false-positive rate %{x:.3f}<br>true-positive rate %{y:.3f}<extra>" + label + "</extra>"))
    r = _row(data["models"][selected]["table"], threshold)
    fig.add_trace(go.Scatter(x=[1 - r["specificity"]], y=[r["recall"]], mode="markers", marker=dict(size=13, color=CHARGED_OFF, line=dict(color="white", width=2)),
                             name=f"{selected} at cut-off {threshold:.2f}",
                             hovertemplate=f"cut-off {threshold:.2f}<br>false-positive rate %{{x:.3f}}<br>true-positive rate %{{y:.3f}}<extra></extra>"))
    aucs = [m["auc"] for m in data["models"].values()]
    _layout(fig, f"ROC curve: the three models rank borrowers almost identically (AUC {min(aucs):.3f}–{max(aucs):.3f})", height=440)
    fig.update_xaxes(title="False-positive rate (good borrowers wrongly flagged)", range=[0, 1])
    fig.update_yaxes(title="True-positive rate (defaults caught)", range=[0, 1])
    fig.update_layout(legend=dict(orientation="v", yanchor="bottom", y=0.03, xanchor="right", x=0.98, bgcolor="rgba(255,255,255,0.85)"),
                      margin=dict(b=60))
    return fig


def pr_figure(data, selected, threshold):
    fig = go.Figure()
    fig.add_hline(y=data["base_rate"], line=dict(color="#BBBBBB", dash="dash"),
                  annotation_text=f"base rate {data['base_rate']:.1%} (random guess)", annotation_position="bottom right")
    for label, m in data["models"].items():
        color, dash = MODEL_STYLE[label]
        fig.add_trace(go.Scatter(x=m["pr"][0], y=m["pr"][1], mode="lines", line=dict(color=color, dash=dash, width=2.5),
                                 name=f"{label} (avg precision {m['ap']:.3f})",
                                 hovertemplate="recall %{x:.3f}<br>precision %{y:.3f}<extra>" + label + "</extra>"))
    r = _row(data["models"][selected]["table"], threshold)
    fig.add_trace(go.Scatter(x=[r["recall"]], y=[r["precision"]], mode="markers", marker=dict(size=13, color=CHARGED_OFF, line=dict(color="white", width=2)),
                             name=f"{selected} at cut-off {threshold:.2f}",
                             hovertemplate=f"cut-off {threshold:.2f}<br>recall %{{x:.3f}}<br>precision %{{y:.3f}}<extra></extra>"))
    _layout(fig, "Precision–recall: catching more defaults costs precision", height=440)
    fig.update_xaxes(title="Recall (share of defaults caught)", range=[0, 1])
    fig.update_yaxes(title="Precision (flagged loans that defaulted)", range=[0, 1])
    fig.update_layout(legend=dict(orientation="v", yanchor="top", y=0.97, xanchor="right", x=0.98, bgcolor="rgba(255,255,255,0.85)"),
                      margin=dict(b=60))
    return fig


def confusion_figure(data, selected, threshold):
    r = _row(data["models"][selected]["table"], threshold)
    z = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]], dtype=float)
    row_totals = z.sum(axis=1, keepdims=True)
    text = [[f"{int(z[i, j]):,}<br>{z[i, j] / row_totals[i, 0]:.1%} of row" for j in range(2)] for i in range(2)]
    labels = [["Correctly approved", "Wrongly rejected"], ["Missed default", "Caught default"]]
    fig = go.Figure(go.Heatmap(z=z / row_totals, x=["Approved (score below cut-off)", "Rejected (flagged as default)"],
                               y=["Actually fully paid", "Actually charged off"], text=text, texttemplate="%{text}",
                               customdata=labels, hovertemplate="%{customdata}<br>%{text}<extra></extra>",
                               colorscale=[[0, "#F3F6F9"], [1, "#1B7F79"]], zmin=0, zmax=1, showscale=False,
                               textfont=dict(size=15)))
    _layout(fig, f"Confusion matrix: {selected} at cut-off {threshold:.2f}", height=440)
    fig.update_yaxes(autorange="reversed")
    return fig


def distribution_figure(data, selected, threshold):
    m = data["models"][selected]
    centers = (m["hist_bins"][:-1] + m["hist_bins"][1:]) / 2
    fig = go.Figure()
    fig.add_trace(go.Bar(x=centers, y=100 * m["hist_good"], name="Fully paid loans", marker_color=REPAID, opacity=0.6,
                         hovertemplate="score %{x:.2f}<br>%{y:.1f}% of fully paid loans<extra></extra>"))
    fig.add_trace(go.Bar(x=centers, y=100 * m["hist_bad"], name="Charged-off loans", marker_color=CHARGED_OFF, opacity=0.6,
                         hovertemplate="score %{x:.2f}<br>%{y:.1f}% of charged-off loans<extra></extra>"))
    fig.add_vline(x=threshold, line=dict(color="#243447", width=2), annotation_text=f"cut-off {threshold:.2f}: reject to the right",
                  annotation_position="top")
    _layout(fig, f"{selected}: risk scores, defaulted vs. repaid loans", height=440)
    fig.update_layout(barmode="overlay", bargap=0)
    fig.update_xaxes(title="Model risk score", range=[0, 1])
    fig.update_yaxes(title="% of loans in that outcome")
    return fig


def render_performance_section():
    data = performance_data()
    st.html('<div class="section-title" style="font-size:17px;margin-top:18px">Model performance: ROC, precision–recall, F1 and the confusion matrix</div>')
    st.caption(f"Pooled out-of-fold scores for all {data['n']:,} development loans: each loan was scored by a fold model that never saw it. "
               f"{data['n_pos']:,} charged off ({data['base_rate']:.1%}). Pick a model and a cut-off; every chart and number below updates.")
    left, right = st.columns([0.35, 0.65], gap="large")
    with left:
        selected = st.selectbox("Model", list(MODELS), index=0, key="perf_model")
    with right:
        threshold = st.slider("Cut-off: reject when the risk score is at least", min_value=0.05, max_value=0.95,
                              value=MODELS[selected][1], step=0.01, key=f"perf_threshold_{selected}")
    m = data["models"][selected]
    r = _row(m["table"], threshold)
    cards = st.columns(7)
    for col, (label, value) in zip(cards, [("ROC-AUC", f"{m['auc']:.3f}"), ("Avg precision", f"{m['ap']:.3f}"),
                                           ("Accuracy", f"{r['accuracy']:.1%}"), ("Precision", f"{r['precision']:.1%}"),
                                           ("Recall", f"{r['recall']:.1%}"), ("F1 score", f"{r['f1']:.3f}"),
                                           ("Specificity", f"{r['specificity']:.1%}")]):
        col.metric(label, value)
    config = {"displaylogo": False, "responsive": True}
    c1, c2 = st.columns(2, gap="medium")
    c1.plotly_chart(roc_figure(data, selected, threshold), theme=None, width="stretch", key="perf_roc", config=config)
    c2.plotly_chart(pr_figure(data, selected, threshold), theme=None, width="stretch", key="perf_pr", config=config)
    c3, c4 = st.columns(2, gap="medium")
    c3.plotly_chart(distribution_figure(data, selected, threshold), theme=None, width="stretch", key="perf_dist", config=config)
    c4.plotly_chart(confusion_figure(data, selected, threshold), theme=None, width="stretch", key="perf_confusion", config=config)
    st.caption(f"At cut-off {threshold:.2f} the {selected.lower()} model rejects {r['flagged']:.1%} of applicants, catches "
               f"{r['recall']:.1%} of defaults, and {r['precision']:.1%} of the loans it rejects actually defaulted. "
               "Scores rank risk; with balanced class weights they are not calibrated probabilities.")
