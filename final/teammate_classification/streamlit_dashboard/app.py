"""The existing classification chart, migrated without HTML export or model fitting."""
from pathlib import Path
import csv
import math
import os
import html
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))  # find performance.py however the app is launched
from performance import render_performance_section

ROOT = Path(__file__).resolve().parent.parent

def build_figure():
    with (ROOT / 'grid_search_results.csv').open(encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in ['C', 'tol', 'pca_variance', 'threshold', 'recall', 'specificity',
                    'precision', 'accuracy', 'expected_loss_per_application']:
            row[key] = float(row[key])
        # Reconstruct aggregate error proportions from original cost and error rate.
        # Validation folds have equal size. This preserves the saved cost calculation.
        fn = (row['expected_loss_per_application'] - 2296.85 * (1 - row['accuracy'])) / (4977.14 - 2296.85)
        fp = 1 - row['accuracy'] - fn
        row['assumed_cost_2_5'] = 5742.125 * fn + 2296.85 * fp

    cost_winner = min(rows, key=lambda row: row['assumed_cost_2_5'])
    high_recall = max((row for row in rows if row['recall'] >= 0.80),
                      key=lambda row: (row['precision'], row['recall']))
    middle_matches = [row for row in rows if row['C'] == 0.1 and row['penalty'] == 'l2'
                      and row['class_weight'] == 'balanced' and row['tol'] == 0.001
                      and row['pca_variance'] == 0.99 and row['threshold'] == 0.60]
    assert len(middle_matches) == 1
    middle = middle_matches[0]
    assert rows[1997] is middle, 'CSV order has changed: settings, not position, identify the middle model.'
    models = [cost_winner, middle, high_recall]
    assert [(row['C'], row['threshold']) for row in models] == [(1.0, .7), (.1, .6), (10.0, .4)]
    labels = ['2.5:1 cost winner', 'Row 1997: middle ground', 'High recall (at least 80%)']
    fig = make_subplots(rows=1, cols=3, shared_yaxes=True, horizontal_spacing=.065,
                        subplot_titles=[f'{label}<br><span style="font-size:12px">Threshold: {row["threshold"]:.0%}</span>'
                                        for label, row in zip(labels, models)])
    summary = []
    for col, (name, row) in enumerate(zip(labels, models), 1):
        correct = [100 * row['recall'], 100 * row['specificity']]
        incorrect = [100 - value for value in correct]
        assert all(math.isclose(a + b, 100, abs_tol=1e-10) for a, b in zip(correct, incorrect))
        x = ['Actually<br>defaulted', 'Actually<br>fully paid']
        for values, meaning, color, descriptions in [
            (correct, 'Correct', '#27845B', ['Correctly caught', 'Correctly approved']),
            (incorrect, 'Incorrect', 'rgba(233,161,59,0.15)', ['Missed default', 'Incorrectly flagged'])
        ]:
            fig.add_trace(go.Bar(x=x, y=values, name=meaning, legendgroup=meaning,
                                 showlegend=(col == 1), marker_color=color,
                                 text=[f'{value:.2f}%' for value in values], textposition='inside',
                                 insidetextanchor='middle', textfont=dict(size=17, color='#FFFFFF' if meaning == 'Correct' else '#152738'),
                                 customdata=descriptions,
                                 hovertemplate='%{customdata}: %{y:.2f}%<extra>' + name + '</extra>'),
                          row=1, col=col)
        summary.append({'model': name, 'recall': correct[0], 'missed': incorrect[0],
                        'specificity': correct[1], 'incorrectly_flagged': incorrect[1]})
    fig.update_layout(
        title=dict(text='How Each Lending Model Classifies Borrowers<br>'
                        '<span style="font-size:15px;color:#566575">Each bar represents 100 borrowers in its actual outcome category.</span>',
                   x=.055, y=.97, xanchor='left', font=dict(size=26, color='#183047')),
        barmode='stack', bargap=.35, height=760, autosize=True,
        margin=dict(l=80, r=45, t=175, b=175),
        font=dict(family='Arial, sans-serif', size=14, color='#183047'),
        paper_bgcolor='white', plot_bgcolor='white',
        legend=dict(orientation='h', x=0, y=1.23, xanchor='left', yanchor='bottom'),
        uniformtext=dict(minsize=13, mode='show')
    )
    fig.update_yaxes(range=[0,100], tickvals=[0,20,40,60,80,100], ticksuffix='%',
                     gridcolor='#E1E7ED', zeroline=False, fixedrange=True)
    fig.update_yaxes(title_text='Borrowers within each actual class (%)', row=1, col=1)
    fig.update_xaxes(showgrid=False, fixedrange=True, tickfont=dict(size=14))
    fig.add_annotation(x=0, y=-.24, xref='paper', yref='paper', showarrow=False, xanchor='left', align='left',
                       text='Models that catch more defaults also tend to incorrectly flag more fully paid borrowers.',
                       font=dict(size=14, color='#183047'))
    fig.add_annotation(x=0, y=-.36, xref='paper', yref='paper', showarrow=False, xanchor='left', align='left',
                       text='Five-fold development-validation means | Source: grid_search_results.csv<br>'
                            'The reserved 20% test set has not been evaluated.',
                       font=dict(size=12, color='#566575'))
    assert len(fig.data) == 6  # two traces in each of three panels, six bars total
    assert sum(len(trace.y) for trace in fig.data) == 12  # two sections per bar
    # Streamlit registers a global Plotly template on import. Keep the source's
    # normal Plotly template as well as theme=None at the rendering boundary.
    fig.update_layout(template='plotly')
    return fig

def build_cost_figure(classification_figure=None, default_percent=15):
    """Vary only the hypothetical cohort mix; selected model rates stay fixed."""
    if not math.isfinite(default_percent) or not 0 <= default_percent <= 100:
        raise ValueError('default_percent must be between 0 and 100')
    default_count = 1000 * default_percent / 100
    good_count = 1000 - default_count
    first = classification_figure if classification_figure is not None else build_figure()
    good_error_cost = 2296.85
    default_error_cost = 2.5 * good_error_cost
    breakdown = []
    for i, name in enumerate(['2.5:1 cost winner', 'Row 1997: middle ground',
                              'High recall (at least 80%)']):
        recall, specificity = [v / 100 for v in first.data[i * 2].y]
        fn = default_count * (1 - recall)
        fp = good_count * (1 - specificity)
        fn_cost, fp_cost = fn * default_error_cost, fp * good_error_cost
        breakdown.append(dict(model=name, recall=recall, specificity=specificity,
                              missed_defaults_per1000=fn, wrongly_rejected_good_per1000=fp,
                              missed_default_unit_cost=default_error_cost,
                              rejected_good_unit_cost=good_error_cost,
                              missed_default_cost=fn_cost, rejected_good_cost=fp_cost,
                              total_cost=fn_cost + fp_cost))
    chart = go.Figure()
    for name, color, count_key, rate_key, unit_key, cost_key, rate_label in [
        ('Missed defaults', '#C74343', 'missed_defaults_per1000', 'recall',
         'missed_default_unit_cost', 'missed_default_cost', 'Recall'),
        ('Wrongly rejected good borrowers', '#E9A13B', 'wrongly_rejected_good_per1000',
         'specificity', 'rejected_good_unit_cost', 'rejected_good_cost', 'Specificity')
    ]:
        chart.add_trace(go.Bar(
            y=[r['model'] for r in breakdown], x=[r[cost_key] for r in breakdown],
            orientation='h', name=name, marker_color=color,
            text=[f'${r[cost_key]:,.0f}' for r in breakdown], textposition='inside',
            insidetextanchor='middle', textfont=dict(size=15, color='white' if name == 'Missed defaults' else '#152738'),
            customdata=[[r[count_key], r[rate_key], r[unit_key], r[cost_key]] for r in breakdown],
            hovertemplate=(name + '<br>Expected mistakes per 1,000 applications: %{customdata[0]:.2f}'
                           '<br>' + rate_label + ': %{customdata[1]:.2%}'
                           '<br>Assumed cost per error: $%{customdata[2]:,.3f}'
                           '<br>Segment total per 1,000 applications: $%{customdata[3]:,.2f}<extra>%{y}</extra>')))
    for r in breakdown:
        chart.add_annotation(x=r['total_cost'], y=r['model'], text=f"${r['total_cost']:,.2f}",
                             showarrow=False, xanchor='left', xshift=10,
                             font=dict(size=15, color='#183047'))
    chart.update_layout(
        template='plotly', title=dict(text='Assumed Error Cost per 1,000 Applications',
                                      x=0, font=dict(size=24, color='#183047')),
        barmode='stack', height=470, bargap=.45,
        paper_bgcolor='white', plot_bgcolor='white',
        font=dict(family='Arial, sans-serif', size=14, color='#183047'),
        margin=dict(l=230, r=60, t=115, b=85),
        legend=dict(orientation='h', x=0, y=1.13),
        xaxis=dict(title='Total assumed error cost per 1,000 applications ($)',
                   tickprefix='$', tickformat=',.0f', range=[0, max(r['total_cost'] for r in breakdown)*1.22],
                   gridcolor='#E1E7ED', fixedrange=True),
        yaxis=dict(autorange='reversed', categoryorder='array',
                   categoryarray=[r['model'] for r in breakdown], fixedrange=True))
    return chart, breakdown


def build_metrics_table():
    """Saved five-fold means for the exact existing shortlist, not OOF metrics."""
    with (ROOT / 'grid_search_results.csv').open(encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    return [dict(Model=name, **{label: f'{float(rows[index][field]):.2%}'
                for label, field in [('Threshold', 'threshold'), ('CV accuracy', 'accuracy'),
                    ('Precision', 'precision'), ('F1', 'f1'), ('ROC-AUC', 'roc_auc'),
                    ('Avg precision', 'average_precision')]})
            for name, index in zip(['Conservative', 'Middle ground', 'High recall'], [117, 1997, 2520])]


# Display adapters only: original builders remain exact source-fidelity oracles.
DISPLAY_FONT = 'Arial, sans-serif'
TEXT = '#243447'
MUTED = '#526171'


def compact_classification():
    fig = build_figure()
    fig.update_layout(title=None, height=260, margin=dict(l=66,r=8,t=66,b=64),
                      bargap=.12,
                      legend=dict(x=0,y=1.30,font=dict(size=12)),
                      font=dict(family=DISPLAY_FONT,size=12,color=TEXT),
                      uniformtext=dict(minsize=12,mode='show'))
    # Keep all twelve percentages horizontal; wider bars avoid auto-rotation.
    fig.update_traces(textfont=dict(size=12),textangle=0,
                      constraintext='none')
    fig.layout.annotations = tuple(fig.layout.annotations[:3])
    for a, name, threshold in zip(fig.layout.annotations,
                                  ['Conservative','Middle ground','High recall'], [70,60,40]):
        a.text = f'{name}<br><span style="font-size:11px;color:{MUTED}">Cutoff {threshold}%</span>'
        a.font.update(size=12,color=TEXT,family=DISPLAY_FONT)
    fig.update_yaxes(title_text=None, tickfont=dict(size=11),ticksuffix='%',range=[0,108],
                     showgrid=False,zeroline=False)
    fig.update_yaxes(title=dict(text='Borrowers within each actual class (%)',
                                font=dict(size=11),standoff=5),row=1,col=1)
    # Preserve categorical trace x values; a slightly padded range brings the
    # two category centers together, leaving distinct space between model groups.
    fig.update_xaxes(tickfont=dict(size=11),showgrid=False,zeroline=False,
                     range=[-.65,1.65])
    fig.update_xaxes(title=dict(text='Actual loan outcome',font=dict(size=12),
                                standoff=6),row=1,col=2)
    # The 6.03% segment is shorter than one readable line at desktop heights.
    # Keep its original trace text/hover, but draw that one label on a white
    # callout above the bar rather than letting dark text straddle green fill.
    smallest = fig.data[1]
    smallest.textposition = ['inside','none']
    fig.add_annotation(x=smallest.x[1], y=104, xref='x', yref='y',
                       text=smallest.text[1],showarrow=False,xshift=10,
                       font=dict(size=12,color='#152738',family=DISPLAY_FONT),
                       bgcolor='white',borderpad=1)
    return fig


def approve_everyone_cost(default_percent):
    """Baseline: no screening at all. Every default is approved; no good borrower is turned away."""
    return 1000 * default_percent / 100 * 2.5 * 2296.85


def compact_cost(default_percent=15):
    fig, rows = build_cost_figure(default_percent=default_percent)
    baseline = approve_everyone_cost(default_percent)
    fig.add_vline(x=baseline, line_dash='dash', line_color='#526171', line_width=1.5,
                  annotation_text=f'Approve everyone: ${baseline:,.0f}', annotation_position='top',
                  annotation_font=dict(size=11, color='#526171'))
    fig.update_xaxes(range=[0, max([r['total_cost'] for r in rows] + [baseline]) * 1.22])
    fig.update_layout(title=None, height=210, margin=dict(l=116,r=28,t=30,b=36),bargap=.24,
                      uniformtext=dict(minsize=12,mode="show"),
                      legend=dict(y=1.55,traceorder='normal',font=dict(size=12)),
                      font=dict(family=DISPLAY_FONT,size=12,color=TEXT))
    # Names shorten on the axis, while the original names remain in hover/data.
    fig.update_yaxes(tickmode='array',tickvals=[r['model'] for r in rows],
                     ticktext=['Conservative','Middle ground','High recall'],tickfont=dict(size=12))
    fig.update_xaxes(tickfont=dict(size=11),title_font=dict(size=11),gridcolor='#E6EBEF')
    for trace,color,text_color in zip(fig.data,['#B65757','#DCA453'],['#FFFFFF',TEXT]):
        trace.marker.color = color
        trace.textfont.update(size=12,color=text_color)
        trace.textangle = 0
    for annotation in fig.layout.annotations:
        annotation.font.update(size=12,color=TEXT,family=DISPLAY_FONT)
    return fig, rows


def main():
    st.set_page_config(page_title="Borrower Classification", layout="wide")
    if os.environ.get("LENDING_CLASSIFICATION_CHART_ENABLED", "1") != "1":
        st.info("Classification chart disabled by local configuration.")
        return
    compact = os.environ.get("LENDING_COMPACT_LAYOUT_ENABLED", "1") == "1"
    if not compact:
        st.plotly_chart(build_figure(), theme=None, width="stretch")
        if os.environ.get("LENDING_COST_CHART_ENABLED", "1") == "1":
            percent = st.slider("Default rate (cost chart only)",0,100,15,key="cost_default_percent",format="%d%%")
            st.plotly_chart(build_cost_figure(default_percent=percent)[0], theme=None, width="stretch")
        return
    st.html("""<style>
      .stMainBlockContainer {padding:3.6rem 1.5rem .5rem;max-width:none;}
      [data-testid="stElementContainer"] {flex-shrink:0 !important;}
      [data-testid="stVerticalBlock"] {gap:.35rem;}
      h1 {font-size:1.3rem !important;padding:0 !important;}
      h3 {font-size:1rem !important;padding:0 !important;}
      [data-testid="stLayoutWrapper"]:has(>.st-key-upper),
      [data-testid="stLayoutWrapper"]:has(>.st-key-lower) {height:calc(50dvh - 90px) !important;flex:0 0 auto !important;min-height:285px;overflow:visible;}
      .st-key-upper,.st-key-lower {height:100% !important;overflow:visible !important;}
      .st-key-upper>[data-testid="stLayoutWrapper"],.st-key-upper [data-testid="stHorizontalBlock"] {height:100%;}
      .st-key-upper [data-testid="stColumn"] {height:100%;}
      [data-testid="stLayoutWrapper"]:has(>.st-key-classification) {height:calc(50dvh - 144px) !important;min-height:230px;flex:0 0 auto !important;}
      [data-testid="stLayoutWrapper"]:has(>.st-key-cost) {height:calc(50dvh - 215px) !important;min-height:165px;flex:0 0 auto !important;}
      .st-key-classification,.st-key-cost {min-height:0;height:100% !important;}
      
      /* Keyed section geometry needs CSS; typography/palette use theme first. */
      .st-key-upper,.st-key-lower {border-top:1px solid #E0E6EB;padding-top:8px;}
      .dashboard-title,.section-title,.metrics {font-family:Arial,sans-serif;color:#243447;}
      .dashboard-title {font-size:18px;font-weight:600;line-height:26px;}
      .section-title {font-size:14px;font-weight:600;line-height:22px;}
      .metrics {border-collapse:collapse;width:100%;font-size:12px;font-variant-numeric:tabular-nums;line-height:1.4;}
      .metrics th,.metrics td {padding:11px 5px;border-bottom:1px solid #E0E6EB;text-align:right;white-space:nowrap;}
      .metrics th {font-weight:600;white-space:normal;vertical-align:bottom;}
      .metrics th:first-child,.metrics td:first-child {text-align:left;}
      .metrics tbody tr:nth-child(even) {background:#F8FAFC;}
      .metrics thead {background:#F0F4F7;}
      /* Streamlit dims the whole caption to .6; avoid double-muted text. */
      [data-testid="stCaptionContainer"] {opacity:1;}
      [data-testid="stCaptionContainer"] p {font-size:12px !important;line-height:1.35 !important;color:#526171;}
      [data-testid="stSlider"] p {font-size:12px;}
      [data-testid="stSlider"] [data-testid="stTickBar"] {font-size:11px;}
      [data-testid="stExpander"] summary p {font-size:12px;}
      @media(max-width:850px) {
        [data-testid="stLayoutWrapper"]:has(>.st-key-upper),[data-testid="stLayoutWrapper"]:has(>.st-key-lower) {height:auto !important;min-height:0;}
        .st-key-upper,.st-key-lower,.st-key-upper>[data-testid="stLayoutWrapper"],.st-key-upper [data-testid="stHorizontalBlock"],.st-key-upper [data-testid="stColumn"] {height:auto !important;min-height:0;}
        [data-testid="stHorizontalBlock"] {flex-direction:column;}
        [data-testid="stColumn"] {width:100% !important;flex:1 1 auto !important;}
        [data-testid="stLayoutWrapper"]:has(>.st-key-classification) {height:310px !important;overflow-x:auto !important;}
        [data-testid="stLayoutWrapper"]:has(>.st-key-cost) {height:250px !important;overflow-x:auto !important;}
        .st-key-classification,.st-key-cost {width:760px !important;min-width:760px !important;max-width:none !important;}
        .metrics th,.metrics td {padding:9px 3px;font-size:11px;}
      }
    </style>""")
    st.html('<div class="dashboard-title">Three tuned models, three goals: defaults caught vs. good borrowers turned away</div>')
    st.caption("Three logistic-regression models, each selected for a different goal: lowest cost, a middle ground, and catching at least 80% of defaults. Their risk scores are nearly identical, so the approval cut-off is what changes the outcome. "
               "Five-fold development-validation means · Each classification bar represents 100 borrowers in its actual class.")
    with st.container(height=340,border=False,key="upper"):
        left,right = st.columns([.60,.40],gap="large")
        with left:
            st.html('<div class="section-title">Borrower classification</div>')
            with st.container(height="stretch",key="classification"):
                st.plotly_chart(compact_classification(), theme=None, width="stretch",height="stretch",
                    key="classification_breakdown",config={"displaylogo":False,"responsive":True})
            st.caption("Catching more defaults also incorrectly flags more fully paid borrowers.")
        with right:
            st.html('<div class="section-title">Model metrics · mean CV</div>')
            table = build_metrics_table()
            headers = ''.join(f'<th>{html.escape(k)}</th>' for k in table[0])
            body = ''.join('<tr>'+''.join(f'<td>{html.escape(v)}</td>' for v in row.values())+'</tr>' for row in table)
            st.html(f'<table class="metrics" aria-label="Model metrics"><thead><tr>{headers}</tr></thead><tbody>{body}</tbody></table>')
            st.caption("Same three configurations, original CSV rows 117 / 1997 / 2520. Percentages rounded only for display.")
    if os.environ.get("LENDING_COST_CHART_ENABLED", "1") == "1":
        with st.container(height=340,border=False,key="lower"):
            st.html('<div class="section-title">Assumed error cost per 1,000 applications</div>')
            default_percent = st.slider("Default rate (cost chart only)",min_value=0,max_value=100,value=15,
                                        step=1,format="%d%%",key="cost_default_percent")
            cost_fig, cost_rows = compact_cost(default_percent)
            with st.container(height="stretch",key="cost"):
                st.plotly_chart(cost_fig, theme=None,width="stretch",height="stretch",
                               key="cost_scenario",config={"displaylogo":False,"responsive":True})
            baseline = approve_everyone_cost(default_percent)
            winners = [name for name, r in zip(['Conservative', 'Middle ground', 'High recall'], cost_rows) if r['total_cost'] < baseline]
            verdict = (("Beats approving everyone: " + ", ".join(winners) + ". ") if winners
                       else "No cut-off beats approving everyone at this default rate. ")
            st.caption(verdict + f"Hypothetical scenario: exactly {default_percent}% default / {100-default_percent}% fully paid "
                       f"({10*default_percent:,} defaults and {1000-10*default_percent:,} fully paid per 1,000 applications), not actual training prevalence. "
                       "Cash-flow assumptions, not net profit; fixed CV rates, not validated population drift.")
    with st.expander("Metric definitions & cost assumptions"):
        st.markdown("Threshold converts a model score to a default flag. Accuracy: all correct decisions; precision: defaults among flagged borrowers; F1: precision/recall harmonic mean; ROC-AUC: ranking across cutoffs; average precision: precision–recall summary. All metrics are saved mean-fold development CV values, not pooled OOF means.")
        st.caption(r"Wrongly rejected good borrower: \$2,296.85; missed default: 2.5 × \$2,296.85 = \$5,742.125. Expected counts may be fractional. Original cost winner stays first even when scenario rankings cross. Test set untouched.")
    render_performance_section()

if __name__ == "__main__":
    main()
