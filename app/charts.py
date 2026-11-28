"""Plotly figures for the demo; no Streamlit dependency."""

import math

import plotly.graph_objects as go

from core import ACTION_NAMES
from pokerbot.encoding.encoder import ACTION_ORDER

COLORS = {'f': '#e0605e', 'cc': '#4fb3d9', 'cbr': '#e3b448'}
LAYOUT = dict(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', margin=dict(l=8, r=8, t=8, b=8),
              font=dict(color='#e8efea', family='Source Sans Pro, sans-serif'), hoverlabel=dict(bgcolor='#13261f'))


def probability_figure(probabilities: dict, legal_mask: dict) -> go.Figure:
    """Gauge-style bars in ACTION_ORDER; illegal actions are greyed and labelled 'illegal'."""
    names = [ACTION_NAMES[a] for a in ACTION_ORDER]
    values = [probabilities[a] if legal_mask[a] else 0.0 for a in ACTION_ORDER]
    text = [f'{v:.1%}' if legal_mask[a] else 'illegal' for a, v in zip(ACTION_ORDER, values)]
    track = go.Bar(x=[1] * 3, y=names, orientation='h', hoverinfo='skip', showlegend=False,
                   marker=dict(color=['rgba(255,255,255,.06)' if legal_mask[a] else 'rgba(255,255,255,.03)'
                                      for a in ACTION_ORDER],
                               pattern=dict(shape=['' if legal_mask[a] else '/' for a in ACTION_ORDER],
                                            fgcolor='rgba(255,255,255,.12)')))
    bars = go.Bar(x=values, y=names, orientation='h', text=text, textposition='outside', cliponaxis=False,
                  marker=dict(color=[COLORS[a] if legal_mask[a] else '#46524c' for a in ACTION_ORDER]),
                  textfont=dict(size=14), showlegend=False, hovertemplate='%{y}: %{text}<extra></extra>')
    figure = go.Figure([track, bars])
    figure.update_layout(**LAYOUT, height=180, barmode='overlay', bargap=.38,
                         xaxis=dict(range=[0, 1.16], tickformat='.0%', gridcolor='rgba(255,255,255,.07)',
                                    zeroline=False, fixedrange=True),
                         yaxis=dict(autorange='reversed', fixedrange=True, tickfont=dict(size=14)))
    return figure


def encoding_figure(features: list[float], labels: list[str], rows: list[dict]) -> go.Figure:
    """One heatmap row per core.feature_grid row; colour is log(1 + value), hover shows the raw value."""
    width = max(len(row['indices']) for row in rows)
    z, custom = [], []
    for row in rows:
        pad = width - len(row['indices'])
        z.append([math.log1p(features[i]) for i in row['indices']] + [None] * pad)
        custom.append([[i, labels[i], row['segment'], features[i]] for i in row['indices']] + [[None] * 4] * pad)
    heatmap = go.Heatmap(
        z=z, y=[row['row'] for row in rows], customdata=custom, xgap=1, ygap=1, hoverongaps=False, zmin=0,
        colorscale=[[0, '#10221b'], [1e-6, '#1e5640'], [.35, '#2a9d8f'], [.7, '#8fd3c4'], [1, '#e3b448']],
        colorbar=dict(title=dict(text='log(1+v)', side='right'), thickness=10, outlinewidth=0),
        hovertemplate='<b>%{customdata[1]}</b><br>%{customdata[2]}<br>'
                      'index %{customdata[0]} · value %{customdata[3]:.3f}<extra></extra>')
    figure = go.Figure(heatmap)
    figure.update_layout(**LAYOUT, height=max(220, 19 * len(rows) + 50),
                         xaxis=dict(showgrid=False, zeroline=False, title='position within row'),
                         yaxis=dict(autorange='reversed', showgrid=False, tickfont=dict(size=11)))
    return figure
