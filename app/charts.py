"""Plotly figures for the demo; no Streamlit dependency."""

import math

import plotly.graph_objects as go

from core import ACTION_NAMES
from pokerbot.encoding.encoder import ACTION_ORDER

# Felt-and-gold palette (the same values as .streamlit/config.toml and static/table3d).
GOLD, GOLD_HI, GOLD_DEEP = '#e3b448', '#f4d27a', '#a8822f'
INK, MUTED, DIM = '#e8efea', '#9fb3a8', '#5d6e66'
SANS = '"Source Sans Pro", "Source Sans 3", system-ui, sans-serif'
LAYOUT = dict(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', margin=dict(l=8, r=8, t=8, b=8),
              font=dict(color=INK, family=SANS), separators='.,',
              hoverlabel=dict(bgcolor='#0d1c16', bordercolor='rgba(227,180,72,.4)', font=dict(color=INK, family=SANS)),
              transition=dict(duration=350, easing='cubic-in-out'))
# Which part of the network input each encoder segment belongs to (labels for the heatmap).
BLOCKS = (('cards', 'Cards'), ('street', 'Street'), ('button offset', 'Position'), ('stacks', 'Players'),
          ('bets', 'Players'), ('active', 'Players'), ('seat present', 'Players'), ('pot', 'Pot'),
          ('to call', 'Pot'), ('history', 'History'))


def block_of(segment: str) -> str:
    return next(name for prefix, name in BLOCKS if segment.startswith(prefix))


def probability_figure(probabilities: dict, legal_mask: dict) -> go.Figure:
    """Gold bars in ACTION_ORDER plus an arc of the legal split; illegal actions are hatched and labelled 'illegal'."""
    names = [ACTION_NAMES[a] for a in ACTION_ORDER]
    values = [probabilities[a] if legal_mask[a] else 0.0 for a in ACTION_ORDER]
    text = [f'{v:.1%}' if legal_mask[a] else 'illegal' for a, v in zip(ACTION_ORDER, values)]
    legal = [a for a in ACTION_ORDER if legal_mask[a]]
    top = max(legal, key=lambda a: probabilities[a]) if legal else None
    ranked = sorted(legal, key=lambda a: -probabilities[a])
    shade = {a: (GOLD_HI, GOLD, GOLD_DEEP)[ranked.index(a)] for a in legal}   # brighter = more likely
    ticks = [name if legal_mask[a] else f'<span style="color:{DIM}">{name}</span>' for a, name in zip(ACTION_ORDER, names)]
    track = go.Bar(x=[1] * 3, y=names, orientation='h', hoverinfo='skip', showlegend=False,
                   marker=dict(color=['rgba(255,255,255,.05)' if legal_mask[a] else 'rgba(255,255,255,.02)'
                                      for a in ACTION_ORDER],
                               line=dict(width=0),
                               pattern=dict(shape=['' if legal_mask[a] else '/' for a in ACTION_ORDER],
                                            fgcolor='rgba(255,255,255,.14)', size=7)))
    bars = go.Bar(x=values, y=names, orientation='h', text=text, textposition='outside', cliponaxis=False,
                  marker=dict(color=[shade[a] if legal_mask[a] else 'rgba(0,0,0,0)' for a in ACTION_ORDER],
                              line=dict(color=['rgba(244,210,122,.9)' if a == top else 'rgba(0,0,0,0)' for a in ACTION_ORDER],
                                        width=1)),
                  textfont=dict(size=14, color=[INK if legal_mask[a] else DIM for a in ACTION_ORDER]),
                  showlegend=False, hovertemplate='%{y}: %{text}<extra></extra>')
    arc_values = [probabilities[a] for a in legal] or [1]
    arc = go.Pie(values=arc_values, labels=[ACTION_NAMES[a] for a in legal] or ['no legal action'],
                 domain=dict(x=[.74, 1], y=[0, 1]), hole=.74, sort=False, direction='clockwise', rotation=0,
                 marker=dict(colors=[shade[a] for a in legal] or ['rgba(255,255,255,.06)'],
                             line=dict(color='#0a1612', width=2)),
                 textinfo='none', showlegend=False, hovertemplate='%{label}: %{percent:.1%}<extra></extra>')
    figure = go.Figure([track, bars, arc])
    centre = (f'<b style="font-size:20px">{probabilities[top]:.0%}</b><br>'
              f'<span style="color:{MUTED}">{ACTION_NAMES[top]}</span>') if top else ''
    figure.update_layout(**LAYOUT, height=190, barmode='overlay', bargap=.42,
                         xaxis=dict(domain=[0, .64], range=[0, 1.18], tickformat='.0%', gridcolor='rgba(255,255,255,.06)',
                                    zeroline=False, fixedrange=True, tickfont=dict(color=MUTED, size=11)),
                         yaxis=dict(autorange='reversed', fixedrange=True, tickfont=dict(size=14),
                                    tickmode='array', tickvals=names, ticktext=ticks),
                         annotations=[dict(text=centre, x=.87, y=.5, xref='paper', yref='paper', xanchor='center', yanchor='middle', showarrow=False,
                                           font=dict(size=13, color=INK))])
    return figure


def encoding_figure(features: list[float], labels: list[str], rows: list[dict]) -> go.Figure:
    """One heatmap row per core.feature_grid row, grouped into labelled blocks; colour is log(1 + value)."""
    width = max(len(row['indices']) for row in rows)
    z, custom = [], []
    for row in rows:
        pad = width - len(row['indices'])
        block = block_of(row['segment'])
        z.append([math.log1p(features[i]) for i in row['indices']] + [None] * pad)
        custom.append([[i, labels[i], row['segment'], features[i], block] for i in row['indices']] + [[None] * 5] * pad)
    heatmap = go.Heatmap(
        z=z, y=[row['row'] for row in rows], customdata=custom, xgap=1, ygap=1, hoverongaps=False, zmin=0,
        colorscale=[[0, '#0e1f18'], [1e-6, '#1b4a37'], [.3, '#2b7556'], [.65, '#9c8a45'], [1, GOLD_HI]],
        colorbar=dict(title=dict(text='log(1+v)', side='right', font=dict(color=MUTED, size=11)), thickness=8,
                      outlinewidth=0, len=.6, y=1, yanchor='top', tickfont=dict(color=MUTED, size=10)),
        hovertemplate='<b>%{customdata[1]}</b><br>%{customdata[4]}: %{customdata[2]}<br>'
                      'index %{customdata[0]}, value %{customdata[3]:.3f}<extra></extra>')
    figure = go.Figure(heatmap)
    shapes, annotations, start = [], [], 0
    for k, row in enumerate(rows + [None]):
        if row is not None and block_of(row['segment']) == block_of(rows[start]['segment']):
            continue
        annotations.append(dict(text=block_of(rows[start]['segment']), x=0, xref='paper', xanchor='right',
                                y=(start + k - 1) / 2, yref='y', yanchor='middle', showarrow=False, xshift=-92,
                                font=dict(size=12, color=GOLD)))
        if row is not None:
            shapes.append(dict(type='line', xref='paper', x0=0, x1=1, yref='y', y0=k - .5, y1=k - .5,
                               line=dict(color='rgba(227,180,72,.35)', width=1)))
        start = k
    figure.update_layout(**LAYOUT, height=max(240, 19 * len(rows) + 60), shapes=shapes, annotations=annotations)
    figure.update_layout(margin=dict(l=160, r=8, t=8, b=8),
                         xaxis=dict(showgrid=False, zeroline=False, title=dict(text='position within row', font=dict(color=MUTED)),
                                    tickfont=dict(color=MUTED)),
                         yaxis=dict(autorange='reversed', showgrid=False, tickfont=dict(size=11, color=INK)))
    return figure
