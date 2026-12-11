"""PokerBot demo: PYTHONPATH=src streamlit run app/streamlit_app.py"""

import html
import os
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
import streamlit.components.v1 as components  # noqa: E402

import charts  # noqa: E402
import core  # noqa: E402
from pokerbot.encoding.encoder import ACTION_ORDER, STREET_ORDER  # noqa: E402
from pokerbot.play.environment import raise_size  # noqa: E402
import table  # noqa: E402

st.set_page_config(page_title='PokerBot demo', page_icon='♠', layout='wide')

SUITS = {'c': '♣', 'd': '♦', 'h': '♥', 's': '♠'}
TABLE = components.declare_component('poker_table', path=str(Path(__file__).parent / 'static' / 'table3d'))
CSS = """<style>
:root { --gold: #e3b448; --gold-hi: #f4d27a; --ink: #e8efea; --muted: #9fb3a8; --panel: #13261f; --page: #0a1612;
  --line: rgba(255,255,255,.08); --ease-out: cubic-bezier(0.23, 1, 0.32, 1); }
.block-container { padding-top: 2rem; max-width: 1440px; }
::selection { background: rgba(227,180,72,.35); color: #fff; }
* { scrollbar-color: #2a4a3b transparent; }
:focus-visible { outline: 2px solid var(--gold-hi) !important; outline-offset: 2px; }
[data-testid="stMetricValue"], [data-testid="stDataFrame"], .stNumberInput input, .stCode { font-variant-numeric: tabular-nums; }
.hero { display: flex; align-items: flex-end; justify-content: space-between; gap: 12px 24px; flex-wrap: wrap;
  padding: 4px 2px 18px; margin-bottom: 4px; border-bottom: 1px solid rgba(227,180,72,.25); }
.hero h1 { display: flex; align-items: center; gap: 12px; margin: 0; padding: 0; font-size: 2.1rem; font-weight: 700;
  letter-spacing: -.01em; line-height: 1.1; color: var(--ink); }
.hero h1 svg { width: 1.6rem; height: 1.6rem; flex: none; }
.hero p { margin: 6px 0 0; color: var(--muted); max-width: 68ch; }
.status { display: inline-flex; align-items: center; gap: 8px; font-weight: 600; font-size: .9rem; white-space: nowrap;
  color: var(--muted); }
.status::before { content: ""; width: 8px; height: 8px; border-radius: 50%; background: currentColor; }
.status.ok { color: #8fe0b5; }
.status.toy { color: var(--gold-hi); }
.status b { color: var(--ink); font-weight: 600; }
div[data-testid="stMetric"] { background: var(--panel); border: 1px solid var(--line); border-radius: 12px; padding: 10px 16px; }
div[data-testid="stMetricValue"] { color: var(--gold-hi); }
.stTabs [data-baseweb="tab-list"] { gap: 6px; }
.stTabs [data-baseweb="tab"] { padding: 8px 4px; margin-right: 14px; font-weight: 600; font-size: 1rem; }
.stButton button, .stFormSubmitButton button { transition: transform 120ms var(--ease-out), background-color 160ms var(--ease-out),
  border-color 160ms var(--ease-out); font-weight: 600; }
.stButton button:active { transform: scale(.97); }
.stButton button[kind="primary"] { color: #10201a; }
.chips span { display: inline-block; padding: 2px 11px; border-radius: 999px; margin: 0 6px 6px 0; font-weight: 600;
  font-size: .85rem; }
.chips .on { color: var(--gold-hi); background: rgba(227,180,72,.1); border: 1px solid rgba(227,180,72,.45); }
.chips .off { color: #6f7f77; background: transparent; border: 1px dashed rgba(255,255,255,.14); text-decoration: line-through; }
.pcard { display: inline-flex; align-items: center; justify-content: center; width: 38px; height: 52px; margin-right: 6px;
  border-radius: 6px; background: #f7f3e8; color: #1b1f24; font-weight: 700; font-size: 1.05rem;
  box-shadow: 0 3px 10px rgba(0,0,0,.45); font-variant-numeric: tabular-nums; }
.pcard.red { color: #b3262d; }
.section { margin: 2rem 0 .5rem; font-size: 1.25rem; font-weight: 700; color: var(--ink); }
.section small { display: block; color: var(--muted); font-weight: 400; font-size: .9rem; margin-top: 2px; }
[data-testid="stCaptionContainer"] { max-width: 75ch; }
@media (prefers-reduced-motion: reduce) { .stButton button, .stButton button:active { transition: none; transform: none; } }
</style>"""


@st.cache_resource(show_spinner='Loading model...')
def cached_model(source):
    return core.load_model(source)


def poker_table(state: dict, key: str, height: int = 480):
    """The three.js table (2D fallback without WebGL); see app/static/table3d."""
    TABLE(table=state, height=height, key=key, default=None)


def cards_html(cards) -> str:
    return ''.join(f'<span class="pcard{" red" if c[1] in "dh" else ""}">{"10" if c[0] == "T" else c[0]}'
                   f'{SUITS[c[1]]}</span>' for c in cards)


def pick_model():
    """(source, path, upload, name) from the picker; source is '' for no model."""
    models = core.known_models()
    available = {m['label']: m for m in models if m['available']}
    options = [*available, core.CUSTOM_CHOICE, core.NO_MODEL_CHOICE]
    env_path = os.environ.get('POKERBOT_CHECKPOINT', '')
    start, custom_path = core.initial_choice(models, env_path)
    choice = st.sidebar.radio('Checkpoint', options, index=options.index(start), key='model-choice',
                              captions=[available[o]['path'] if o in available else '' for o in options])
    for model in models:
        if not model['available']:
            st.sidebar.caption(f'{model["label"]} ({model["path"]}): {model.get("missing_note", "not found")}. '
                               f'If you have a copy, pick "{core.CUSTOM_CHOICE}" and enter its path or upload it, '
                               'or start the app with POKERBOT_CHECKPOINT=/path/to/best.pt.')
    if choice == core.NO_MODEL_CHOICE:
        return '', None, None, None
    if choice in available:
        model = available[choice]
        return str(model['file']), str(model['file']), None, f'{choice} ({model["file"].name})'
    path = st.sidebar.text_input('Checkpoint path (best.pt)', custom_path or env_path).strip()
    upload = st.sidebar.file_uploader('...or upload a .pt checkpoint', type=['pt'])
    if upload:
        return upload.getvalue(), None, upload, upload.name
    return path, path, None, Path(path).name


def sidebar_model():
    st.sidebar.header('Model')
    source, path, upload, name = pick_model()
    if not source:
        st.sidebar.info('No model loaded. The encoding view still works; probabilities and play need a model.')
        return None, None
    try:
        policy, info = cached_model(source)
    except Exception as exc:  # show any load failure instead of crashing the demo
        st.sidebar.error(core.fallback_message(exc))
        return None, None
    st.sidebar.success(core.model_label(info, name))
    st.sidebar.caption(('Uploaded file. ' if upload else f'Path: {path}. ') + core.model_note(info))
    report = core.run_report(path, info) if path else None  # an upload has no sibling report.json
    test = report and core.report_label(report)
    if test:
        st.sidebar.caption(test)
    no_fold = core.no_fold_reason(info, report, path)
    if no_fold:
        st.sidebar.warning(core.no_fold_warning(no_fold))
    if info['demo_note']:
        st.sidebar.warning(info['demo_note'])
    with st.sidebar.expander('Checkpoint details'):
        st.json({**info, 'report': report} if report else info)
    return policy, {**info, 'name': name, 'no_fold': no_fold}

SPADE = ('<svg viewBox="0 0 24 24" aria-hidden="true"><path fill="#e3b448" d="M12 2c3 3.6 9 7.4 9 12a4.6 4.6 0 0 1-7.7 '
         '3.3c.3 1.9 1.1 3.3 2.4 4.7H8.3c1.3-1.4 2.1-2.8 2.4-4.7A4.6 4.6 0 0 1 3 14c0-4.6 6-8.4 9-12z"/></svg>')


def header(info):
    if info is None:
        status = '<span class="status">No model loaded</span>'
    elif info['demo_note']:
        status = f'<span class="status toy">Toy demo model: <b>{html.escape(info["name"])}</b></span>'
    else:
        seats = 'heads-up' if info['heads_up'] else f'{info["max_players"]}-seat'
        status = (f'<span class="status ok">Model: <b>{html.escape(info["name"])}</b> &middot; {seats}, '
                  f'{info["features"]} features</span>')
    st.markdown(f'<div class="hero"><div><h1>{SPADE}PokerBot</h1><p>See what the network reads from a poker decision, '
                f'then play heads-up against a saved checkpoint.</p></div>{status}</div>', unsafe_allow_html=True)


def legal_chips(mask) -> str:
    return '<div class="chips">' + ''.join(f'<span class="{"on" if ok else "off"}">{core.ACTION_NAMES[a]}</span>'
                                           for a, ok in mask.items()) + '</div>'


NO_FOLD_CAPTION = ('This model had no fold examples in training, so ignore the fold bar and compare only '
                   'check/call with bet/raise. The sidebar says where that comes from.')


def probabilities_panel(probabilities, mask, policy, empty_message, info=None):
    if probabilities is not None:
        st.plotly_chart(charts.probability_figure(probabilities, mask), width='stretch',
                        config={'displayModeBar': False})
        if info and info.get('no_fold'):
            st.caption(NO_FOLD_CAPTION)
    elif policy is None:
        st.info('No model loaded: load a checkpoint in the sidebar to see action probabilities.')
    else:
        st.warning(empty_message)


def encoding_panel(result, config):
    features, labels = result['features'], result['labels']
    st.markdown('<div class="section">Encoding<small>What the network receives for this decision</small></div>',
                unsafe_allow_html=True)
    cols = st.columns(4)
    cols[0].metric('Features', len(features))
    cols[1].metric('Nonzero', sum(v != 0 for v in features))
    cols[2].metric('Seat slots', config.max_players)
    cols[3].metric('History slots', config.history_length)
    names = [s['segment'] for s in result['segments']]
    chosen = st.pills('Sections', names, selection_mode='multi', default=names, key='sections')
    rows = [row for row in core.feature_grid(config) if row['segment'] in chosen]
    if rows:
        st.plotly_chart(charts.encoding_figure(features, labels, rows), width='stretch',
                        config={'displayModeBar': False})
    else:
        st.info('Select at least one section.')
    st.caption('Seats are relative to the hero (hero, hero+1, ... clockwise); chip amounts are in big blinds; '
               'history rows run oldest (h01) to newest and are left-padded with zeros. Hover a cell for its name.')
    frame = pd.DataFrame({'index': range(len(features)), 'feature': labels, 'value': features})
    left, right = st.columns(2)
    left.caption('Segments')
    left.dataframe(pd.DataFrame(result['segments']), hide_index=True, width='stretch')
    right.caption('Nonzero features')
    right.dataframe(frame[frame.value != 0], hide_index=True, width='stretch')


def decision_explorer(policy, info=None):
    config = policy.config if policy else core.DEFAULT_CONFIG
    inputs, view = st.columns([5, 7], gap='large')
    with inputs:
        st.caption('Build a decision by hand. Seats are 0-based; the encoder reorders them starting at the hero.'
                   + (' The loaded model is heads-up, so the table has 2 seats.' if config.max_players == 2 else ''))
        a, b = st.columns(2)
        hole = a.text_input('Hole cards', 'As Kh')
        street = b.selectbox('Street', STREET_ORDER, index=1)
        board = a.text_input('Board (3/4/5 cards after preflop)', '2c 7d Th')
        big_blind = b.number_input('Big blind (chips)', 1, value=2)
        a, b, c = st.columns(3)
        if config.max_players == 2:  # a heads-up model only ever sees two seats
            seats = a.number_input('Players', 2, 2, 2, disabled=True, help='Fixed by the heads-up model')
        else:
            seats = a.number_input('Players', 2, config.max_players, core.default_seats(config))
        example = core.EXAMPLE_SPOTS.get(seats, {})
        hero = b.number_input('Hero seat', 0, seats - 1, example.get('hero', min(2, seats - 1)))
        button = c.number_input('Button seat', 0, seats - 1, example.get('button', min(2, seats - 1)))
        pot = st.number_input('Pot (chips, incl. current bets)', 0.0, value=example.get('pot', 19.0),
                              key=f'pot-{seats}')
        rows = pd.DataFrame({'seat': range(seats), 'stack': example.get('stack', [200.0] * seats),
                             'bet': example.get('bet', [0.0] * seats), 'active': example.get('active', [True] * seats)})
        seat_table = st.data_editor(rows, hide_index=True, disabled=['seat'], key=f'table-{seats}', width='stretch')
        history = st.text_area('Action history, oldest first: SEAT ACTION [CHIPS_ADDED] [STREET]',
                               example.get('history', ''), height=120, key=f'history-{seats}')
        to_call = seat_table['bet'].max() - seat_table['bet'][hero]
        legal = st.multiselect('Legal actions (suggested from to-call and stack; edit freely)', ACTION_ORDER,
                               default=core.suggested_legal_actions(to_call, seat_table['stack'][hero]),
                               format_func=core.ACTION_NAMES.get, key=f'legal-{to_call}-{hero}')
    try:
        state = core.build_state(hole_cards=hole, board=board, street=street, hero=hero, button=button,
                                 stacks=seat_table['stack'].tolist(), bets=seat_table['bet'].tolist(),
                                 active=[bool(x) for x in seat_table['active']], pot=pot, big_blind=big_blind,
                                 history=history, legal_actions=legal)
        result = core.explain(state, config, policy)
    except ValueError as exc:
        view.error(str(exc))
        return
    with view:
        poker_table(table.table_from_state(state), key='explorer-table', height=440)
        st.markdown(f'**To call:** {state.to_call:g} chips &nbsp; ' + legal_chips(result['legal_mask']),
                    unsafe_allow_html=True)
        probabilities_panel(result['probabilities'], result['legal_mask'], policy,
                            'No legal actions selected, so the model makes no prediction.', info)
    encoding_panel(result, config)


def start_hand():
    ss = st.session_state
    ss.game, ss.human = core.new_hand(ss.hand_number, seed=ss.seed, stack_bb=ss.stack_bb)
    ss.hand_id = f'{ss.session}-{ss.hand_number}'
    ss.log = [f'Hand {ss.hand_number + 1}: you are {"BTN/SB" if ss.human == 1 else "BB"}.']
    ss.counted = False
    ss.hand_number += 1


def human_move(action, amount=None):
    ss = st.session_state
    state = ss.game.observation()
    ss.game.step(action, amount)
    ss.log.append(f'{state.street} | You: {core.describe(state, action, amount)}')


def play_tab(policy, info=None):
    if policy is None:
        st.info('No model loaded. Load a checkpoint in the sidebar to play heads-up against it.')
        return
    ss = st.session_state
    a, b, c = st.columns([1, 1, 2], vertical_alignment='bottom')
    stack_bb = a.number_input('Stack (BB)', 10, 1000, 100)
    seed = b.number_input('Seed', 0, value=42)
    # Streamlit reruns this function on every interaction. Keep the active
    # hand in session state and reset it when the selected model changes.
    if c.button('New session', width='stretch') or 'game' not in ss or ss.policy_id != id(policy):
        ss.update(policy_id=id(policy), stack_bb=stack_bb, seed=seed, hand_number=0, total=0, completed=0,
                  rng=random.Random(seed + 1), session=ss.get('session', 0) + 1)
        start_hand()
    game, human = ss.game, ss.human
    ss.log += core.play_bot(game, human, policy, ss.rng)
    poker_table(table.table_from_game(game, human, ss.hand_id), key='play-table', height=500)
    controls, log = st.columns([3, 2], gap='large')
    with controls:
        if not game.finished:
            state = game.observation()
            st.markdown(f'{cards_html(game.initial_cards[human])} &nbsp; **{state.street}**, pot {state.pot}, '
                        f'to call {min(state.to_call, state.stacks[human])}', unsafe_allow_html=True)
            cols = st.columns(3, vertical_alignment='bottom')
            if 'f' in state.legal_actions:
                cols[0].button('Fold', on_click=human_move, args=('f',), width='stretch')
            cols[1].button('Check' if state.to_call == 0 else 'Call', on_click=human_move, args=('cc',),
                           width='stretch', type='primary')
            if 'cbr' in state.legal_actions:
                amount = cols[2].number_input('Raise to', state.min_raise_to, state.max_raise_to,
                                              raise_size(state), key=f'raise-{len(game.history)}')
                cols[2].button('Raise', on_click=human_move, args=('cbr', int(amount)), width='stretch')
            with st.expander('What would the model do in your spot?'):
                mask = {action: action in state.legal_actions for action in ACTION_ORDER}
                probabilities_panel(policy.predict(state), mask, policy, 'No prediction for this spot.', info)
        else:
            result = game.result()
            # The completed hand remains visible across reruns; count its
            # payoff once, then wait for the user to start the next hand.
            if not ss.counted:
                ss.total += result['payoffs'][human]
                ss.completed += 1
                ss.counted = True
            payoff = result['payoffs'][human] / 2
            message = f'Hand result: {payoff:+.1f} BB' + (' (showdown)' if result['showdown'] else '')
            (st.success if payoff > 0 else st.info if payoff == 0 else st.error)(message)
            st.button('Next hand', on_click=start_hand, type='primary')
        st.metric(f'Session ({ss.completed} completed hands)', f'{ss.total / 2:+.1f} BB')
    with log:
        st.caption('Hand log: heads-up no-limit, blinds 1/2, stacks reset each hand, positions alternate. PokerKit '
                   "settles the hand; the bot samples its legal probabilities and uses the repo's fixed sizing. "
                   + ('The model was trained heads-up.' if policy.config.max_players == 2 else
                      f'This {policy.config.max_players}-seat model is playing outside most of its training.')
                   + (" It had no fold examples in training, so ignore its fold probability." if info and info.get('no_fold')
                      else ''))
        st.code('\n'.join(ss.log), language=None, wrap_lines=True)


st.markdown(CSS, unsafe_allow_html=True)
policy, info = sidebar_model()
header(info)
explorer, play = st.tabs(['Decision explorer', 'Play vs bot'])
with explorer:
    decision_explorer(policy, info)
with play:
    play_tab(policy, info)
