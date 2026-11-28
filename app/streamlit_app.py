"""PokerBot demo: PYTHONPATH=src streamlit run app/streamlit_app.py"""

import os
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import core  # noqa: E402
from pokerbot.encoding.encoder import ACTION_ORDER, STREET_ORDER  # noqa: E402
from pokerbot.play.environment import raise_size  # noqa: E402

st.set_page_config(page_title='PokerBot demo', layout='wide')

# Default explorer spot, 3 players, blinds 1/2, button = seat 2: button opens to 6, SB folds,
# BB calls; on the flop BB bets 6 and the hero (button) must respond.
EXAMPLE_SEATS = {'stack': [199.0, 188.0, 194.0], 'bet': [0.0, 6.0, 0.0], 'active': [False, True, True]}
EXAMPLE_HISTORY = '2 cbr 6 preflop\n0 f 0 preflop\n1 cc 4 preflop\n1 cbr 6 flop'


@st.cache_resource(show_spinner='Loading model...')
def cached_model(source):
    return core.load_model(source)


def sidebar_model():
    st.sidebar.header('Model')
    path = st.sidebar.text_input('Checkpoint path (best.pt)', os.environ.get('POKERBOT_CHECKPOINT', ''))
    upload = st.sidebar.file_uploader('...or upload a .pt checkpoint', type=['pt'])
    source = upload.getvalue() if upload else path.strip()
    if not source:
        st.sidebar.info('No model loaded. The encoding view still works; probabilities and play need a model.')
        return None
    try:
        policy, info = cached_model(source)
    except Exception as exc:  # show any load failure instead of crashing the demo
        st.sidebar.error(f'Could not load checkpoint: {exc}')
        return None
    st.sidebar.success(f'Loaded: {upload.name if upload else Path(path).name}')
    if info['demo_note']:
        st.sidebar.warning(info['demo_note'])
    st.sidebar.json(info, expanded=False)
    return policy


def probability_chart(probabilities, legal_mask):
    data = pd.DataFrame({'action': [core.ACTION_NAMES[a] for a in ACTION_ORDER],
                         'probability': [probabilities[a] for a in ACTION_ORDER],
                         'legal': ['legal' if legal_mask[a] else 'masked' for a in ACTION_ORDER]})
    chart = alt.Chart(data).mark_bar().encode(
        x=alt.X('action', sort=None, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y('probability', scale=alt.Scale(domain=[0, 1])),
        color=alt.Color('legal', scale=alt.Scale(domain=['legal', 'masked'], range=['#2b6cb0', '#cbd5e0'])),
        tooltip=['action', alt.Tooltip('probability', format='.3f'), 'legal'])
    st.altair_chart(chart, width='stretch')


def encoding_panel(result, config):
    features, labels = result['features'], result['labels']
    st.subheader('Encoding')
    st.markdown(f'**{len(features)} features** (max_players={config.max_players}, '
                f'history_length={config.history_length}); {sum(v != 0 for v in features)} nonzero. '
                'Seats are relative to the hero; chip amounts are in big blinds; history slots run '
                'oldest (h01) to newest, left-padded with zeros.')
    group = [next(s['segment'] for s in result['segments'] if s['start'] <= i < s['stop'])
             for i in range(len(features))]
    frame = pd.DataFrame({'index': range(len(features)), 'value': features, 'feature': labels, 'segment': group})
    chart = alt.Chart(frame).mark_bar().encode(
        x=alt.X('index:Q', title='feature index', scale=alt.Scale(domain=[0, len(features)])),
        y=alt.Y('value:Q', title='value (symlog scale)', scale=alt.Scale(type='symlog')),
        color=alt.Color('segment:N', sort=None, scale=alt.Scale(scheme='tableau20'),
                        legend=alt.Legend(columns=2)),
        tooltip=['index', 'feature', 'segment', alt.Tooltip('value', format='.3f')]).properties(height=220)
    st.altair_chart(chart, width='stretch')
    left, right = st.columns(2)
    left.caption('Segments')
    left.dataframe(pd.DataFrame(result['segments']), hide_index=True, width='stretch')
    right.caption('Nonzero features')
    right.dataframe(frame[frame.value != 0][['index', 'feature', 'value']], hide_index=True,
                    width='stretch')


def decision_explorer(policy):
    config = policy.config if policy else core.DEFAULT_CONFIG
    st.caption('Build a decision by hand, see what the encoder feeds the network, and (with a model) '
               'the masked action probabilities. Seats are 0-based; the encoder reorders them starting at the hero.')
    a, b, c = st.columns(3)
    hole = a.text_input('Hole cards', 'As Kh')
    street = a.selectbox('Street', STREET_ORDER, index=1)
    board = a.text_input('Board (3/4/5 cards after preflop)', '2c 7d Th')
    seats = b.number_input('Players at table', 2, config.max_players, min(3, config.max_players))
    hero = b.number_input('Hero seat', 0, seats - 1, min(2, seats - 1))
    button = b.number_input('Button seat', 0, seats - 1, min(2, seats - 1))
    big_blind = c.number_input('Big blind (chips)', 1, value=2)
    pot = c.number_input('Pot (chips, incl. current bets)', 0.0, value=19.0)
    rows = pd.DataFrame({'seat': range(seats), 'stack': [200.0] * seats, 'bet': [0.0] * seats,
                         'active': [True] * seats})
    if seats == 3:  # matches the default history below
        rows.update(pd.DataFrame(EXAMPLE_SEATS))
    table = st.data_editor(rows, hide_index=True, disabled=['seat'], key=f'table-{seats}')
    history = st.text_area('Action history, oldest first: SEAT ACTION [CHIPS_ADDED] [STREET]',
                           EXAMPLE_HISTORY if seats == 3 else '', height=120, key=f'history-{seats}')
    to_call = table.bet.max() - table.bet[hero]
    legal = st.multiselect('Legal actions (suggested from to-call and stack; edit freely)', ACTION_ORDER,
                           default=core.suggested_legal_actions(to_call, table['stack'][hero]),
                           format_func=core.ACTION_NAMES.get, key=f'legal-{to_call}-{hero}')
    try:
        state = core.build_state(hole_cards=hole, board=board, street=street, hero=hero, button=button,
                                 stacks=table['stack'].tolist(), bets=table.bet.tolist(),
                                 active=[bool(x) for x in table.active], pot=pot, big_blind=big_blind,
                                 history=history, legal_actions=legal)
        result = core.explain(state, config, policy)
    except ValueError as exc:
        st.error(str(exc))
        return
    left, right = st.columns([1, 2])
    left.markdown(f'**To call:** {state.to_call:g} chips')
    left.markdown('**Legal mask:** ' + '  '.join(f"{'✅' if ok else '❌'} {core.ACTION_NAMES[a]}"
                                                for a, ok in result['legal_mask'].items()))
    with right:
        if result['probabilities'] is not None:
            probability_chart(result['probabilities'], result['legal_mask'])
        elif policy is None:
            st.info('No model loaded: load a checkpoint in the sidebar to see action probabilities.')
        else:
            st.warning('No legal actions selected, so the model makes no prediction.')
    encoding_panel(result, config)


def start_hand():
    ss = st.session_state
    ss.game, ss.human = core.new_hand(ss.hand_number, seed=ss.seed, stack_bb=ss.stack_bb)
    ss.log = [f'Hand {ss.hand_number + 1}: you are {"BTN/SB" if ss.human == 1 else "BB"}.']
    ss.counted = False
    ss.hand_number += 1


def human_move(action, amount=None):
    ss = st.session_state
    state = ss.game.observation()
    ss.game.step(action, amount)
    ss.log.append(f'{state.street} | You: {core.describe(state, action, amount)}')


def play_tab(policy):
    if policy is None:
        st.info('No model loaded. Load a checkpoint in the sidebar to play heads-up against it.')
        return
    st.caption('Heads-up no-limit, blinds 1/2, no rake, stacks reset each hand, positions alternate. Rules and '
               'payouts come from PokerKit (HeadsUpGame). The bot samples from its legal probabilities and uses '
               "the repo's fixed sizing (open 3 BB, else raise half the pot). "
               f'The model encodes up to {policy.config.max_players} seats; heads-up uses 2 of them.')
    ss = st.session_state
    a, b, c = st.columns([1, 1, 2])
    stack_bb = a.number_input('Stack (BB)', 10, 1000, 100)
    seed = b.number_input('Seed', 0, value=42)
    if c.button('New session', width='stretch') or 'game' not in ss or ss.policy_id != id(policy):
        ss.update(policy_id=id(policy), stack_bb=stack_bb, seed=seed, hand_number=0, total=0, completed=0,
                  rng=random.Random(seed + 1))
        start_hand()
    game, human = ss.game, ss.human
    ss.log += core.play_bot(game, human, policy, ss.rng)
    left, right = st.columns([3, 2])
    with left:
        st.markdown(f'### Your cards: {" ".join(game.initial_cards[human])}')
        st.markdown(f'**Board:** {" ".join(game.board) or "(none)"}')
        if not game.finished:
            state = game.observation()
            st.markdown(f'**{state.street}** | pot {state.pot} | your stack {state.stacks[human]} | '
                        f'bot stack {state.stacks[1 - human]} | to call {min(state.to_call, state.stacks[human])}')
            cols = st.columns(3)
            if 'f' in state.legal_actions:
                cols[0].button('Fold', on_click=human_move, args=('f',), width='stretch')
            cols[1].button('Check' if state.to_call == 0 else 'Call', on_click=human_move, args=('cc',),
                           width='stretch')
            if 'cbr' in state.legal_actions:
                amount = cols[2].number_input('Raise to', state.min_raise_to, state.max_raise_to,
                                              raise_size(state), key=f'raise-{len(game.history)}')
                cols[2].button('Raise', on_click=human_move, args=('cbr', int(amount)), width='stretch')
        else:
            result = game.result()
            if not ss.counted:
                ss.total += result['payoffs'][human]
                ss.completed += 1
                ss.counted = True
            if result['showdown']:
                st.markdown(f'**Bot cards:** {" ".join(result["hole_cards"][1 - human])}')
            st.success(f'Hand result: {result["payoffs"][human] / 2:+.1f} BB')
            st.button('Next hand', on_click=start_hand, type='primary')
        st.metric(f'Session ({ss.completed} completed hands)', f'{ss.total / 2:+.1f} BB')
    right.caption('Hand log')
    right.code('\n'.join(ss.log), language=None, wrap_lines=True)


st.title('PokerBot demo')
policy = sidebar_model()
explorer, play = st.tabs(['Decision explorer', 'Play vs bot'])
with explorer:
    decision_explorer(policy)
with play:
    play_tab(policy)
