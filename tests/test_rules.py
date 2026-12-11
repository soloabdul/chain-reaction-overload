"""Unit tests verifying core Chain-Reaction rules, explosions, and termination."""

import pytest

from config import EMPTY, PLAYER_1, PLAYER_2
from domain.action import PlaceOrbAction
from domain.rules import apply_move, apply_move_fast, get_critical_mass
from domain.state import ChainReactionState


def test_critical_masses():
    rows, cols = 6, 6
    assert get_critical_mass(rows, cols, 0, 0) == 2  # Corner
    assert get_critical_mass(rows, cols, 5, 5) == 2  # Corner
    assert get_critical_mass(rows, cols, 0, 3) == 3  # Edge
    assert get_critical_mass(rows, cols, 3, 5) == 3  # Edge
    assert get_critical_mass(rows, cols, 2, 2) == 4  # Interior


def test_illegal_move_on_opponent_cell():
    state = ChainReactionState.initial(4, 4)
    state = apply_move_fast(state, 0, 0)  # P1 places at (0, 0)
    assert state.current_player == PLAYER_2
    assert not state.is_legal_move(0, 0)
    with pytest.raises(ValueError):
        apply_move_fast(state, 0, 0)


def test_corner_explosion_captures_opponent():
    state = ChainReactionState.initial(4, 4)
    state = apply_move_fast(state, 0, 0)  # P1: (0,0) = R1
    state = apply_move_fast(state, 0, 1)  # P2: (0,1) = B1
    next_state, frames = apply_move(state, 0, 0, record_frames=True)  # P1 explodes (0,0)

    # (0,0) becomes empty; (0,1) captured with 2 Red orbs; (1,0) gets 1 Red orb
    assert next_state.get_owner(0, 0) == EMPTY
    assert next_state.get_count(0, 0) == 0
    assert next_state.get_owner(0, 1) == PLAYER_1
    assert next_state.get_count(0, 1) == 2
    assert next_state.get_owner(1, 0) == PLAYER_1
    assert next_state.get_count(1, 0) == 1
    assert next_state.get_winner() == PLAYER_1
    assert len(frames) == 2  # Placement frame + 1 explosion wave


def test_multi_wave_chain_reaction_and_no_infinite_loop():
    # Setup a 2x2 board fully primed to trigger a cascading win without looping forever
    owners = (
        PLAYER_1, PLAYER_2,
        PLAYER_2, PLAYER_2,
    )
    counts = (
        1, 1,
        1, 1,
    )
    state = ChainReactionState(2, 2, owners, counts, current_player=PLAYER_1, turn_count=4)
    next_state, frames = apply_move(state, 0, 0, record_frames=True)

    assert next_state.is_terminal()
    assert next_state.get_winner() == PLAYER_1
    assert PLAYER_2 not in next_state.owners
    assert len(frames) >= 2


def test_state_immutability_hashing_and_action_contract():
    s1 = ChainReactionState.initial(4, 4)
    s2 = ChainReactionState.initial(4, 4)
    assert s1 == s2
    assert hash(s1) == hash(s2)

    action = PlaceOrbAction(1, 1)
    successors = action.apply(s1)
    assert len(successors) == 1
    assert s1.get_count(1, 1) == 0  # Original state untouched
    assert successors[0].get_count(1, 1) == 1