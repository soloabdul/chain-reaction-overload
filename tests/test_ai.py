"""Unit tests verifying AI agents, exact Alpha-Beta equivalence, and pruning gains."""

from random import Random

from ai.alphabeta_agent import AlphaBetaAgent
from ai.beam_alphabeta_agent import BeamAlphaBetaAgent
from ai.greedy_agent import GreedyAgent
from ai.metrics import format_metrics_table
from ai.minimax_agent import MinimaxAgent
from config import EMPTY, PLAYER_1, PLAYER_2
from domain.problem import ChainReactionProblem
from domain.rules import apply_move_fast
from domain.state import ChainReactionState


def _winning_in_one_state() -> ChainReactionState:
    """
    3x3 state where P1 has a critical corner at (0,0) adjacent to P2's only orb at (0,1).
    Playing (0,0) immediately eliminates P2 and wins the game.
    """
    owners = (
        PLAYER_1, PLAYER_2, EMPTY,
        EMPTY,    EMPTY,    EMPTY,
        EMPTY,    EMPTY,    EMPTY,
    )
    counts = (
        1, 1, 0,
        0, 0, 0,
        0, 0, 0,
    )
    return ChainReactionState(3, 3, owners, counts, current_player=PLAYER_1, turn_count=4)


def test_all_agents_find_immediate_win():
    state = _winning_in_one_state()
    agents = [
        GreedyAgent(),
        MinimaxAgent(depth=2),
        AlphaBetaAgent(depth=2),
        BeamAlphaBetaAgent(depth=2, beam_width=4),
    ]
    for agent in agents:
        metrics = agent.choose_move(state)
        assert metrics.best_move == (0, 0), f"{agent.name} missed immediate win"
        after = apply_move_fast(state, *metrics.best_move)
        assert after.get_winner() == PLAYER_1


def test_greedy_matches_depth_one_minimax():
    problem = ChainReactionProblem(rows=4, cols=4)
    state = problem.get_random_state(Random(7), plies=6)

    greedy = GreedyAgent().choose_move(state)
    mm1 = MinimaxAgent(depth=1).choose_move(state)

    assert greedy.score == mm1.score
    assert greedy.best_move == mm1.best_move


def test_alphabeta_matches_minimax_score_with_major_pruning():
    problem = ChainReactionProblem(rows=4, cols=4)
    state = problem.get_random_state(Random(42), plies=8)

    mm = MinimaxAgent(depth=3).choose_move(state)
    ab_no_order = AlphaBetaAgent(depth=3, use_move_ordering=False).choose_move(state)
    ab_ordered = AlphaBetaAgent(depth=3, use_move_ordering=True).choose_move(state)

    # Exact mathematical equivalence of minimax value
    assert ab_no_order.score == mm.score
    assert ab_ordered.score == mm.score

    # Significant pruning compared to raw Minimax
    assert ab_ordered.cutoffs > 0
    assert ab_no_order.cutoffs > 0
    assert ab_ordered.nodes_expanded < mm.nodes_expanded * 0.5
    assert ab_no_order.nodes_expanded < mm.nodes_expanded * 0.5


def test_beam_alphabeta_reduces_search_on_standard_board():
    problem = ChainReactionProblem(rows=6, cols=6)
    state = problem.get_random_state(Random(99), plies=10)

    ab = AlphaBetaAgent(depth=3).choose_move(state)
    beam = BeamAlphaBetaAgent(depth=3, beam_width=5).choose_move(state)

    assert beam.best_move is not None
    assert state.is_legal_move(*beam.best_move)
    assert beam.nodes_expanded < ab.nodes_expanded

    table = format_metrics_table([ab, beam])
    assert "Alpha-Beta" in table
    assert "Beam+AB" in table