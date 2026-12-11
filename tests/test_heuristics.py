"""Unit tests for BFS critical-cluster detection, heuristics, and Problem contract."""

from random import Random

from config import EMPTY, PLAYER_1, PLAYER_2
from domain.heuristics import (
    WIN_SCORE,
    CriticalClusterBFSHeuristic,
    SimpleOrbHeuristic,
    find_critical_clusters_bfs,
)
from domain.problem import ChainReactionProblem
from domain.state import ChainReactionState


def _swap_players(state: ChainReactionState) -> ChainReactionState:
    swapped_owners = tuple(
        PLAYER_2 if o == PLAYER_1 else (PLAYER_1 if o == PLAYER_2 else EMPTY)
        for o in state.owners
    )
    next_player = PLAYER_2 if state.current_player == PLAYER_1 else PLAYER_1
    return ChainReactionState(
        rows=state.rows,
        cols=state.cols,
        owners=swapped_owners,
        counts=state.counts,
        current_player=next_player,
        turn_count=state.turn_count,
    )


def test_bfs_finds_connected_critical_clusters():
    # 3x3 board:
    # (0,0)=R1 (corner, cm=2 -> critical)
    # (0,1)=R2 (edge,   cm=3 -> critical)  -> connected to (0,0) => cluster of size 2
    # (2,2)=R1 (corner, cm=2 -> critical)  -> isolated => cluster of size 1
    # (1,1)=R2 (center, cm=4 -> NOT critical)
    owners = (
        PLAYER_1, PLAYER_1, EMPTY,
        EMPTY,    PLAYER_1, EMPTY,
        EMPTY,    EMPTY,    PLAYER_1,
    )
    counts = (
        1, 2, 0,
        0, 2, 0,
        0, 0, 1,
    )
    state = ChainReactionState(3, 3, owners, counts, current_player=PLAYER_1, turn_count=4)
    clusters = find_critical_clusters_bfs(state, PLAYER_1)
    sizes = sorted(len(c) for c in clusters)
    assert sizes == [1, 2]


def test_heuristic_anti_symmetry():
    owners = (
        PLAYER_1, PLAYER_1, EMPTY, EMPTY,
        EMPTY,    EMPTY,    EMPTY, EMPTY,
        EMPTY,    EMPTY,    EMPTY, PLAYER_2,
        EMPTY,    EMPTY,    EMPTY, PLAYER_2,
    )
    counts = (
        1, 2, 0, 0,
        0, 0, 0, 0,
        0, 0, 0, 1,
        0, 0, 0, 1,
    )
    state = ChainReactionState(4, 4, owners, counts, current_player=PLAYER_1, turn_count=5)
    swapped = _swap_players(state)

    bfs_h = CriticalClusterBFSHeuristic()
    simple_h = SimpleOrbHeuristic()

    assert bfs_h.get_h(state) == -bfs_h.get_h(swapped)
    assert simple_h.get_h(state) == -simple_h.get_h(swapped)


def test_terminal_win_and_loss_scores():
    p1_win = ChainReactionState(
        3, 3,
        owners=(PLAYER_1,) + (EMPTY,) * 8,
        counts=(1,) + (0,) * 8,
        current_player=PLAYER_2,
        turn_count=6,
    )
    p2_win = _swap_players(p1_win)

    h = CriticalClusterBFSHeuristic()
    assert h.get_h(p1_win) == WIN_SCORE - 6
    assert h.get_h(p2_win) == -(WIN_SCORE - 6)


def test_vulnerability_penalty_adjacent_to_enemy_critical():
    # Safe state: P1 non-critical edge at (0,1), P2 critical corner far away at (3,3)
    safe_owners = [EMPTY] * 16
    safe_counts = [0] * 16
    safe_owners[1] = PLAYER_1   # (0,1) edge, 1 orb (not critical)
    safe_counts[1] = 1
    safe_owners[15] = PLAYER_2  # (3,3) corner, 1 orb (critical, far away)
    safe_counts[15] = 1
    safe_state = ChainReactionState(
        4, 4,
        owners=tuple(safe_owners),
        counts=tuple(safe_counts),
        current_player=PLAYER_1,
        turn_count=2,
    )

    # Threatened state: exact same pieces, but P2's critical corner is at (0,0) right beside P1
    threatened_owners = [EMPTY] * 16
    threatened_counts = [0] * 16
    threatened_owners[1] = PLAYER_1  # (0,1) edge, 1 orb (threatened!)
    threatened_counts[1] = 1
    threatened_owners[0] = PLAYER_2  # (0,0) corner, 1 orb (critical bomb)
    threatened_counts[0] = 1
    threatened_state = ChainReactionState(
        4, 4,
        owners=tuple(threatened_owners),
        counts=tuple(threatened_counts),
        current_player=PLAYER_1,
        turn_count=2,
    )

    h = CriticalClusterBFSHeuristic()
    # Safe: 3.0 - 6.0 = -3.0 | Threatened: -9.0 - 6.0 = -15.0
    assert h.get_h(threatened_state) < h.get_h(safe_state)


    
def test_problem_contract_and_random_state():
    problem = ChainReactionProblem(rows=4, cols=4)
    init = problem.get_initial_state()
    assert not problem.is_goal(init)
    assert len(problem.get_actions()) == 16
    assert len(problem.get_legal_actions(init)) == 16

    rand_state = problem.get_random_state(Random(42), plies=6)
    assert rand_state.turn_count > 0
    assert not problem.is_goal(rand_state)