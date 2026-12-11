"""Heuristic evaluation functions for Chain-Reaction Overload (including BFS cluster analysis)."""

from __future__ import annotations

from collections import deque

from config import PLAYER_1, PLAYER_2
from core.adapter import HeuristicFunction, State
from domain.rules import get_topology
from domain.state import ChainReactionState

WIN_SCORE: float = 100_000.0


def find_critical_clusters_bfs(
    state: ChainReactionState,
    player: int,
) -> list[list[int]]:
    """
    Uses Breadth-First Search (BFS) to find all orthogonally connected components
    of `player`'s critical cells (cells where count == critical_mass - 1).

    A large connected cluster of critical cells represents an explosive chain
    waiting to trigger in a single move.
    """
    neighbors, critical_masses = get_topology(state.rows, state.cols)
    owners = state.owners
    counts = state.counts
    size = state.rows * state.cols

    is_critical = [
        owners[i] == player and counts[i] == critical_masses[i] - 1
        for i in range(size)
    ]

    visited = [False] * size
    clusters: list[list[int]] = []

    for start_idx in range(size):
        if not is_critical[start_idx] or visited[start_idx]:
            continue

        # Standard BFS traversal over connected critical cells
        queue: deque[int] = deque([start_idx])
        visited[start_idx] = True
        component: list[int] = []

        while queue:
            curr = queue.popleft()
            component.append(curr)
            for nb in neighbors[curr]:
                if is_critical[nb] and not visited[nb]:
                    visited[nb] = True
                    queue.append(nb)

        clusters.append(component)

    return clusters


class SimpleOrbHeuristic(HeuristicFunction):
    """
    Baseline heuristic: raw orb differential (Player 1 orbs - Player 2 orbs).
    Useful for academic comparison against the tactical BFS heuristic.
    """

    def get_h(self, s: State) -> float:
        assert isinstance(s, ChainReactionState)
        winner = s.get_winner()
        if winner == PLAYER_1:
            return WIN_SCORE - s.turn_count
        if winner == PLAYER_2:
            return -(WIN_SCORE - s.turn_count)
        return float(s.count_orbs(PLAYER_1) - s.count_orbs(PLAYER_2))


class CriticalClusterBFSHeuristic(HeuristicFunction):
    """
    Tactical heuristic combining:
      1. Terminal win/loss detection (preferring faster wins).
      2. Orb count advantage.
      3. Positional control (corners > edges > interior cells).
      4. Threat & vulnerability analysis against adjacent enemy critical cells.
      5. BFS-detected connected critical clusters (explosive chain potential).

    Convention:
      - Positive score favors PLAYER_1 (Red / Maximizer).
      - Negative score favors PLAYER_2 (Blue / Minimizer).
    """

    def __init__(
        self,
        orb_weight: float = 1.0,
        corner_weight: float = 3.0,
        edge_weight: float = 2.0,
        critical_bonus: float = 2.0,
        vulnerability_penalty: float = 5.0,
        safe_cluster_weight: float = 2.5,
    ) -> None:
        self._orb_weight = orb_weight
        self._corner_weight = corner_weight
        self._edge_weight = edge_weight
        self._critical_bonus = critical_bonus
        self._vulnerability_penalty = vulnerability_penalty
        self._safe_cluster_weight = safe_cluster_weight

    def get_h(self, s: State) -> float:
        assert isinstance(s, ChainReactionState)
        winner = s.get_winner()
        if winner == PLAYER_1:
            return WIN_SCORE - s.turn_count
        if winner == PLAYER_2:
            return -(WIN_SCORE - s.turn_count)

        p1_score = self._evaluate_side(s, PLAYER_1)
        p2_score = self._evaluate_side(s, PLAYER_2)
        return p1_score - p2_score

    def evaluate_for_player(self, state: ChainReactionState, player: int) -> float:
        """Returns the heuristic score from `player`'s perspective (higher is better)."""
        score_p1 = self.get_h(state)
        return score_p1 if player == PLAYER_1 else -score_p1

    def _evaluate_side(self, state: ChainReactionState, player: int) -> float:
        opponent = PLAYER_2 if player == PLAYER_1 else PLAYER_1
        neighbors, critical_masses = get_topology(state.rows, state.cols)
        owners = state.owners
        counts = state.counts
        size = state.rows * state.cols

        score = 0.0

        for idx in range(size):
            if owners[idx] != player:
                continue

            orbs = counts[idx]
            cm = critical_masses[idx]
            score += orbs * self._orb_weight

            # Check whether any adjacent enemy cell is primed to explode into this cell
            adjacent_enemy_critical = any(
                owners[nb] == opponent and counts[nb] == critical_masses[nb] - 1
                for nb in neighbors[idx]
            )

            if adjacent_enemy_critical:
                # Cells close to exploding next to an enemy bomb are highly vulnerable
                score -= self._vulnerability_penalty * (5 - cm)
            else:
                if cm == 2:
                    score += self._corner_weight
                elif cm == 3:
                    score += self._edge_weight

                if orbs == cm - 1:
                    score += self._critical_bonus

        # BFS component analysis: reward safe multi-cell critical chains
        clusters = find_critical_clusters_bfs(state, player)
        for cluster in clusters:
            if len(cluster) < 2:
                continue

            cluster_exposed = any(
                owners[nb] == opponent and counts[nb] == critical_masses[nb] - 1
                for cell_idx in cluster
                for nb in neighbors[cell_idx]
            )
            if cluster_exposed:
                score -= self._safe_cluster_weight * len(cluster)
            else:
                score += self._safe_cluster_weight * len(cluster)

        return score