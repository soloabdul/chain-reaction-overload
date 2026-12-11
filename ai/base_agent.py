"""Abstract base class for AI agents and fast tactical move ordering."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from config import EMPTY
from core.adapter import HeuristicFunction
from domain.heuristics import CriticalClusterBFSHeuristic
from domain.rules import get_topology
from domain.state import ChainReactionState
from ai.metrics import SearchMetrics


def order_moves_fast(state: ChainReactionState) -> list[tuple[int, int]]:
    """
    Orders legal moves in O(N) without expanding child states, aligning with
    the tactical heuristic:
      1. Moves that trigger an immediate explosion (especially beside enemies).
      2. Safe corner cells (critical_mass == 2), then safe cells reaching critical mass.
      3. Demote moves directly adjacent to an enemy critical cell unless exploding.
    """
    legal_moves = state.get_legal_moves()
    if len(legal_moves) <= 1:
        return legal_moves

    neighbors, critical_masses = get_topology(state.rows, state.cols)
    owners = state.owners
    counts = state.counts
    cols = state.cols
    player = state.current_player
    opponent = state.opponent

    def priority(move: tuple[int, int]) -> int:
        r, c = move
        idx = r * cols + c
        cm = critical_masses[idx]
        cnt = counts[idx]
        owner = owners[idx]

        # 1. Immediate explosion
        if owner == player and cnt == cm - 1:
            enemy_neighbors = sum(1 for nb in neighbors[idx] if owners[nb] == opponent)
            return 80 + enemy_neighbors * 25

        score = 0
        # 2. Penalize placing next to an enemy bomb (high capture risk)
        adjacent_enemy_bomb = any(
            owners[nb] == opponent and counts[nb] == critical_masses[nb] - 1
            for nb in neighbors[idx]
        )
        if adjacent_enemy_bomb:
            score -= 30

        # 3. Positional value: corners > edges > interior
        if cm == 2:
            score += 24
        elif cm == 3:
            score += 12

        # 4. Advancing a cell to critical mass safely
        if owner == player:
            score += 8 + cnt * 4
            if cnt + 1 == cm - 1:
                score += 10
        elif owner == EMPTY:
            score += 4

        return score

    legal_moves.sort(key=priority, reverse=True)
    return legal_moves


class BaseAgent(ABC):
    """Common interface implemented by all search-based AI agents."""

    def __init__(
        self,
        name: str,
        heuristic: Optional[HeuristicFunction] = None,
    ) -> None:
        self._name = name
        self._heuristic: HeuristicFunction = heuristic or CriticalClusterBFSHeuristic()

    @property
    def name(self) -> str:
        return self._name

    @property
    def heuristic(self) -> HeuristicFunction:
        return self._heuristic

    @abstractmethod
    def choose_move(self, state: ChainReactionState) -> SearchMetrics:
        """Selects the best legal move for `state.current_player` and returns metrics."""
        raise NotImplementedError