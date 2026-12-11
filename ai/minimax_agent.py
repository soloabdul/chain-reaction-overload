"""Standard depth-limited Minimax agent (unpruned reference engine)."""

from __future__ import annotations

import math
import time
from typing import Optional

from ai.base_agent import BaseAgent
from ai.metrics import SearchMetrics
from config import DEFAULT_SEARCH_DEPTH, PLAYER_1
from core.adapter import HeuristicFunction
from domain.rules import apply_move_fast
from domain.state import ChainReactionState


class MinimaxAgent(BaseAgent):
    """
    Depth-limited Minimax search without pruning.
    PLAYER_1 maximizes `heuristic.get_h(s)`; PLAYER_2 minimizes it.
    """

    def __init__(
        self,
        depth: int = DEFAULT_SEARCH_DEPTH,
        heuristic: Optional[HeuristicFunction] = None,
    ) -> None:
        if depth < 1:
            raise ValueError("Search depth must be at least 1.")
        super().__init__(name=f"Minimax (d={depth})", heuristic=heuristic)
        self._depth = depth
        self._nodes = 0

    @property
    def depth(self) -> int:
        return self._depth

    def choose_move(self, state: ChainReactionState) -> SearchMetrics:
        start = time.perf_counter()
        self._nodes = 0

        legal_moves = state.get_legal_moves()
        if not legal_moves:
            return SearchMetrics(
                algorithm=self.name,
                best_move=None,
                score=self.heuristic.get_h(state),
                depth=self._depth,
                nodes_expanded=0,
                cutoffs=0,
                elapsed_ms=(time.perf_counter() - start) * 1000.0,
            )

        maximizing = state.current_player == PLAYER_1
        best_score = -math.inf if maximizing else math.inf
        best_move: tuple[int, int] = legal_moves[0]

        for move in legal_moves:
            child = apply_move_fast(state, move[0], move[1])
            score = self._minimax(child, self._depth - 1)

            if maximizing:
                if score > best_score:
                    best_score = score
                    best_move = move
            else:
                if score < best_score:
                    best_score = score
                    best_move = move

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return SearchMetrics(
            algorithm=self.name,
            best_move=best_move,
            score=best_score,
            depth=self._depth,
            nodes_expanded=self._nodes,
            cutoffs=0,
            elapsed_ms=elapsed_ms,
        )

    def _minimax(self, state: ChainReactionState, depth: int) -> float:
        self._nodes += 1
        if depth == 0 or state.is_terminal():
            return self.heuristic.get_h(state)

        maximizing = state.current_player == PLAYER_1
        legal_moves = state.get_legal_moves()

        if maximizing:
            value = -math.inf
            for move in legal_moves:
                child = apply_move_fast(state, move[0], move[1])
                value = max(value, self._minimax(child, depth - 1))
            return value

        value = math.inf
        for move in legal_moves:
            child = apply_move_fast(state, move[0], move[1])
            value = min(value, self._minimax(child, depth - 1))
        return value