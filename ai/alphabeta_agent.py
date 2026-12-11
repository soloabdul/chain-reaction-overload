"""Depth-limited Alpha-Beta Pruning agent with optional tactical move ordering."""

from __future__ import annotations

import math
import time
from typing import Optional

from ai.base_agent import BaseAgent, order_moves_fast
from ai.metrics import SearchMetrics
from config import DEFAULT_SEARCH_DEPTH, PLAYER_1
from core.adapter import HeuristicFunction
from domain.rules import apply_move_fast
from domain.state import ChainReactionState


class AlphaBetaAgent(BaseAgent):
    """
    Exact Minimax with Alpha-Beta pruning.
    Produces the exact same minimax root value as `MinimaxAgent` while pruning
    provably suboptimal branches.
    """

    def __init__(
        self,
        depth: int = DEFAULT_SEARCH_DEPTH,
        heuristic: Optional[HeuristicFunction] = None,
        use_move_ordering: bool = True,
    ) -> None:
        if depth < 1:
            raise ValueError("Search depth must be at least 1.")
        label = f"Alpha-Beta (d={depth})" if use_move_ordering else f"AB-NoOrder (d={depth})"
        super().__init__(name=label, heuristic=heuristic)
        self._depth = depth
        self._use_move_ordering = use_move_ordering
        self._nodes = 0
        self._cutoffs = 0

    @property
    def depth(self) -> int:
        return self._depth

    def choose_move(self, state: ChainReactionState) -> SearchMetrics:
        start = time.perf_counter()
        self._nodes = 0
        self._cutoffs = 0

        legal_moves = (
            order_moves_fast(state) if self._use_move_ordering else state.get_legal_moves()
        )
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
        alpha = -math.inf
        beta = math.inf
        best_score = -math.inf if maximizing else math.inf
        best_move: tuple[int, int] = legal_moves[0]

        for move in legal_moves:
            child = apply_move_fast(state, move[0], move[1])
            score = self._alphabeta(child, self._depth - 1, alpha, beta)

            if maximizing:
                if score > best_score:
                    best_score = score
                    best_move = move
                alpha = max(alpha, best_score)
            else:
                if score < best_score:
                    best_score = score
                    best_move = move
                beta = min(beta, best_score)

            if beta <= alpha:
                self._cutoffs += 1
                break

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return SearchMetrics(
            algorithm=self.name,
            best_move=best_move,
            score=best_score,
            depth=self._depth,
            nodes_expanded=self._nodes,
            cutoffs=self._cutoffs,
            elapsed_ms=elapsed_ms,
        )

    def _alphabeta(
        self,
        state: ChainReactionState,
        depth: int,
        alpha: float,
        beta: float,
    ) -> float:
        self._nodes += 1
        if depth == 0 or state.is_terminal():
            return self.heuristic.get_h(state)

        maximizing = state.current_player == PLAYER_1
        legal_moves = (
            order_moves_fast(state) if self._use_move_ordering else state.get_legal_moves()
        )

        if maximizing:
            value = -math.inf
            for move in legal_moves:
                child = apply_move_fast(state, move[0], move[1])
                value = max(value, self._alphabeta(child, depth - 1, alpha, beta))
                alpha = max(alpha, value)
                if beta <= alpha:
                    self._cutoffs += 1
                    break
            return value

        value = math.inf
        for move in legal_moves:
            child = apply_move_fast(state, move[0], move[1])
            value = min(value, self._alphabeta(child, depth - 1, alpha, beta))
            beta = min(beta, value)
            if beta <= alpha:
                self._cutoffs += 1
                break
        return value