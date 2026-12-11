"""1-ply Greedy Best-First agent for baseline comparison."""

from __future__ import annotations

import math
import time
from typing import Optional

from ai.base_agent import BaseAgent
from ai.metrics import SearchMetrics
from config import PLAYER_1
from core.adapter import HeuristicFunction
from domain.rules import apply_move_fast
from domain.state import ChainReactionState


class GreedyAgent(BaseAgent):
    """
    Evaluates every immediate successor state with `heuristic.get_h(s)` and
    picks the locally best move (1-ply lookahead).
    """

    def __init__(self, heuristic: Optional[HeuristicFunction] = None) -> None:
        super().__init__(name="Greedy (1-ply)", heuristic=heuristic)

    def choose_move(self, state: ChainReactionState) -> SearchMetrics:
        start = time.perf_counter()
        legal_moves = state.get_legal_moves()
        if not legal_moves:
            return SearchMetrics(
                algorithm=self.name,
                best_move=None,
                score=self.heuristic.get_h(state),
                depth=1,
                nodes_expanded=0,
                cutoffs=0,
                elapsed_ms=(time.perf_counter() - start) * 1000.0,
            )

        maximizing = state.current_player == PLAYER_1
        best_score = -math.inf if maximizing else math.inf
        best_move: tuple[int, int] = legal_moves[0]
        nodes = 0

        for move in legal_moves:
            child = apply_move_fast(state, move[0], move[1])
            nodes += 1
            score = self.heuristic.get_h(child)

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
            depth=1,
            nodes_expanded=nodes,
            cutoffs=0,
            elapsed_ms=elapsed_ms,
        )