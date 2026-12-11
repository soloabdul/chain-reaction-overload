"""Hybrid Beam Search + Alpha-Beta Pruning agent for deeper tactical lookahead."""

from __future__ import annotations

import math
import time
from typing import Optional

from ai.base_agent import BaseAgent
from ai.metrics import SearchMetrics
from config import DEFAULT_BEAM_WIDTH, DEFAULT_SEARCH_DEPTH, PLAYER_1
from core.adapter import HeuristicFunction
from domain.rules import apply_move_fast
from domain.state import ChainReactionState


class BeamAlphaBetaAgent(BaseAgent):
    """
    Combines Beam Search (forward pruning) with Alpha-Beta Pruning:
      - At each internal node, candidate successors are evaluated with `heuristic.get_h`
        and only the top `beam_width` most promising moves are retained.
      - Alpha-Beta pruning is then applied over this narrowed beam.

    Trade-off: sacrifices strict Minimax optimality in exchange for much smaller
    branching factor, allowing deeper search (e.g., depth 4-5) in real time.
    """

    def __init__(
        self,
        depth: int = DEFAULT_SEARCH_DEPTH + 1,
        beam_width: int = DEFAULT_BEAM_WIDTH,
        heuristic: Optional[HeuristicFunction] = None,
    ) -> None:
        if depth < 1:
            raise ValueError("Search depth must be at least 1.")
        if beam_width < 1:
            raise ValueError("Beam width must be at least 1.")
        super().__init__(
            name=f"Beam+AB (d={depth},k={beam_width})",
            heuristic=heuristic,
        )
        self._depth = depth
        self._beam_width = beam_width
        self._nodes = 0
        self._cutoffs = 0

    @property
    def depth(self) -> int:
        return self._depth

    @property
    def beam_width(self) -> int:
        return self._beam_width

    def choose_move(self, state: ChainReactionState) -> SearchMetrics:
        start = time.perf_counter()
        self._nodes = 0
        self._cutoffs = 0

        candidates = self._select_beam_candidates(state)
        if not candidates:
            return SearchMetrics(
                algorithm=self.name,
                best_move=None,
                score=self.heuristic.get_h(state),
                depth=self._depth,
                nodes_expanded=0,
                cutoffs=0,
                elapsed_ms=(time.perf_counter() - start) * 1000.0,
                beam_width=self._beam_width,
            )

        maximizing = state.current_player == PLAYER_1
        alpha = -math.inf
        beta = math.inf
        best_score = -math.inf if maximizing else math.inf
        best_move: tuple[int, int] = candidates[0][0]

        for move, child, _ in candidates:
            score = self._search(child, self._depth - 1, alpha, beta)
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
            beam_width=self._beam_width,
        )

    def _select_beam_candidates(
        self,
        state: ChainReactionState,
    ) -> list[tuple[tuple[int, int], ChainReactionState, float]]:
        """Generates legal children, scores them with `h(s)`, and keeps the best `beam_width`."""
        legal_moves = state.get_legal_moves()
        if not legal_moves:
            return []

        maximizing = state.current_player == PLAYER_1
        scored: list[tuple[tuple[int, int], ChainReactionState, float]] = []

        for move in legal_moves:
            child = apply_move_fast(state, move[0], move[1])
            h_val = self.heuristic.get_h(child)
            scored.append((move, child, h_val))

        scored.sort(key=lambda item: item[2], reverse=maximizing)
        return scored[: self._beam_width]

    def _search(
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
        candidates = self._select_beam_candidates(state)

        if maximizing:
            value = -math.inf
            for _, child, _ in candidates:
                value = max(value, self._search(child, depth - 1, alpha, beta))
                alpha = max(alpha, value)
                if beta <= alpha:
                    self._cutoffs += 1
                    break
            return value

        value = math.inf
        for _, child, _ in candidates:
            value = min(value, self._search(child, depth - 1, alpha, beta))
            beta = min(beta, value)
            if beta <= alpha:
                self._cutoffs += 1
                break
        return value