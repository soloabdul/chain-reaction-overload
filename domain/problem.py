"""Problem definition conforming to `sa2026.core.problem.Problem`."""

from __future__ import annotations

from random import Random
from typing import Optional

from config import DEFAULT_COLS, DEFAULT_ROWS
from core.adapter import HeuristicFunction, IAction, Problem, State
from domain.action import PlaceOrbAction
from domain.heuristics import CriticalClusterBFSHeuristic
from domain.rules import apply_move_fast
from domain.state import ChainReactionState


class ChainReactionProblem(Problem):
    """
    Encapsulates Chain-Reaction Overload as a formal `sa2026` Problem:
      - Initial state: empty `rows x cols` board (or custom starting snapshot).
      - Goal state:    terminal state where one player eliminates all opponent orbs.
      - Actions:       `PlaceOrbAction(r, c)` for every cell on the board.
      - Cost:          1.0 per turn.
      - Heuristic:     `CriticalClusterBFSHeuristic` by default.
    """

    def __init__(
        self,
        rows: int = DEFAULT_ROWS,
        cols: int = DEFAULT_COLS,
        heuristic: Optional[HeuristicFunction] = None,
        initial_state: Optional[ChainReactionState] = None,
    ) -> None:
        if initial_state is not None:
            self._initial_state = initial_state
            self._rows = initial_state.rows
            self._cols = initial_state.cols
        else:
            self._rows = rows
            self._cols = cols
            self._initial_state = ChainReactionState.initial(rows, cols)

        self._actions: list[IAction] = [
            PlaceOrbAction(r, c)
            for r in range(self._rows)
            for c in range(self._cols)
        ]
        self._heuristic: HeuristicFunction = heuristic or CriticalClusterBFSHeuristic()

    def get_initial_state(self) -> ChainReactionState:
        return self._initial_state

    def is_goal(self, state: State) -> bool:
        assert isinstance(state, ChainReactionState)
        return state.is_goal()

    def get_actions(self) -> list[IAction]:
        return self._actions

    def get_legal_actions(self, state: ChainReactionState) -> list[PlaceOrbAction]:
        """Fast helper returning only legal actions for the active player."""
        return [PlaceOrbAction(r, c) for r, c in state.get_legal_moves()]

    def get_action_cost(self, s: State, a: IAction, next_state: State) -> float:
        return 1.0

    def get_heuristic_function(self) -> HeuristicFunction:
        return self._heuristic

    def get_random_state(self, random: Random, plies: int = 6) -> ChainReactionState:
        """
        Generates a reachable random board state by simulating `plies` legal moves.
        Useful for testing, benchmarking, or randomized match openings.
        """
        state = ChainReactionState.initial(self._rows, self._cols)
        for _ in range(plies):
            legal_moves = state.get_legal_moves()
            if not legal_moves:
                break
            r, c = random.choice(legal_moves)
            candidate = apply_move_fast(state, r, c)
            if candidate.is_terminal():
                break
            state = candidate
        return state