"""Action representation conforming to `sa2026.core.i_action.IAction`."""

from __future__ import annotations

from core.adapter import IAction, State
from domain.rules import apply_move_fast
from domain.state import ChainReactionState


class PlaceOrbAction(IAction):
    """Represents placing one orb at cell (row, col) for the active player."""

    __slots__ = ("_row", "_col")

    def __init__(self, row: int, col: int) -> None:
        self._row = row
        self._col = col

    @property
    def row(self) -> int:
        return self._row

    @property
    def col(self) -> int:
        return self._col

    def apply(self, s: State) -> list[State]:
        assert isinstance(s, ChainReactionState)
        if not s.is_legal_move(self._row, self._col):
            return []
        return [apply_move_fast(s, self._row, self._col)]

    def get_name(self) -> str:
        return f"Place({self._row}, {self._col})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PlaceOrbAction):
            return False
        return self._row == other._row and self._col == other._col

    def __hash__(self) -> int:
        return hash((self._row, self._col))

    def __repr__(self) -> str:
        return self.get_name()