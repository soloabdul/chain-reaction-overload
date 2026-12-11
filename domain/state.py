"""Immutable state representation for Chain-Reaction Overload."""

from __future__ import annotations

from typing import Optional

from config import DEFAULT_COLS, DEFAULT_ROWS, EMPTY, PLAYER_1, PLAYER_2
from core.adapter import State


class ChainReactionState(State):
    """
    Immutable snapshot of the board.

    Stored as flat tuples (`owners` and `counts`) of length `rows * cols` for
    fast hashing, equality checks, and minimal memory overhead during tree search.
    """

    __slots__ = ("_rows", "_cols", "_owners", "_counts", "_current_player", "_turn_count", "_hash")

    def __init__(
        self,
        rows: int,
        cols: int,
        owners: tuple[int, ...],
        counts: tuple[int, ...],
        current_player: int = PLAYER_1,
        turn_count: int = 0,
    ) -> None:
        if rows < 2 or cols < 2:
            raise ValueError("Board dimensions must be at least 2x2.")
        expected_size = rows * cols
        if len(owners) != expected_size or len(counts) != expected_size:
            raise ValueError(f"Expected {expected_size} cells, got {len(owners)} and {len(counts)}.")
        if current_player not in (PLAYER_1, PLAYER_2):
            raise ValueError(f"Invalid current_player: {current_player}")

        self._rows = rows
        self._cols = cols
        self._owners = tuple(owners)
        self._counts = tuple(counts)
        self._current_player = current_player
        self._turn_count = turn_count
        self._hash = hash((self._rows, self._cols, self._owners, self._counts, self._current_player))

    @classmethod
    def initial(cls, rows: int = DEFAULT_ROWS, cols: int = DEFAULT_COLS) -> "ChainReactionState":
        """Creates an empty starting board with Player 1 to move."""
        size = rows * cols
        return cls(
            rows=rows,
            cols=cols,
            owners=(EMPTY,) * size,
            counts=(0,) * size,
            current_player=PLAYER_1,
            turn_count=0,
        )

    @property
    def rows(self) -> int:
        return self._rows

    @property
    def cols(self) -> int:
        return self._cols

    @property
    def owners(self) -> tuple[int, ...]:
        return self._owners

    @property
    def counts(self) -> tuple[int, ...]:
        return self._counts

    @property
    def current_player(self) -> int:
        return self._current_player

    @property
    def opponent(self) -> int:
        return PLAYER_2 if self._current_player == PLAYER_1 else PLAYER_1

    @property
    def turn_count(self) -> int:
        return self._turn_count

    def index(self, row: int, col: int) -> int:
        return row * self._cols + col

    def in_bounds(self, row: int, col: int) -> bool:
        return 0 <= row < self._rows and 0 <= col < self._cols

    def get_owner(self, row: int, col: int) -> int:
        return self._owners[self.index(row, col)]

    def get_count(self, row: int, col: int) -> int:
        return self._counts[self.index(row, col)]

    def is_legal_move(self, row: int, col: int) -> bool:
        if not self.in_bounds(row, col) or self.is_terminal():
            return False
        cell_owner = self._owners[self.index(row, col)]
        return cell_owner == EMPTY or cell_owner == self._current_player

    def get_legal_moves(self) -> list[tuple[int, int]]:
        """Returns all valid (row, col) positions for the current player."""
        if self.is_terminal():
            return []
        player = self._current_player
        cols = self._cols
        return [
            (idx // cols, idx % cols)
            for idx, owner in enumerate(self._owners)
            if owner == EMPTY or owner == player
        ]

    def count_orbs(self, player: int) -> int:
        """Total number of orbs owned by `player` on the board."""
        return sum(
            cnt for owner, cnt in zip(self._owners, self._counts) if owner == player
        )

    def count_cells(self, player: int) -> int:
        """Total number of cells controlled by `player`."""
        return sum(1 for owner in self._owners if owner == player)

    def get_winner(self) -> Optional[int]:
        """
        Returns PLAYER_1 or PLAYER_2 if the game has ended, otherwise None.
        A winner can only be declared after both players have taken at least one turn.
        """
        if self._turn_count < 2:
            return None
        has_p1 = PLAYER_1 in self._owners
        has_p2 = PLAYER_2 in self._owners
        if has_p1 and not has_p2:
            return PLAYER_1
        if has_p2 and not has_p1:
            return PLAYER_2
        return None

    def is_terminal(self) -> bool:
        return self.get_winner() is not None

    def is_goal(self) -> bool:
        """Course-framework compatibility alias."""
        return self.is_terminal()

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, ChainReactionState):
            return False
        return (
            self._rows == other._rows
            and self._cols == other._cols
            and self._current_player == other._current_player
            and self._owners == other._owners
            and self._counts == other._counts
        )

    def __hash__(self) -> int:
        return self._hash

    def __str__(self) -> str:
        header = "    " + " ".join(f"{c:>2}" for c in range(self._cols))
        lines = [header, "   +" + "---" * self._cols]
        for r in range(self._rows):
            row_cells = []
            for c in range(self._cols):
                idx = self.index(r, c)
                owner = self._owners[idx]
                count = self._counts[idx]
                if owner == EMPTY:
                    row_cells.append(" .")
                elif owner == PLAYER_1:
                    row_cells.append(f"R{count}")
                else:
                    row_cells.append(f"B{count}")
            lines.append(f"{r:>2} | " + " ".join(row_cells))
        turn_label = "Red (P1)" if self._current_player == PLAYER_1 else "Blue (P2)"
        lines.append(f"Turn #{self._turn_count} | Next: {turn_label}")
        return "\n".join(lines)