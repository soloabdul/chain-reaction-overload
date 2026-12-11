"""Core physics and chain-reaction explosion engine."""

from __future__ import annotations

from dataclasses import dataclass

from config import EMPTY, MAX_EXPLOSION_WAVES, PLAYER_1, PLAYER_2
from domain.state import ChainReactionState


@dataclass(frozen=True)
class ExplosionFrame:
    """
    Captures a single wave of a chain reaction for UI animations.
    wave_index == 0 represents the initial orb placement before explosions start.
    """

    wave_index: int
    exploding_cells: tuple[tuple[int, int], ...]
    owners: tuple[int, ...]
    counts: tuple[int, ...]
    active_player: int


# Cached grid topology: (rows, cols) -> (neighbors_by_idx, critical_mass_by_idx)
_TOPOLOGY_CACHE: dict[tuple[int, int], tuple[tuple[tuple[int, ...], ...], tuple[int, ...]]] = {}


def get_topology(rows: int, cols: int) -> tuple[tuple[tuple[int, ...], ...], tuple[int, ...]]:
    """
    Returns precomputed orthogonal neighbors and critical masses for a board size.
      - Corner cell:   2 neighbors -> critical mass 2
      - Edge cell:     3 neighbors -> critical mass 3
      - Interior cell: 4 neighbors -> critical mass 4
    """
    key = (rows, cols)
    cached = _TOPOLOGY_CACHE.get(key)
    if cached is not None:
        return cached

    neighbors_list: list[tuple[int, ...]] = []
    critical_masses: list[int] = []

    for r in range(rows):
        for c in range(cols):
            nbs: list[int] = []
            if r > 0:
                nbs.append((r - 1) * cols + c)
            if r + 1 < rows:
                nbs.append((r + 1) * cols + c)
            if c > 0:
                nbs.append(r * cols + (c - 1))
            if c + 1 < cols:
                nbs.append(r * cols + (c + 1))
            neighbors_list.append(tuple(nbs))
            critical_masses.append(len(nbs))

    result = (tuple(neighbors_list), tuple(critical_masses))
    _TOPOLOGY_CACHE[key] = result
    return result


def get_critical_mass(rows: int, cols: int, row: int, col: int) -> int:
    """Returns the critical mass (2, 3, or 4) for cell (row, col)."""
    _, critical_masses = get_topology(rows, cols)
    return critical_masses[row * cols + col]


def apply_move(
    state: ChainReactionState,
    row: int,
    col: int,
    record_frames: bool = False,
) -> tuple[ChainReactionState, list[ExplosionFrame]]:
    """
    Places an orb for `state.current_player` at `(row, col)` and resolves
    all resulting chain-reaction waves simultaneously.

    Stops immediately once the opponent has zero orbs left (after turn >= 2),
    preventing infinite explosion loops on saturated winning boards.
    """
    if state.is_terminal():
        raise ValueError("Cannot apply a move to a terminal state.")
    if not state.is_legal_move(row, col):
        raise ValueError(
            f"Illegal move ({row}, {col}) for player {state.current_player}."
        )

    rows, cols = state.rows, state.cols
    size = rows * cols
    player = state.current_player
    opponent = state.opponent
    next_turn = state.turn_count + 1

    neighbors, critical_masses = get_topology(rows, cols)
    owners = list(state.owners)
    counts = list(state.counts)
    frames: list[ExplosionFrame] = []

    # Step 1: Place the new orb
    target_idx = row * cols + col
    counts[target_idx] += 1
    owners[target_idx] = player

    if record_frames:
        frames.append(
            ExplosionFrame(
                wave_index=0,
                exploding_cells=(),
                owners=tuple(owners),
                counts=tuple(counts),
                active_player=player,
            )
        )

    # Step 2: Resolve simultaneous explosion waves
    for wave in range(1, MAX_EXPLOSION_WAVES + 1):
        exploding = [i for i in range(size) if counts[i] >= critical_masses[i]]
        if not exploding:
            break

        for idx in exploding:
            counts[idx] -= critical_masses[idx]
            for nb in neighbors[idx]:
                counts[nb] += 1
                owners[nb] = player

        for idx in exploding:
            if counts[idx] == 0:
                owners[idx] = EMPTY

        if record_frames:
            frames.append(
                ExplosionFrame(
                    wave_index=wave,
                    exploding_cells=tuple((i // cols, i % cols) for i in exploding),
                    owners=tuple(owners),
                    counts=tuple(counts),
                    active_player=player,
                )
            )

        # Early exit once all opponent orbs have been converted
        if next_turn >= 2 and opponent not in owners:
            break

    next_player = PLAYER_2 if player == PLAYER_1 else PLAYER_1
    next_state = ChainReactionState(
        rows=rows,
        cols=cols,
        owners=tuple(owners),
        counts=tuple(counts),
        current_player=next_player,
        turn_count=next_turn,
    )
    return next_state, frames


def apply_move_fast(state: ChainReactionState, row: int, col: int) -> ChainReactionState:
    """Zero-animation-overhead transition used inside AI search algorithms."""
    next_state, _ = apply_move(state, row, col, record_frames=False)
    return next_state