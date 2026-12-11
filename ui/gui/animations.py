"""Wave-by-wave chain-reaction explosion animator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from config import EMPTY
from domain.rules import ExplosionFrame, get_topology
from domain.state import ChainReactionState


@dataclass(frozen=True)
class AnimationSnapshot:
    """Intermediate board state + flying orb trajectories for a single animation frame."""

    owners: tuple[int, ...]
    counts: tuple[int, ...]
    flying_pairs: tuple[tuple[tuple[int, int], tuple[int, int]], ...]
    progress: float  # 0.0 -> 1.0
    active_player: int
    wave_index: int
    total_waves: int


class ExplosionAnimator:
    """
    Plays back `ExplosionFrame` waves smoothly so orbs visually split and fly
    from exploding cells into orthogonal neighbors before committing `final_state`.
    """

    def __init__(self, wave_duration: float = 0.22) -> None:
        self._wave_duration = wave_duration
        self._frames: list[ExplosionFrame] = []
        self._final_state: Optional[ChainReactionState] = None
        self._rows: int = 0
        self._cols: int = 0
        self._current_wave: int = 1
        self._elapsed: float = 0.0
        self._active: bool = False

    @property
    def is_active(self) -> bool:
        return self._active

    def reset(self) -> None:
        self._frames = []
        self._final_state = None
        self._current_wave = 1
        self._elapsed = 0.0
        self._active = False

    def start(
        self,
        frames: list[ExplosionFrame],
        final_state: ChainReactionState,
    ) -> bool:
        """
        Starts an explosion animation if `frames` contains at least one explosion wave.
        Returns True if animation started, False if no explosion occurred.
        """
        if len(frames) <= 1:
            self.reset()
            return False

        self._frames = frames
        self._final_state = final_state
        self._rows = final_state.rows
        self._cols = final_state.cols
        self._current_wave = 1
        self._elapsed = 0.0
        self._active = True
        return True

    def update(self, dt: float) -> Optional[ChainReactionState]:
        """
        Advances animation time by `dt` seconds.
        Returns `final_state` on the frame the animation finishes, otherwise None.
        """
        if not self._active:
            return None

        self._elapsed += dt
        # Speed up slightly if the chain reaction has many waves
        total_waves = len(self._frames) - 1
        effective_duration = max(0.11, self._wave_duration - max(0, total_waves - 4) * 0.012)

        while self._elapsed >= effective_duration:
            self._elapsed -= effective_duration
            self._current_wave += 1
            if self._current_wave >= len(self._frames):
                final = self._final_state
                self.reset()
                return final

        return None

    def get_snapshot(self) -> Optional[AnimationSnapshot]:
        """Builds the current intermediate board and flying-orb trajectories."""
        if not self._active or self._current_wave >= len(self._frames):
            return None

        prev_frame = self._frames[self._current_wave - 1]
        curr_frame = self._frames[self._current_wave]
        neighbors, critical_masses = get_topology(self._rows, self._cols)

        owners = list(prev_frame.owners)
        counts = list(prev_frame.counts)
        flying_pairs: list[tuple[tuple[int, int], tuple[int, int]]] = []

        for r, c in curr_frame.exploding_cells:
            idx = r * self._cols + c
            counts[idx] = max(0, counts[idx] - critical_masses[idx])
            if counts[idx] == 0:
                owners[idx] = EMPTY
            for nb_idx in neighbors[idx]:
                nr, nc = nb_idx // self._cols, nb_idx % self._cols
                flying_pairs.append(((r, c), (nr, nc)))

        total_waves = len(self._frames) - 1
        effective_duration = max(0.11, self._wave_duration - max(0, total_waves - 4) * 0.012)
        progress = min(1.0, self._elapsed / effective_duration)

        return AnimationSnapshot(
            owners=tuple(owners),
            counts=tuple(counts),
            flying_pairs=tuple(flying_pairs),
            progress=progress,
            active_player=curr_frame.active_player,
            wave_index=self._current_wave,
            total_waves=total_waves,
        )