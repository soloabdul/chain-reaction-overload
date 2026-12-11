"""Vector board, glowing rotating orbs, critical jitter, and explosion renderer."""

from __future__ import annotations

import math
from typing import Optional

import pygame

from config import EMPTY, PLAYER_NAMES
from domain.rules import get_topology
from domain.state import ChainReactionState
from ui.gui.animations import AnimationSnapshot
from ui.gui.theme import (
    ACCENT_GOLD,
    BOARD_AREA_WIDTH,
    BOARD_BG,
    BOARD_MARGIN,
    CELL_BG,
    CELL_HOVER,
    CELL_LAST_MOVE,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    WINDOW_HEIGHT,
    player_color,
    player_core_color,
    player_grid_color,
)


class BoardRenderer:
    """Renders the interactive Chain-Reaction grid and vector neon atoms."""

    def __init__(self) -> None:
        self._glow_cache: dict[tuple[tuple[int, int, int], int], pygame.Surface] = {}
        self._board_rect = pygame.Rect(0, 0, 1, 1)
        self._cell_size: int = 80
        self._rows: int = 6
        self._cols: int = 6

        self._font_coord = pygame.font.SysFont("consolas,segoeui,arial", 14)
        self._font_banner = pygame.font.SysFont("segoeui,arial", 36, bold=True)
        self._font_sub = pygame.font.SysFont("segoeui,arial", 18)
        self._font_wave = pygame.font.SysFont("consolas,segoeui,arial", 16, bold=True)

    def _update_layout(self, rows: int, cols: int) -> None:
        self._rows = rows
        self._cols = cols
        avail_w = BOARD_AREA_WIDTH - 2 * BOARD_MARGIN
        avail_h = WINDOW_HEIGHT - 2 * BOARD_MARGIN - 24
        self._cell_size = min(avail_w // cols, avail_h // rows)
        total_w = self._cell_size * cols
        total_h = self._cell_size * rows
        left = (BOARD_AREA_WIDTH - total_w) // 2
        top = (WINDOW_HEIGHT - total_h) // 2 + 8
        self._board_rect = pygame.Rect(left, top, total_w, total_h)

    def pixel_to_cell(
        self,
        pos: tuple[int, int],
        rows: int,
        cols: int,
    ) -> Optional[tuple[int, int]]:
        """Converts screen pixel coordinates to `(row, col)` if inside the grid."""
        self._update_layout(rows, cols)
        mx, my = pos
        if not self._board_rect.collidepoint(mx, my):
            return None
        col = (mx - self._board_rect.left) // self._cell_size
        row = (my - self._board_rect.top) // self._cell_size
        if 0 <= row < rows and 0 <= col < cols:
            return (int(row), int(col))
        return None

    def _cell_center(self, row: int, col: int) -> tuple[float, float]:
        cx = self._board_rect.left + col * self._cell_size + self._cell_size * 0.5
        cy = self._board_rect.top + row * self._cell_size + self._cell_size * 0.5
        return (cx, cy)

    def _get_glow_surface(
        self,
        color: tuple[int, int, int],
        radius: int,
    ) -> pygame.Surface:
        key = (color, radius)
        cached = self._glow_cache.get(key)
        if cached is not None:
            return cached

        size = radius * 4
        surf = pygame.Surface((size, size), pygame.SRCALPHA)
        center = (size // 2, size // 2)
        for mult, alpha in ((1.9, 26), (1.45, 55), (1.15, 95)):
            pygame.draw.circle(surf, (*color, alpha), center, int(radius * mult))
        self._glow_cache[key] = surf
        return surf

    def _draw_orb(
        self,
        surface: pygame.Surface,
        x: float,
        y: float,
        radius: int,
        player: int,
    ) -> None:
        color = player_color(player)
        core = player_core_color(player)
        glow = self._get_glow_surface(color, radius)
        gw, gh = glow.get_size()
        surface.blit(glow, (int(x - gw // 2), int(y - gh // 2)))

        pygame.draw.circle(surface, color, (int(x), int(y)), radius)
        # Specular highlight for 3D atomic feel
        hl_x = int(x - radius * 0.30)
        hl_y = int(y - radius * 0.30)
        pygame.draw.circle(surface, core, (hl_x, hl_y), max(2, int(radius * 0.34)))

    def draw(
        self,
        surface: pygame.Surface,
        state: ChainReactionState,
        elapsed_time: float,
        hover_cell: Optional[tuple[int, int]],
        last_move: Optional[tuple[int, int]],
        allow_human_hover: bool,
        anim_snapshot: Optional[AnimationSnapshot],
    ) -> None:
        rows, cols = state.rows, state.cols
        self._update_layout(rows, cols)
        _, critical_masses = get_topology(rows, cols)

        active_player = (
            anim_snapshot.active_player if anim_snapshot is not None else state.current_player
        )
        grid_color = player_grid_color(active_player)
        border_color = player_color(active_player)

        # Board outer container & subtle neon frame
        outer_rect = self._board_rect.inflate(14, 14)
        pygame.draw.rect(surface, BOARD_BG, outer_rect, border_radius=12)
        pygame.draw.rect(surface, border_color, outer_rect, width=2, border_radius=12)

        # Row/column coordinate indices
        for c in range(cols):
            lbl = self._font_coord.render(str(c), True, TEXT_SECONDARY)
            cx = self._board_rect.left + c * self._cell_size + self._cell_size // 2
            surface.blit(lbl, (cx - lbl.get_width() // 2, outer_rect.top - 22))
        for r in range(rows):
            lbl = self._font_coord.render(str(r), True, TEXT_SECONDARY)
            cy = self._board_rect.top + r * self._cell_size + self._cell_size // 2
            surface.blit(lbl, (outer_rect.left - 22, cy - lbl.get_height() // 2))

        owners = anim_snapshot.owners if anim_snapshot is not None else state.owners
        counts = anim_snapshot.counts if anim_snapshot is not None else state.counts

        orb_radius = max(8, int(self._cell_size * 0.16))

        # Draw cells and stationary/vibrating orbs
        for r in range(rows):
            for c in range(cols):
                idx = r * cols + c
                cell_rect = pygame.Rect(
                    self._board_rect.left + c * self._cell_size,
                    self._board_rect.top + r * self._cell_size,
                    self._cell_size,
                    self._cell_size,
                )
                inner_rect = cell_rect.inflate(-4, -4)

                is_hover = (
                    allow_human_hover
                    and anim_snapshot is None
                    and hover_cell == (r, c)
                    and state.is_legal_move(r, c)
                )
                bg = CELL_HOVER if is_hover else CELL_BG
                pygame.draw.rect(surface, bg, inner_rect, border_radius=8)
                pygame.draw.rect(surface, grid_color, inner_rect, width=1, border_radius=8)

                if last_move == (r, c) and anim_snapshot is None:
                    pygame.draw.rect(
                        surface, CELL_LAST_MOVE, inner_rect, width=2, border_radius=8
                    )

                owner = owners[idx]
                count = counts[idx]
                if owner == EMPTY or count <= 0:
                    continue

                cm = critical_masses[idx]
                is_critical = count >= cm - 1
                cx, cy = self._cell_center(r, c)

                # Visual warning ring & high-frequency jitter for critical cells
                jitter_x = 0.0
                jitter_y = 0.0
                if is_critical:
                    pulse = 0.5 + 0.5 * math.sin(elapsed_time * 7.5 + idx)
                    ring_r = int(self._cell_size * (0.34 + 0.04 * pulse))
                    pygame.draw.circle(
                        surface,
                        player_grid_color(owner),
                        (int(cx), int(cy)),
                        ring_r,
                        width=2,
                    )
                    jitter_x = math.sin(elapsed_time * 32.0 + idx * 1.7) * 2.4
                    jitter_y = math.cos(elapsed_time * 29.0 + idx * 2.3) * 2.4

                # Render orbs arranged in rotating clusters
                spin_speed = 3.2 if is_critical else 1.4
                base_angle = elapsed_time * spin_speed + idx * 0.9

                if count == 1:
                    self._draw_orb(surface, cx + jitter_x, cy + jitter_y, orb_radius, owner)
                else:
                    display_n = min(count, 4)
                    orbit_r = self._cell_size * (0.16 if display_n == 2 else 0.19)
                    for k in range(display_n):
                        angle = base_angle + (2.0 * math.pi * k) / display_n
                        ox = cx + math.cos(angle) * orbit_r + jitter_x
                        oy = cy + math.sin(angle) * orbit_r + jitter_y
                        self._draw_orb(surface, ox, oy, orb_radius, owner)

        # Draw flying orbs during active chain-reaction waves
        if anim_snapshot is not None:
            t = anim_snapshot.progress
            eased = 1.0 - (1.0 - t) * (1.0 - t)  # smooth ease-out
            for (sr, sc), (dr, dc) in anim_snapshot.flying_pairs:
                sx, sy = self._cell_center(sr, sc)
                dx, dy = self._cell_center(dr, dc)
                fx = sx + (dx - sx) * eased
                fy = sy + (dy - sy) * eased
                self._draw_orb(surface, fx, fy, orb_radius, anim_snapshot.active_player)

            wave_text = f"CHAIN REACTION — WAVE {anim_snapshot.wave_index}/{anim_snapshot.total_waves}"
            lbl = self._font_wave.render(wave_text, True, ACCENT_GOLD)
            surface.blit(
                lbl,
                (self._board_rect.centerx - lbl.get_width() // 2, outer_rect.bottom + 8),
            )

        # Victory overlay when match ends and explosions finish
        winner = state.get_winner()
        if winner is not None and anim_snapshot is None:
            overlay = pygame.Surface(self._board_rect.size, pygame.SRCALPHA)
            overlay.fill((8, 12, 22, 185))
            surface.blit(overlay, self._board_rect.topleft)

            box = pygame.Rect(0, 0, min(420, self._board_rect.width - 40), 140)
            box.center = self._board_rect.center
            pygame.draw.rect(surface, (18, 26, 44), box, border_radius=14)
            pygame.draw.rect(surface, player_color(winner), box, width=3, border_radius=14)

            title = f"{PLAYER_NAMES[winner].upper()} WINS!"
            t_surf = self._font_banner.render(title, True, player_color(winner))
            s_surf = self._font_sub.render(
                f"Victory achieved in {state.turn_count} turns — Click 'New Match' to play again",
                True,
                TEXT_PRIMARY,
            )
            surface.blit(t_surf, (box.centerx - t_surf.get_width() // 2, box.top + 28))
            surface.blit(s_surf, (box.centerx - s_surf.get_width() // 2, box.top + 88))