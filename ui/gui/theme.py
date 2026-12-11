"""Visual theme, neon atomic color palette, and layout geometry for Pygame UI."""

from __future__ import annotations

from config import PLAYER_1, PLAYER_2

# Window & layout dimensions
WINDOW_WIDTH: int = 1120
WINDOW_HEIGHT: int = 760
SIDEBAR_WIDTH: int = 380
BOARD_AREA_WIDTH: int = WINDOW_WIDTH - SIDEBAR_WIDTH
BOARD_MARGIN: int = 38
FPS: int = 60

# Base palette (Neon Atomic Dark)
BG_DARK = (11, 15, 25)
BOARD_BG = (17, 24, 39)
CELL_BG = (22, 31, 48)
CELL_HOVER = (36, 49, 74)
CELL_LAST_MOVE = (250, 204, 21)

PANEL_BG = (15, 21, 34)
CARD_BG = (22, 30, 46)
PANEL_BORDER = (44, 58, 84)

# Player 1 (Red Neon)
P1_COLOR = (244, 63, 94)
P1_CORE = (255, 196, 206)
P1_GLOW = (244, 63, 94)
P1_GRID = (136, 36, 56)

# Player 2 (Cyan/Blue Neon)
P2_COLOR = (56, 189, 248)
P2_CORE = (204, 242, 255)
P2_GLOW = (56, 189, 248)
P2_GRID = (30, 102, 138)

# Text & accents
TEXT_PRIMARY = (241, 245, 249)
TEXT_SECONDARY = (165, 180, 202)
TEXT_MUTED = (115, 130, 155)
ACCENT_GOLD = (251, 191, 36)
ACCENT_GREEN = (52, 211, 153)
ACCENT_PURPLE = (167, 139, 250)

# Buttons
BTN_BG = (30, 41, 59)
BTN_HOVER = (45, 60, 86)
BTN_ACTIVE = (59, 130, 246)
BTN_ACTIVE_BORDER = (147, 197, 253)
BTN_BORDER = (60, 76, 104)
BTN_DISABLED = (24, 31, 45)


def player_color(player: int) -> tuple[int, int, int]:
    return P1_COLOR if player == PLAYER_1 else P2_COLOR


def player_core_color(player: int) -> tuple[int, int, int]:
    return P1_CORE if player == PLAYER_1 else P2_CORE


def player_grid_color(player: int) -> tuple[int, int, int]:
    return P1_GRID if player == PLAYER_1 else P2_GRID