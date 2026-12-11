"""Global configuration constants for Chain-Reaction Overload."""

# Board dimensions (6x6 gives deep tactical play with fast Alpha-Beta search)
DEFAULT_ROWS: int = 6
DEFAULT_COLS: int = 6

# Cell ownership / Player identifiers
EMPTY: int = 0
PLAYER_1: int = 1  # Red (Maximizing player by default)
PLAYER_2: int = 2  # Blue (Minimizing player by default)

PLAYER_NAMES: dict[int, str] = {
    PLAYER_1: "Red",
    PLAYER_2: "Blue",
}

# Rules safety cap to prevent runaway cycles on pathological states
MAX_EXPLOSION_WAVES: int = 200

# AI defaults
DEFAULT_SEARCH_DEPTH: int = 3
DEFAULT_BEAM_WIDTH: int = 8

# LAN Multiplayer defaults
DEFAULT_HOST: str = "127.0.0.1"
DEFAULT_PORT: int = 5555