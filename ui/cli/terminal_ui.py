"""Interactive terminal UI for testing Chain-Reaction Overload rules and BFS heuristics."""

from __future__ import annotations

from config import DEFAULT_COLS, DEFAULT_ROWS, PLAYER_1, PLAYER_2, PLAYER_NAMES
from domain.heuristics import CriticalClusterBFSHeuristic, find_critical_clusters_bfs
from domain.problem import ChainReactionProblem
from domain.rules import apply_move


def render_telemetry(state, heuristic: CriticalClusterBFSHeuristic) -> None:
    """Prints board state along with live BFS heuristic and cluster diagnostics."""
    print("\n" + "=" * 46)
    print(state)
    h_val = heuristic.get_h(state)
    p1_clusters = find_critical_clusters_bfs(state, PLAYER_1)
    p2_clusters = find_critical_clusters_bfs(state, PLAYER_2)
    print(
        f"Orbs -> Red: {state.count_orbs(PLAYER_1)} | Blue: {state.count_orbs(PLAYER_2)}"
    )
    print(
        f"BFS Critical Clusters -> Red: {len(p1_clusters)} "
        f"(max {max((len(c) for c in p1_clusters), default=0)}) | "
        f"Blue: {len(p2_clusters)} "
        f"(max {max((len(c) for c in p2_clusters), default=0)})"
    )
    print(f"Heuristic h(s) [Red+ / Blue-]: {h_val:+.2f}")
    print("=" * 46)


def run_local_cli(rows: int = DEFAULT_ROWS, cols: int = DEFAULT_COLS) -> None:
    """Starts a local 2-player match in the terminal."""
    heuristic = CriticalClusterBFSHeuristic()
    problem = ChainReactionProblem(rows=rows, cols=cols, heuristic=heuristic)
    state = problem.get_initial_state()

    print("Chain-Reaction Overload — Local CLI Mode")
    print("Enter move as: row col  (e.g., 0 0) | Type 'q' to quit.")

    while not state.is_terminal():
        render_telemetry(state, heuristic)
        player_name = PLAYER_NAMES[state.current_player]
        raw = input(f"[{player_name}] Enter row col: ").strip().lower()

        if raw in ("q", "quit", "exit"):
            print("Match exited.")
            return

        parts = raw.split()
        if len(parts) != 2 or not all(p.isdigit() for p in parts):
            print("Invalid input. Format must be two integers, e.g.: 2 3")
            continue

        row, col = int(parts[0]), int(parts[1])
        if not state.is_legal_move(row, col):
            print(f"Illegal move ({row}, {col}). Choose an empty cell or your own cell.")
            continue

        state, frames = apply_move(state, row, col, record_frames=True)
        explosion_waves = len(frames) - 1
        if explosion_waves > 0:
            print(f"*** CHAIN REACTION! Triggered {explosion_waves} explosion wave(s). ***")

    render_telemetry(state, heuristic)
    winner = state.get_winner()
    if winner is not None:
        print(f"WINNER: {PLAYER_NAMES[winner]} (Player {winner}) in {state.turn_count} turns!")


if __name__ == "__main__":
    run_local_cli()