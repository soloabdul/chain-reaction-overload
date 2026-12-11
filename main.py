"""Entry point for Chain-Reaction Overload (Local GUI, CLI, or LAN Multiplayer)."""

from __future__ import annotations

import argparse

from config import DEFAULT_PORT, DEFAULT_ROWS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chain-Reaction Overload — AI Search & LAN Game")
    parser.add_argument(
        "--cli",
        action="store_true",
        help="Run the lightweight terminal UI instead of the Pygame GUI.",
    )
    parser.add_argument(
        "--size",
        type=int,
        choices=(5, 6),
        default=DEFAULT_ROWS,
        help="Square board size (5 or 6). Default: 6.",
    )
    parser.add_argument(
        "--host",
        action="store_true",
        help="Immediately start a LAN match server and join as Red (Player 1).",
    )
    parser.add_argument(
        "--join",
        type=str,
        default=None,
        metavar="HOST_IP",
        help="Immediately join a LAN match at HOST_IP as Blue (Player 2).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"TCP port for LAN multiplayer. Default: {DEFAULT_PORT}.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.cli:
        from ui.cli.terminal_ui import run_local_cli

        run_local_cli(rows=args.size, cols=args.size)
        return

    from ui.gui.pygame_app import ChainReactionApp

    app = ChainReactionApp(
        board_size=args.size,
        lan_host=args.host,
        lan_join=args.join,
        lan_port=args.port,
    )
    app.run()


if __name__ == "__main__":
    main()