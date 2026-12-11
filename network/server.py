"""Authoritative 2-player TCP match server for Chain-Reaction Overload."""

from __future__ import annotations

import socket
import threading
from typing import Any, Optional

from config import DEFAULT_COLS, DEFAULT_PORT, DEFAULT_ROWS, PLAYER_1, PLAYER_2, PLAYER_NAMES
from domain.rules import apply_move_fast
from domain.state import ChainReactionState
from network.protocol import MessageBuffer, encode_message, state_to_dict


class MatchServer:
    """
    Hosts a single 2-player LAN match:
      - Assigns incoming players to PLAYER_1 (Red) and PLAYER_2 (Blue).
      - Validates turn order and move legality against the authoritative state.
      - Broadcasts accepted moves and synchronized state snapshots to both clients.
    """

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = DEFAULT_PORT,
        rows: int = DEFAULT_ROWS,
        cols: int = DEFAULT_COLS,
    ) -> None:
        self._host = host
        self._requested_port = port
        self._bound_port: int = port
        self._rows = rows
        self._cols = cols

        self._state: ChainReactionState = ChainReactionState.initial(rows, cols)
        self._clients: dict[int, socket.socket] = {}
        self._lock = threading.Lock()
        self._server_sock: Optional[socket.socket] = None
        self._running = False
        self._accept_thread: Optional[threading.Thread] = None

    @property
    def bound_port(self) -> int:
        return self._bound_port

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self) -> int:
        """Binds the listening socket and starts accepting players in a background thread."""
        if self._running:
            return self._bound_port

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self._host, self._requested_port))
        sock.listen(4)
        sock.settimeout(0.5)

        self._server_sock = sock
        self._bound_port = sock.getsockname()[1]
        self._running = True
        self._accept_thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._accept_thread.start()
        return self._bound_port

    def stop(self) -> None:
        """Cleanly shuts down the server and closes all client connections."""
        self._running = False
        if self._server_sock is not None:
            try:
                self._server_sock.close()
            except OSError:
                pass
            self._server_sock = None

        with self._lock:
            sockets = list(self._clients.values())
            self._clients.clear()

        for conn in sockets:
            try:
                conn.close()
            except OSError:
                pass

    def _send(self, conn: socket.socket, payload: dict[str, Any]) -> None:
        try:
            conn.sendall(encode_message(payload))
        except OSError:
            pass

    def _broadcast_locked(self, payload: dict[str, Any]) -> None:
        data = encode_message(payload)
        for conn in list(self._clients.values()):
            try:
                conn.sendall(data)
            except OSError:
                pass

    def _accept_loop(self) -> None:
        assert self._server_sock is not None
        while self._running:
            try:
                conn, _addr = self._server_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break

            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.settimeout(0.5)

            assigned_player: Optional[int] = None
            with self._lock:
                if PLAYER_1 not in self._clients:
                    assigned_player = PLAYER_1
                elif PLAYER_2 not in self._clients:
                    assigned_player = PLAYER_2

                if assigned_player is None:
                    self._send(conn, {"type": "error", "message": "Match room is full (2/2)."})
                    try:
                        conn.close()
                    except OSError:
                        pass
                    continue

                self._clients[assigned_player] = conn
                self._send(
                    conn,
                    {
                        "type": "assign",
                        "player": assigned_player,
                        "rows": self._rows,
                        "cols": self._cols,
                    },
                )

                if len(self._clients) < 2:
                    self._send(
                        conn,
                        {"type": "status", "message": "Waiting for opponent to join..."},
                    )
                else:
                    self._state = ChainReactionState.initial(self._rows, self._cols)
                    self._broadcast_locked(
                        {
                            "type": "start",
                            "state": state_to_dict(self._state),
                            "message": "Opponent connected! Red moves first.",
                        }
                    )

            threading.Thread(
                target=self._client_loop,
                args=(assigned_player, conn),
                daemon=True,
            ).start()

    def _client_loop(self, player: int, conn: socket.socket) -> None:
        buf = MessageBuffer()
        try:
            while self._running:
                try:
                    chunk = conn.recv(4096)
                except socket.timeout:
                    continue
                except OSError:
                    break

                if not chunk:
                    break

                for msg in buf.feed(chunk):
                    self._handle_message(player, conn, msg)
        finally:
            with self._lock:
                if self._clients.get(player) is conn:
                    del self._clients[player]
                    self._broadcast_locked(
                        {
                            "type": "opponent_disconnected",
                            "player": player,
                            "message": f"{PLAYER_NAMES[player]} disconnected.",
                        }
                    )
            try:
                conn.close()
            except OSError:
                pass

    def _handle_message(self, player: int, conn: socket.socket, msg: dict[str, Any]) -> None:
        msg_type = msg.get("type")

        with self._lock:
            if msg_type == "move":
                if len(self._clients) < 2:
                    self._send(conn, {"type": "error", "message": "Waiting for opponent."})
                    return
                if self._state.is_terminal():
                    self._send(conn, {"type": "error", "message": "Match already finished."})
                    return
                if self._state.current_player != player:
                    self._send(conn, {"type": "error", "message": "Not your turn."})
                    return

                try:
                    row = int(msg["row"])
                    col = int(msg["col"])
                except (KeyError, TypeError, ValueError):
                    self._send(conn, {"type": "error", "message": "Malformed move payload."})
                    return

                if not self._state.is_legal_move(row, col):
                    self._send(conn, {"type": "error", "message": "Illegal cell selected."})
                    return

                self._state = apply_move_fast(self._state, row, col)
                self._broadcast_locked(
                    {
                        "type": "move_applied",
                        "row": row,
                        "col": col,
                        "player": player,
                        "state": state_to_dict(self._state),
                    }
                )

            elif msg_type == "reset_request":
                if len(self._clients) < 2:
                    self._send(conn, {"type": "status", "message": "Waiting for opponent..."})
                    return
                self._state = ChainReactionState.initial(self._rows, self._cols)
                self._broadcast_locked(
                    {
                        "type": "start",
                        "state": state_to_dict(self._state),
                        "message": f"{PLAYER_NAMES[player]} started a rematch!",
                    }
                )