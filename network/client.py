"""Non-blocking threaded TCP client for LAN multiplayer matches."""

from __future__ import annotations

import queue
import socket
import threading
from typing import Any, Optional

from network.protocol import MessageBuffer, encode_message


class NetworkClient:
    """
    Connects to a `MatchServer` and streams incoming JSON messages into a
    thread-safe queue so the 60 FPS Pygame loop never blocks on network I/O.
    """

    def __init__(self) -> None:
        self._sock: Optional[socket.socket] = None
        self._incoming: queue.Queue[dict[str, Any]] = queue.Queue()
        self._running = False
        self._connected = False
        self._send_lock = threading.Lock()
        self._recv_thread: Optional[threading.Thread] = None

    @property
    def is_connected(self) -> bool:
        return self._connected

    def connect(self, host: str, port: int, timeout: float = 4.0) -> None:
        """Establishes a TCP connection to `(host, port)` and starts the receiver thread."""
        self.disconnect()

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        sock.connect((host, port))
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(0.5)

        self._sock = sock
        self._running = True
        self._connected = True
        self._recv_thread = threading.Thread(target=self._recv_loop, daemon=True)
        self._recv_thread.start()

    def disconnect(self) -> None:
        """Closes the active socket and stops receiving messages."""
        self._running = False
        self._connected = False
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def send(self, payload: dict[str, Any]) -> bool:
        """Sends a JSON message to the server. Returns False if disconnected."""
        if not self._connected or self._sock is None:
            return False
        data = encode_message(payload)
        with self._send_lock:
            try:
                self._sock.sendall(data)
                return True
            except OSError:
                self._connected = False
                return False

    def send_move(self, row: int, col: int) -> bool:
        return self.send({"type": "move", "row": row, "col": col})

    def send_reset(self) -> bool:
        return self.send({"type": "reset_request"})

    def poll_messages(self) -> list[dict[str, Any]]:
        """Non-blocking drain of all messages received since the last frame."""
        items: list[dict[str, Any]] = []
        while True:
            try:
                items.append(self._incoming.get_nowait())
            except queue.Empty:
                break
        return items

    def _recv_loop(self) -> None:
        assert self._sock is not None
        buf = MessageBuffer()
        try:
            while self._running:
                try:
                    chunk = self._sock.recv(4096)
                except socket.timeout:
                    continue
                except OSError:
                    break

                if not chunk:
                    break

                for msg in buf.feed(chunk):
                    self._incoming.put(msg)
        finally:
            was_running = self._running
            self._connected = False
            self._running = False
            if was_running:
                self._incoming.put(
                    {"type": "disconnected", "message": "Disconnected from host."}
                )