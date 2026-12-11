"""Line-delimited JSON TCP protocol and state serialization for LAN multiplayer."""

from __future__ import annotations

import json
import socket
from typing import Any

from domain.state import ChainReactionState

ENCODING = "utf-8"


def encode_message(payload: dict[str, Any]) -> bytes:
    """Serializes a protocol dictionary into a newline-terminated UTF-8 frame."""
    return (json.dumps(payload, separators=(",", ":")) + "\n").encode(ENCODING)


class MessageBuffer:
    """Accumulates raw TCP byte chunks and yields complete decoded JSON messages."""

    def __init__(self) -> None:
        self._buffer = bytearray()

    def feed(self, chunk: bytes) -> list[dict[str, Any]]:
        if not chunk:
            return []
        self._buffer.extend(chunk)
        messages: list[dict[str, Any]] = []

        while True:
            newline_idx = self._buffer.find(b"\n")
            if newline_idx == -1:
                break
            raw_line = bytes(self._buffer[:newline_idx])
            del self._buffer[: newline_idx + 1]
            if not raw_line.strip():
                continue
            try:
                decoded = json.loads(raw_line.decode(ENCODING))
                if isinstance(decoded, dict):
                    messages.append(decoded)
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue

        return messages


def state_to_dict(state: ChainReactionState) -> dict[str, Any]:
    """Converts an immutable ChainReactionState into a JSON-serializable dict."""
    return {
        "rows": state.rows,
        "cols": state.cols,
        "owners": list(state.owners),
        "counts": list(state.counts),
        "current_player": state.current_player,
        "turn_count": state.turn_count,
    }


def dict_to_state(data: dict[str, Any]) -> ChainReactionState:
    """Reconstructs a ChainReactionState from a serialized protocol dictionary."""
    return ChainReactionState(
        rows=int(data["rows"]),
        cols=int(data["cols"]),
        owners=tuple(int(x) for x in data["owners"]),
        counts=tuple(int(x) for x in data["counts"]),
        current_player=int(data["current_player"]),
        turn_count=int(data["turn_count"]),
    )


def get_local_ip() -> str:
    """Detects the machine's active LAN IPv4 address with safe fallback to 127.0.0.1."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if ip:
                return ip
    except OSError:
        pass
    try:
        return socket.gethostbyname(socket.gethostname())
    except OSError:
        return "127.0.0.1"