"""End-to-end integration tests for the LAN TCP protocol, server, and clients."""

from collections import deque
import time

from config import PLAYER_1, PLAYER_2
from network.client import NetworkClient
from network.protocol import MessageBuffer, dict_to_state, encode_message
from network.server import MatchServer


class _ClientInbox:
    """Preserves extra messages received in the same TCP batch across assertions."""

    def __init__(self, client: NetworkClient) -> None:
        self._client = client
        self._pending: deque[dict] = deque()

    def wait_for(self, expected_type: str, timeout: float = 2.0) -> dict:
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            self._pending.extend(self._client.poll_messages())
            while self._pending:
                msg = self._pending.popleft()
                if msg.get("type") == expected_type:
                    return msg
            time.sleep(0.01)
        raise AssertionError(f"Timed out waiting for message type '{expected_type}'")


def test_message_buffer_handles_fragmentation_and_coalescing():
    buf = MessageBuffer()
    raw = encode_message({"type": "move", "row": 1, "col": 2}) + encode_message(
        {"type": "status", "message": "ok"}
    )
    # Split mid-JSON across two chunks
    part1, part2 = raw[:12], raw[12:]
    assert buf.feed(part1) == []
    msgs = buf.feed(part2)
    assert len(msgs) == 2
    assert msgs[0] == {"type": "move", "row": 1, "col": 2}
    assert msgs[1] == {"type": "status", "message": "ok"}


def test_full_lan_two_player_match_and_rematch():
    server = MatchServer(host="127.0.0.1", port=0, rows=4, cols=4)
    port = server.start()
    c1 = NetworkClient()
    c2 = NetworkClient()
    in1 = _ClientInbox(c1)
    in2 = _ClientInbox(c2)

    try:
        c1.connect("127.0.0.1", port)
        assign1 = in1.wait_for("assign")
        assert assign1["player"] == PLAYER_1

        c2.connect("127.0.0.1", port)
        assign2 = in2.wait_for("assign")
        assert assign2["player"] == PLAYER_2

        # Both receive synchronized start state
        start1 = in1.wait_for("start")
        start2 = in2.wait_for("start")
        assert dict_to_state(start1["state"]) == dict_to_state(start2["state"])

        # Out-of-turn move by Player 2 must be rejected by authoritative server
        c2.send_move(0, 1)
        err = in2.wait_for("error")
        assert "turn" in err["message"].lower()

        # Quick 3-move corner explosion victory for Player 1
        c1.send_move(0, 0)
        in1.wait_for("move_applied")
        in2.wait_for("move_applied")

        c2.send_move(0, 1)
        in1.wait_for("move_applied")
        in2.wait_for("move_applied")

        c1.send_move(0, 0)
        m1 = in1.wait_for("move_applied")
        m2 = in2.wait_for("move_applied")

        s1 = dict_to_state(m1["state"])
        s2 = dict_to_state(m2["state"])
        assert s1 == s2
        assert s1.get_winner() == PLAYER_1

        # Rematch resets both clients cleanly
        c2.send_reset()
        rematch1 = in1.wait_for("start")
        rematch2 = in2.wait_for("start")
        assert dict_to_state(rematch1["state"]).turn_count == 0
        assert dict_to_state(rematch2["state"]).turn_count == 0
    finally:
        c1.disconnect()
        c2.disconnect()
        server.stop()