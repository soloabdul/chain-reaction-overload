"""Room, match state, background AI, and server-side admin cascade manager."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import hmac
import os
import random
from typing import Any, Optional

from fastapi import WebSocket

from ai.alphabeta_agent import AlphaBetaAgent
from ai.base_agent import BaseAgent
from ai.beam_alphabeta_agent import BeamAlphaBetaAgent
from ai.greedy_agent import GreedyAgent
from ai.metrics import SearchMetrics
from ai.minimax_agent import MinimaxAgent
from config import EMPTY, PLAYER_1, PLAYER_2, PLAYER_NAMES
from domain.heuristics import CriticalClusterBFSHeuristic, find_critical_clusters_bfs
from domain.rules import ExplosionFrame, apply_move, get_topology
from domain.state import ChainReactionState
from network.protocol import state_to_dict

ROOM_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def get_admin_secret() -> str:
    """Reads the secret admin passcode from environment variables (never hardcoded)."""
    return os.getenv("ADMIN_SECRET", "").strip()


def apply_overload_cascade(
    state: ChainReactionState,
    row: int,
    col: int,
) -> tuple[ChainReactionState, list[ExplosionFrame]]:
    """
    Triggers an unstoppable multi-wave chain reaction starting from `(row, col)`
    that fans outward chaotically until every opponent orb is captured.
    """
    rows, cols = state.rows, state.cols
    size = rows * cols
    player = state.current_player
    opponent = state.opponent
    next_turn = state.turn_count + 1

    neighbors, critical_masses = get_topology(rows, cols)
    owners = list(state.owners)
    counts = list(state.counts)
    frames: list[ExplosionFrame] = []

    target_idx = row * cols + col
    owners[target_idx] = player
    # Prime the played cell to critical mass so wave 1 detonates immediately
    counts[target_idx] = max(counts[target_idx] + 1, critical_masses[target_idx])

    frames.append(
        ExplosionFrame(
            wave_index=0,
            exploding_cells=(),
            owners=tuple(owners),
            counts=tuple(counts),
            active_player=player,
        )
    )

    for wave in range(1, 40):
        exploding = [i for i in range(size) if counts[i] >= critical_masses[i]]
        if not exploding:
            break

        newly_hit: set[int] = set()
        for idx in exploding:
            counts[idx] -= critical_masses[idx]
            for nb in neighbors[idx]:
                counts[nb] += 1
                owners[nb] = player
                newly_hit.add(nb)

        for idx in exploding:
            if counts[idx] == 0:
                owners[idx] = EMPTY

        # Stop cleanly as soon as the final enemy orb is converted
        if next_turn >= 2 and opponent not in owners:
            frames.append(
                ExplosionFrame(
                    wave_index=wave,
                    exploding_cells=tuple((i // cols, i % cols) for i in exploding),
                    owners=tuple(owners),
                    counts=tuple(counts),
                    active_player=player,
                )
            )
            break

        # Propagate the overload shockwave strictly closer to remaining enemy cells
        enemy_coords = [(i // cols, i % cols) for i in range(size) if owners[i] == opponent]
        if enemy_coords:
            def dist_to_enemy(cell_idx: int) -> int:
                cr, cc = cell_idx // cols, cell_idx % cols
                return min(abs(cr - er) + abs(cc - ec) for er, ec in enemy_coords)

            player_cells = [i for i in range(size) if owners[i] == player]
            if player_cells:
                global_min = min(dist_to_enemy(i) for i in player_cells)
                closest_hit = [
                    i for i in newly_hit
                    if owners[i] == player and dist_to_enemy(i) == global_min
                ]
                if closest_hit:
                    extra_hit = [
                        i for i in newly_hit
                        if owners[i] == player and dist_to_enemy(i) == global_min + 1
                    ]
                    surge_targets = (closest_hit + extra_hit)[:6]
                else:
                    surge_targets = [
                        i for i in player_cells if dist_to_enemy(i) == global_min
                    ][:6]

                for s_idx in surge_targets:
                    counts[s_idx] = max(counts[s_idx], critical_masses[s_idx])

        frames.append(
            ExplosionFrame(
                wave_index=wave,
                exploding_cells=tuple((i // cols, i % cols) for i in exploding),
                owners=tuple(owners),
                counts=tuple(counts),
                active_player=player,
            )
        )

    next_player = PLAYER_2 if player == PLAYER_1 else PLAYER_1
    next_state = ChainReactionState(
        rows=rows,
        cols=cols,
        owners=tuple(owners),
        counts=tuple(counts),
        current_player=next_player,
        turn_count=next_turn,
    )
    return next_state, frames


def serialize_frames(frames: list[ExplosionFrame]) -> list[dict[str, Any]]:
    return [
        {
            "wave_index": f.wave_index,
            "exploding_cells": [list(cell) for cell in f.exploding_cells],
            "owners": list(f.owners),
            "counts": list(f.counts),
            "active_player": f.active_player,
        }
        for f in frames
    ]


def serialize_metrics(m: SearchMetrics) -> dict[str, Any]:
    return {
        "algorithm": m.algorithm,
        "best_move": list(m.best_move) if m.best_move is not None else None,
        "score": round(m.score, 2),
        "depth": m.depth,
        "nodes_expanded": m.nodes_expanded,
        "cutoffs": m.cutoffs,
        "elapsed_ms": round(m.elapsed_ms, 2),
        "beam_width": m.beam_width,
    }


@dataclass
class GameRoom:
    code: str
    mode: str  # "online" (2P across devices), "pve" (Human vs AI), "local" (2P on 1 device)
    board_size: int = 6
    algo_key: str = "ab"
    state: ChainReactionState = field(init=False)
    heuristic: CriticalClusterBFSHeuristic = field(default_factory=CriticalClusterBFSHeuristic)
    players: dict[int, WebSocket] = field(default_factory=dict)
    admin_players: set[int] = field(default_factory=set)
    armed_admins: set[int] = field(default_factory=set)
    last_move: Optional[tuple[int, int]] = None
    last_metrics: Optional[SearchMetrics] = None
    match_gen: int = 0
    ai_thinking: bool = False
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def __post_init__(self) -> None:
        self.state = ChainReactionState.initial(self.board_size, self.board_size)

    def is_ready(self) -> bool:
        if self.mode == "online":
            return PLAYER_1 in self.players and PLAYER_2 in self.players
        return PLAYER_1 in self.players

    def build_agent(self, key: str) -> BaseAgent:
        if key == "greedy":
            return GreedyAgent(heuristic=self.heuristic)
        if key == "minimax":
            return MinimaxAgent(depth=2, heuristic=self.heuristic)
        if key == "beam":
            return BeamAlphaBetaAgent(depth=4, beam_width=6, heuristic=self.heuristic)
        return AlphaBetaAgent(depth=3, heuristic=self.heuristic, use_move_ordering=True)

    def build_state_payload(
        self,
        msg_type: str = "state_update",
        frames: Optional[list[ExplosionFrame]] = None,
        status: Optional[str] = None,
    ) -> dict[str, Any]:
        p1_cl = find_critical_clusters_bfs(self.state, PLAYER_1)
        p2_cl = find_critical_clusters_bfs(self.state, PLAYER_2)
        winner = self.state.get_winner()

        if status is None:
            if winner is not None:
                status = f"{PLAYER_NAMES[winner]} wins in {self.state.turn_count} turns!"
            elif self.mode == "online" and not self.is_ready():
                status = f"Waiting for Player 2 — Share code: {self.code}"
            elif self.ai_thinking:
                status = "AI is calculating..."
            else:
                status = f"{PLAYER_NAMES[self.state.current_player]}'s turn"

        return {
            "type": msg_type,
            "room_code": self.code,
            "mode": self.mode,
            "algo_key": self.algo_key,
            "ready": self.is_ready(),
            "ai_thinking": self.ai_thinking,
            "status": status,
            "winner": winner,
            "last_move": list(self.last_move) if self.last_move is not None else None,
            "state": state_to_dict(self.state),
            "frames": serialize_frames(frames) if frames else [],
            "telemetry": {
                "p1_orbs": self.state.count_orbs(PLAYER_1),
                "p2_orbs": self.state.count_orbs(PLAYER_2),
                "p1_clusters": len(p1_cl),
                "p2_clusters": len(p2_cl),
                "h_val": round(self.heuristic.get_h(self.state), 2),
                "last_ai": serialize_metrics(self.last_metrics) if self.last_metrics else None,
            },
        }


class RoomManager:
    """Tracks active WebSocket rooms and handles moves, AI turns, admin auth, and benchmarks."""

    def __init__(self) -> None:
        self._rooms: dict[str, GameRoom] = {}

    def _generate_code(self) -> str:
        for _ in range(100):
            code = "".join(random.choices(ROOM_ALPHABET, k=4))
            if code not in self._rooms:
                return code
        raise RuntimeError("Unable to allocate unique room code.")

    def create_room(self, mode: str, board_size: int = 6, algo_key: str = "ab") -> GameRoom:
        valid_mode = mode if mode in ("online", "pve", "local") else "online"
        valid_size = 5 if board_size == 5 else 6
        valid_algo = algo_key if algo_key in ("greedy", "minimax", "ab", "beam") else "ab"
        code = self._generate_code()
        room = GameRoom(code=code, mode=valid_mode, board_size=valid_size, algo_key=valid_algo)
        self._rooms[code] = room
        return room

    def get_room(self, code: str) -> Optional[GameRoom]:
        return self._rooms.get(code.strip().upper())

    async def broadcast(self, room: GameRoom, payload: dict[str, Any]) -> None:
        dead: list[int] = []
        for player_id, ws in list(room.players.items()):
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(player_id)
        for pid in dead:
            room.players.pop(pid, None)
            room.admin_players.discard(pid)
            room.armed_admins.discard(pid)

    async def attach_player(self, room: GameRoom, ws: WebSocket) -> Optional[int]:
        async with room.lock:
            if room.mode == "online":
                if PLAYER_1 not in room.players:
                    assigned = PLAYER_1
                elif PLAYER_2 not in room.players:
                    assigned = PLAYER_2
                else:
                    return None
            else:
                if PLAYER_1 not in room.players:
                    assigned = PLAYER_1
                else:
                    return None

            room.players[assigned] = ws
            await ws.send_json(
                {
                    "type": "welcome",
                    "room_code": room.code,
                    "player": assigned,
                    "mode": room.mode,
                    "board_size": room.board_size,
                }
            )
            await self.broadcast(room, room.build_state_payload(msg_type="state_update"))
            return assigned

    async def detach_player(self, room: GameRoom, player_id: int, ws: WebSocket) -> None:
        async with room.lock:
            if room.players.get(player_id) is ws:
                del room.players[player_id]
            room.admin_players.discard(player_id)
            room.armed_admins.discard(player_id)
            if not room.players:
                self._rooms.pop(room.code, None)
                return
            await self.broadcast(
                room,
                room.build_state_payload(
                    msg_type="state_update",
                    status=f"{PLAYER_NAMES[player_id]} disconnected. Waiting to rejoin...",
                ),
            )

    async def handle_admin_auth(
        self,
        room: GameRoom,
        player_id: int,
        ws: WebSocket,
        provided_secret: str,
    ) -> None:
        expected = get_admin_secret()
        ok = bool(expected) and hmac.compare_digest(provided_secret.strip(), expected)
        async with room.lock:
            if ok:
                room.admin_players.add(player_id)
            armed = player_id in room.armed_admins
        try:
            await ws.send_json(
                {"type": "admin_status", "authenticated": ok, "armed": armed}
            )
        except Exception:
            pass

    async def handle_admin_toggle_arm(
        self,
        room: GameRoom,
        player_id: int,
        ws: WebSocket,
    ) -> None:
        async with room.lock:
            if player_id not in room.admin_players:
                return
            if player_id in room.armed_admins:
                room.armed_admins.remove(player_id)
                armed = False
            else:
                room.armed_admins.add(player_id)
                armed = True
        try:
            await ws.send_json(
                {"type": "admin_status", "authenticated": True, "armed": armed}
            )
        except Exception:
            pass

    async def handle_move(self, room: GameRoom, player_id: int, row: int, col: int) -> None:
        trigger_ai = False
        ai_gen = 0
        ai_state: Optional[ChainReactionState] = None
        ai_algo = room.algo_key
        disarmed_ws: Optional[WebSocket] = None

        async with room.lock:
            if not room.is_ready() or room.ai_thinking or room.state.is_terminal():
                return
            if room.mode == "online" and room.state.current_player != player_id:
                ws = room.players.get(player_id)
                if ws:
                    await ws.send_json({"type": "error", "message": "Not your turn."})
                return
            if room.mode == "pve" and room.state.current_player != PLAYER_1:
                return
            if not room.state.is_legal_move(row, col):
                ws = room.players.get(player_id)
                if ws:
                    await ws.send_json({"type": "error", "message": "Illegal cell."})
                return

            # Fire Overload Cascade if this player is an armed admin and opponent has orbs
            use_cascade = (
                player_id in room.armed_admins
                and room.state.turn_count >= 1
                and room.state.opponent in room.state.owners
            )

            if use_cascade:
                room.armed_admins.discard(player_id)
                disarmed_ws = room.players.get(player_id)
                next_state, frames = apply_overload_cascade(room.state, row, col)
            else:
                next_state, frames = apply_move(room.state, row, col, record_frames=True)

            room.state = next_state
            room.last_move = (row, col)

            if room.mode == "pve" and not room.state.is_terminal() and room.state.current_player == PLAYER_2:
                room.ai_thinking = True
                trigger_ai = True
                ai_gen = room.match_gen
                ai_state = room.state
                ai_algo = room.algo_key

            await self.broadcast(room, room.build_state_payload(frames=frames))

        if disarmed_ws is not None:
            try:
                await disarmed_ws.send_json(
                    {"type": "admin_status", "authenticated": True, "armed": False}
                )
            except Exception:
                pass

        if trigger_ai and ai_state is not None:
            asyncio.create_task(self._run_ai_turn(room, ai_gen, ai_state, ai_algo))

    async def _run_ai_turn(
        self,
        room: GameRoom,
        gen: int,
        state_snapshot: ChainReactionState,
        algo_key: str,
    ) -> None:
        await asyncio.sleep(0.28)
        agent = room.build_agent(algo_key)
        metrics: SearchMetrics = await asyncio.to_thread(agent.choose_move, state_snapshot)

        async with room.lock:
            if room.match_gen != gen or room.state is not state_snapshot:
                room.ai_thinking = False
                return
            room.ai_thinking = False
            room.last_metrics = metrics
            if metrics.best_move is not None and room.state.is_legal_move(*metrics.best_move):
                r, c = metrics.best_move
                next_state, frames = apply_move(room.state, r, c, record_frames=True)
                room.state = next_state
                room.last_move = (r, c)
                await self.broadcast(room, room.build_state_payload(frames=frames))
            else:
                await self.broadcast(room, room.build_state_payload())

    async def handle_reset(self, room: GameRoom, player_id: int) -> None:
        notify_admins: list[WebSocket] = []
        async with room.lock:
            room.match_gen += 1
            room.ai_thinking = False
            room.armed_admins.clear()
            room.state = ChainReactionState.initial(room.board_size, room.board_size)
            room.last_move = None
            room.last_metrics = None
            for pid in room.admin_players:
                ws = room.players.get(pid)
                if ws is not None:
                    notify_admins.append(ws)
            await self.broadcast(
                room,
                room.build_state_payload(
                    status=f"{PLAYER_NAMES[player_id]} started a new match!"
                ),
            )
        for ws in notify_admins:
            try:
                await ws.send_json({"type": "admin_status", "authenticated": True, "armed": False})
            except Exception:
                pass

    async def handle_set_algo(self, room: GameRoom, algo_key: str) -> None:
        if algo_key not in ("greedy", "minimax", "ab", "beam"):
            return
        async with room.lock:
            room.algo_key = algo_key
            await self.broadcast(room, room.build_state_payload())

    async def handle_compare(self, room: GameRoom, ws: WebSocket) -> None:
        async with room.lock:
            if room.state.is_terminal():
                return
            snapshot = room.state
            heuristic = room.heuristic

        legal_count = len(snapshot.get_legal_moves())
        compare_depth = 3 if legal_count <= 18 else 2

        def run_suite() -> list[dict[str, Any]]:
            agents: list[BaseAgent] = [
                MinimaxAgent(depth=compare_depth, heuristic=heuristic),
                AlphaBetaAgent(depth=compare_depth, heuristic=heuristic, use_move_ordering=True),
                BeamAlphaBetaAgent(depth=compare_depth + 1, beam_width=6, heuristic=heuristic),
                GreedyAgent(heuristic=heuristic),
            ]
            return [serialize_metrics(a.choose_move(snapshot)) for a in agents]

        results = await asyncio.to_thread(run_suite)
        saved_pct = 0.0
        if len(results) >= 2 and results[0]["nodes_expanded"] > 0:
            saved_pct = round(
                (1.0 - results[1]["nodes_expanded"] / results[0]["nodes_expanded"]) * 100.0, 1
            )

        try:
            await ws.send_json(
                {
                    "type": "benchmark_result",
                    "results": results,
                    "saved_pct": saved_pct,
                }
            )
        except Exception:
            pass