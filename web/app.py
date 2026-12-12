"""FastAPI web & WebSocket server for cross-device Chain-Reaction Overload."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import BaseModel

from network.protocol import get_local_ip
from web.room_manager import RoomManager

STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"

app = FastAPI(title="Chain-Reaction Overload Web", version="1.1.0")
manager = RoomManager()


class CreateRoomRequest(BaseModel):
    mode: str = "online"  # "online", "pve", "local"
    board_size: int = 6
    algo_key: str = "ab"


@app.get("/")
async def serve_index() -> FileResponse:
    if not STATIC_INDEX.is_file():
        raise HTTPException(
            status_code=500,
            detail=f"Missing static frontend file: {STATIC_INDEX}",
        )
    return FileResponse(STATIC_INDEX)


@app.get("/api/info")
async def server_info() -> dict[str, Any]:
    return {"lan_ip": get_local_ip(), "status": "ok"}


@app.post("/api/rooms")
async def create_room(req: CreateRoomRequest) -> dict[str, Any]:
    room = manager.create_room(mode=req.mode, board_size=req.board_size, algo_key=req.algo_key)
    return {
        "room_code": room.code,
        "mode": room.mode,
        "board_size": room.board_size,
        "algo_key": room.algo_key,
    }


@app.get("/api/rooms/{code}")
async def check_room(code: str) -> dict[str, Any]:
    room = manager.get_room(code)
    if room is None:
        raise HTTPException(status_code=404, detail="Room not found.")
    return {
        "room_code": room.code,
        "mode": room.mode,
        "board_size": room.board_size,
        "players_connected": len(room.players),
    }


@app.websocket("/ws/{code}")
async def websocket_room(ws: WebSocket, code: str) -> None:
    room = manager.get_room(code)
    await ws.accept()
    if room is None:
        await ws.send_json({"type": "error", "message": f"Room '{code.upper()}' does not exist."})
        await ws.close(code=4004)
        return

    player_id = await manager.attach_player(room, ws)
    if player_id is None:
        await ws.send_json({"type": "error", "message": "Room is full."})
        await ws.close(code=4003)
        return

    try:
        while True:
            data = await ws.receive_json()
            action = data.get("type")
            if action == "move":
                try:
                    row = int(data["row"])
                    col = int(data["col"])
                except (KeyError, TypeError, ValueError):
                    continue
                await manager.handle_move(room, player_id, row, col)
            elif action == "reset":
                await manager.handle_reset(room, player_id)
            elif action == "set_algo":
                await manager.handle_set_algo(room, str(data.get("algo_key", "ab")))
            elif action == "compare":
                await manager.handle_compare(room, ws)
            elif action == "admin_auth":
                await manager.handle_admin_auth(room, player_id, ws, str(data.get("secret", "")))
            elif action == "admin_toggle_arm":
                await manager.handle_admin_toggle_arm(room, player_id, ws)
    except WebSocketDisconnect:
        pass
    finally:
        await manager.detach_player(room, player_id, ws)