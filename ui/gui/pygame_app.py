"""Main Pygame application coordinating input, animations, AI workers, and LAN multiplayer."""

from __future__ import annotations

import threading
from typing import Optional

import pygame

from ai.alphabeta_agent import AlphaBetaAgent
from ai.base_agent import BaseAgent
from ai.beam_alphabeta_agent import BeamAlphaBetaAgent
from ai.greedy_agent import GreedyAgent
from ai.metrics import SearchMetrics
from ai.minimax_agent import MinimaxAgent
from config import DEFAULT_HOST, DEFAULT_PORT, DEFAULT_ROWS, PLAYER_1, PLAYER_2, PLAYER_NAMES
from domain.heuristics import CriticalClusterBFSHeuristic
from domain.rules import apply_move
from domain.state import ChainReactionState
from network.client import NetworkClient
from network.protocol import dict_to_state, get_local_ip
from network.server import MatchServer
from ui.gui.animations import ExplosionAnimator
from ui.gui.hud import TelemetryHUD
from ui.gui.renderer import BoardRenderer
from ui.gui.theme import (
    ACCENT_GOLD,
    ACCENT_GREEN,
    BG_DARK,
    BOARD_AREA_WIDTH,
    BTN_ACTIVE,
    BTN_ACTIVE_BORDER,
    BTN_BG,
    BTN_BORDER,
    BTN_HOVER,
    CARD_BG,
    FPS,
    P1_COLOR,
    P2_COLOR,
    PANEL_BORDER,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    WINDOW_HEIGHT,
    WINDOW_WIDTH,
)


class ChainReactionApp:
    """Interactive 60 FPS desktop client supporting Local, AI, and LAN 2-player modes."""

    def __init__(
        self,
        board_size: int = DEFAULT_ROWS,
        lan_host: bool = False,
        lan_join: Optional[str] = None,
        lan_port: int = DEFAULT_PORT,
    ) -> None:
        pygame.init()
        pygame.display.set_caption("Chain-Reaction Overload — AI Search & LAN Project")
        self._screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        self._clock = pygame.time.Clock()

        self._board_size = board_size if board_size in (5, 6) else DEFAULT_ROWS
        self._heuristic = CriticalClusterBFSHeuristic()
        self._renderer = BoardRenderer()
        self._hud = TelemetryHUD()
        self._animator = ExplosionAnimator(wave_duration=0.22)

        self._mode: str = "pve"  # "pvp", "pve", "aivai", "lan"
        self._algo_key: str = "ab"  # "greedy", "minimax", "ab", "beam"

        self._state: ChainReactionState = ChainReactionState.initial(
            self._board_size, self._board_size
        )
        self._pending_anim_final: Optional[ChainReactionState] = None
        self._history: list[ChainReactionState] = []
        self._last_move: Optional[tuple[int, int]] = None
        self._last_metrics: Optional[SearchMetrics] = None

        # Non-blocking AI worker state
        self._match_gen: int = 0
        self._ai_thinking: bool = False
        self._pending_ai_result: Optional[tuple[int, SearchMetrics]] = None
        self._ai_delay_timer: float = 0.0

        # Non-blocking academic benchmark state
        self._benchmark_running: bool = False
        self._benchmark_results: Optional[list[SearchMetrics]] = None
        self._pending_benchmark: Optional[tuple[int, list[SearchMetrics]]] = None

        # LAN Multiplayer state
        self._lan_server: Optional[MatchServer] = None
        self._lan_client: Optional[NetworkClient] = None
        self._lan_player: Optional[int] = None
        self._lan_ready: bool = False
        self._lan_is_host: bool = False
        self._lan_address_label: str = f"{get_local_ip()}:{lan_port}"
        self._lan_status: str = "Disconnected"
        self._lan_port: int = lan_port

        # LAN setup modal state
        self._show_lan_modal: bool = False
        self._lan_ip_input: str = DEFAULT_HOST
        self._lan_modal_error: str = ""
        self._local_ip: str = get_local_ip()

        self._font_modal_title = pygame.font.SysFont("segoeui,arial", 22, bold=True)
        self._font_modal_body = pygame.font.SysFont("segoeui,arial", 15)
        self._font_modal_mono = pygame.font.SysFont("consolas,segoeui,arial", 16, bold=True)
        self._font_modal_btn = pygame.font.SysFont("segoeui,arial", 15, bold=True)

        self._lock = threading.Lock()
        self._elapsed_time: float = 0.0
        self._running: bool = True

        # Optional CLI auto-start into LAN Host or Join mode
        if lan_host:
            self._start_lan_host(self._lan_port)
        elif lan_join:
            self._lan_ip_input = lan_join
            self._start_lan_join(lan_join, self._lan_port)

    # ------------------------------------------------------------------
    # AI & Local Match Helpers
    # ------------------------------------------------------------------
    def _build_agent(self, key: str) -> BaseAgent:
        if key == "greedy":
            return GreedyAgent(heuristic=self._heuristic)
        if key == "minimax":
            return MinimaxAgent(depth=2, heuristic=self._heuristic)
        if key == "beam":
            return BeamAlphaBetaAgent(depth=4, beam_width=6, heuristic=self._heuristic)
        return AlphaBetaAgent(depth=3, heuristic=self._heuristic, use_move_ordering=True)

    def _is_ai_turn(self) -> bool:
        if self._state.is_terminal() or self._mode == "lan":
            return False
        if self._mode == "aivai":
            return True
        if self._mode == "pve" and self._state.current_player == PLAYER_2:
            return True
        return False

    def _can_local_human_play(self) -> bool:
        if self._state.is_terminal() or self._animator.is_active or self._ai_thinking:
            return False
        if self._mode == "lan":
            return (
                self._lan_ready
                and self._lan_client is not None
                and self._lan_client.is_connected
                and self._lan_player == self._state.current_player
            )
        return not self._is_ai_turn()

    def _reset_match(self) -> None:
        if self._mode == "lan":
            if self._lan_client is not None and self._lan_client.is_connected:
                self._lan_client.send_reset()
                self._lan_status = "Rematch requested..."
            return

        with self._lock:
            self._match_gen += 1
            self._pending_ai_result = None
            self._pending_benchmark = None
        self._ai_thinking = False
        self._benchmark_running = False
        self._benchmark_results = None
        self._animator.reset()
        self._pending_anim_final = None
        self._state = ChainReactionState.initial(self._board_size, self._board_size)
        self._history.clear()
        self._last_move = None
        self._last_metrics = None
        self._ai_delay_timer = 0.25

    def _undo_move(self) -> None:
        if self._mode == "lan" or not self._history or self._ai_thinking or self._animator.is_active:
            return
        if self._mode == "pve" and len(self._history) >= 2 and self._state.current_player == PLAYER_1:
            self._history.pop()
            self._state = self._history.pop()
        else:
            self._state = self._history.pop()
        self._last_move = None
        self._benchmark_results = None

    def _execute_move(
        self,
        row: int,
        col: int,
        authoritative_state: Optional[ChainReactionState] = None,
    ) -> None:
        # Flush any active animation immediately before applying a newer move
        if self._animator.is_active and self._pending_anim_final is not None:
            self._state = self._pending_anim_final
            self._animator.reset()
            self._pending_anim_final = None

        if not self._state.is_legal_move(row, col):
            if authoritative_state is not None:
                self._state = authoritative_state
            return

        self._history.append(self._state)
        self._last_move = (row, col)
        self._benchmark_results = None

        next_state, frames = apply_move(self._state, row, col, record_frames=True)
        final_state = authoritative_state if authoritative_state is not None else next_state
        started = self._animator.start(frames, final_state)
        if started:
            self._pending_anim_final = final_state
        else:
            self._state = final_state
            self._pending_anim_final = None
        self._ai_delay_timer = 0.22

    # ------------------------------------------------------------------
    # LAN Multiplayer Management
    # ------------------------------------------------------------------
    def _shutdown_lan(self) -> None:
        if self._lan_client is not None:
            self._lan_client.disconnect()
            self._lan_client = None
        if self._lan_server is not None:
            self._lan_server.stop()
            self._lan_server = None
        self._lan_player = None
        self._lan_ready = False
        self._lan_is_host = False
        self._lan_status = "Disconnected"

    def _start_lan_host(self, port: int) -> None:
        self._shutdown_lan()
        try:
            server = MatchServer(
                host="0.0.0.0",
                port=port,
                rows=self._board_size,
                cols=self._board_size,
            )
            bound_port = server.start()
            client = NetworkClient()
            client.connect("127.0.0.1", bound_port, timeout=3.0)
        except OSError as exc:
            self._shutdown_lan()
            self._lan_modal_error = f"Host failed: {exc}"
            self._show_lan_modal = True
            return

        self._lan_server = server
        self._lan_client = client
        self._lan_is_host = True
        self._lan_ready = False
        self._lan_player = PLAYER_1
        self._lan_address_label = f"{self._local_ip}:{bound_port}"
        self._lan_status = "Hosting — waiting for P2..."
        self._mode = "lan"
        self._show_lan_modal = False
        self._lan_modal_error = ""
        self._animator.reset()
        self._pending_anim_final = None
        self._state = ChainReactionState.initial(self._board_size, self._board_size)
        self._history.clear()
        self._last_move = None
        self._benchmark_results = None

    def _start_lan_join(self, host_ip: str, port: int) -> None:
        self._shutdown_lan()
        target_ip = host_ip.strip() or DEFAULT_HOST
        try:
            client = NetworkClient()
            client.connect(target_ip, port, timeout=3.5)
        except OSError as exc:
            self._lan_modal_error = f"Cannot connect to {target_ip}:{port} ({exc})"
            self._show_lan_modal = True
            return

        self._lan_client = client
        self._lan_is_host = False
        self._lan_ready = False
        self._lan_address_label = f"{target_ip}:{port}"
        self._lan_status = "Connected — syncing..."
        self._mode = "lan"
        self._show_lan_modal = False
        self._lan_modal_error = ""
        self._animator.reset()
        self._pending_anim_final = None
        self._history.clear()
        self._last_move = None
        self._benchmark_results = None

    def _poll_network(self) -> None:
        if self._mode != "lan" or self._lan_client is None:
            return

        for msg in self._lan_client.poll_messages():
            mtype = msg.get("type")
            if mtype == "assign":
                self._lan_player = int(msg["player"])
                rows = int(msg["rows"])
                cols = int(msg["cols"])
                self._board_size = rows
                self._state = ChainReactionState.initial(rows, cols)
                self._lan_status = f"Joined as {PLAYER_NAMES[self._lan_player]}"
            elif mtype == "status":
                self._lan_status = str(msg.get("message", "Waiting..."))
            elif mtype == "start":
                self._animator.reset()
                self._pending_anim_final = None
                self._state = dict_to_state(msg["state"])
                self._board_size = self._state.rows
                self._history.clear()
                self._last_move = None
                self._benchmark_results = None
                self._lan_ready = True
                self._lan_status = str(msg.get("message", "Match live!"))
            elif mtype == "move_applied":
                row = int(msg["row"])
                col = int(msg["col"])
                auth_state = dict_to_state(msg["state"])
                self._execute_move(row, col, authoritative_state=auth_state)
            elif mtype == "error":
                self._lan_status = str(msg.get("message", "Server error"))
            elif mtype in ("opponent_disconnected", "disconnected"):
                self._lan_ready = False
                self._lan_status = str(msg.get("message", "Connection lost"))

    def _build_lan_hud_info(self) -> Optional[dict[str, str]]:
        if self._mode != "lan":
            return None
        role_str = (
            f"{PLAYER_NAMES[self._lan_player]} ({'Host' if self._lan_is_host else 'Client'})"
            if self._lan_player in (PLAYER_1, PLAYER_2)
            else "Assigning..."
        )
        my_turn = self._lan_ready and self._lan_player == self._state.current_player
        if not self._lan_ready:
            pill = self._lan_status
        elif my_turn:
            pill = f"YOUR TURN ({PLAYER_NAMES[self._lan_player]})"
        else:
            pill = f"Waiting for {PLAYER_NAMES[self._state.current_player]}..."

        return {
            "role": role_str,
            "address": self._lan_address_label,
            "status": self._lan_status,
            "pill": pill,
            "my_turn": "1" if my_turn else "0",
        }

    # ------------------------------------------------------------------
    # Background AI & Benchmark Workers
    # ------------------------------------------------------------------
    def _start_ai_turn(self) -> None:
        self._ai_thinking = True
        state_snapshot = self._state
        gen = self._match_gen
        agent = self._build_agent(self._algo_key)

        def worker() -> None:
            metrics = agent.choose_move(state_snapshot)
            with self._lock:
                if gen == self._match_gen:
                    self._pending_ai_result = (gen, metrics)

        threading.Thread(target=worker, daemon=True).start()

    def _start_benchmark(self) -> None:
        if self._benchmark_running or self._state.is_terminal():
            return
        self._benchmark_running = True
        state_snapshot = self._state
        gen = self._match_gen
        legal_count = len(state_snapshot.get_legal_moves())
        compare_depth = 3 if legal_count <= 18 else 2

        def worker() -> None:
            agents: list[BaseAgent] = [
                MinimaxAgent(depth=compare_depth, heuristic=self._heuristic),
                AlphaBetaAgent(
                    depth=compare_depth, heuristic=self._heuristic, use_move_ordering=True
                ),
                BeamAlphaBetaAgent(
                    depth=compare_depth + 1, beam_width=6, heuristic=self._heuristic
                ),
                GreedyAgent(heuristic=self._heuristic),
            ]
            results = [agent.choose_move(state_snapshot) for agent in agents]
            with self._lock:
                if gen == self._match_gen:
                    self._pending_benchmark = (gen, results)

        threading.Thread(target=worker, daemon=True).start()

    def _poll_background_workers(self) -> None:
        with self._lock:
            ai_res = self._pending_ai_result
            if ai_res is not None:
                self._pending_ai_result = None
            bench_res = self._pending_benchmark
            if bench_res is not None:
                self._pending_benchmark = None

        if ai_res is not None:
            gen, metrics = ai_res
            if gen == self._match_gen:
                self._ai_thinking = False
                self._last_metrics = metrics
                if metrics.best_move is not None and self._state.is_legal_move(*metrics.best_move):
                    self._execute_move(*metrics.best_move)

        if bench_res is not None:
            gen, results = bench_res
            if gen == self._match_gen:
                self._benchmark_running = False
                self._benchmark_results = results

    # ------------------------------------------------------------------
    # HUD & LAN Modal Interaction
    # ------------------------------------------------------------------
    def _handle_hud_action(self, action_key: str) -> None:
        if action_key in ("mode_pvp", "mode_pve", "mode_aivai"):
            self._shutdown_lan()
            self._show_lan_modal = False
            self._mode = action_key.replace("mode_", "")
            self._reset_match()
        elif action_key == "mode_lan":
            self._lan_modal_error = ""
            self._show_lan_modal = True
        elif action_key == "size_5":
            if self._board_size != 5 and self._mode != "lan":
                self._board_size = 5
                self._reset_match()
        elif action_key == "size_6":
            if self._board_size != 6 and self._mode != "lan":
                self._board_size = 6
                self._reset_match()
        elif action_key == "algo_greedy":
            self._algo_key = "greedy"
        elif action_key == "algo_minimax":
            self._algo_key = "minimax"
        elif action_key == "algo_ab":
            self._algo_key = "ab"
        elif action_key == "algo_beam":
            self._algo_key = "beam"
        elif action_key == "compare_ai":
            self._start_benchmark()
        elif action_key == "undo":
            self._undo_move()
        elif action_key == "reset":
            self._reset_match()

    def _lan_modal_rects(self) -> dict[str, pygame.Rect]:
        box = pygame.Rect(0, 0, 460, 310)
        box.center = (BOARD_AREA_WIDTH // 2, WINDOW_HEIGHT // 2)
        return {
            "box": box,
            "input": pygame.Rect(box.left + 28, box.top + 132, box.width - 56, 40),
            "host": pygame.Rect(box.left + 28, box.top + 194, 194, 42),
            "join": pygame.Rect(box.right - 222, box.top + 194, 194, 42),
            "cancel": pygame.Rect(box.centerx - 65, box.bottom - 52, 130, 34),
        }

    def _draw_lan_modal(self, mouse_pos: tuple[int, int]) -> None:
        overlay = pygame.Surface((BOARD_AREA_WIDTH, WINDOW_HEIGHT), pygame.SRCALPHA)
        overlay.fill((6, 10, 18, 200))
        self._screen.blit(overlay, (0, 0))

        rects = self._lan_modal_rects()
        box = rects["box"]
        pygame.draw.rect(self._screen, CARD_BG, box, border_radius=14)
        pygame.draw.rect(self._screen, ACCENT_GREEN, box, width=2, border_radius=14)

        title = self._font_modal_title.render("LAN MULTIPLAYER (2 PLAYERS)", True, TEXT_PRIMARY)
        self._screen.blit(title, (box.centerx - title.get_width() // 2, box.top + 22))

        ip_note = self._font_modal_body.render(
            f"Your LAN IP: {self._local_ip}   |   Port: {self._lan_port}",
            True,
            ACCENT_GOLD,
        )
        self._screen.blit(ip_note, (box.centerx - ip_note.get_width() // 2, box.top + 58))

        prompt = self._font_modal_body.render(
            "Enter Host IP to join (use 127.0.0.1 for same-PC test):",
            True,
            TEXT_SECONDARY,
        )
        self._screen.blit(prompt, (box.left + 28, box.top + 104))

        # IP input field
        in_rect = rects["input"]
        pygame.draw.rect(self._screen, BG_DARK, in_rect, border_radius=8)
        pygame.draw.rect(self._screen, BTN_ACTIVE_BORDER, in_rect, width=2, border_radius=8)
        cursor = "|" if int(self._elapsed_time * 2) % 2 == 0 else ""
        ip_surf = self._font_modal_mono.render(self._lan_ip_input + cursor, True, TEXT_PRIMARY)
        self._screen.blit(ip_surf, (in_rect.left + 12, in_rect.centery - ip_surf.get_height() // 2))

        # Action buttons
        for key, label, accent in (
            ("host", "HOST MATCH (Red)", P1_COLOR),
            ("join", "JOIN MATCH (Blue)", P2_COLOR),
            ("cancel", "Cancel", PANEL_BORDER),
        ):
            r = rects[key]
            hovered = r.collidepoint(mouse_pos)
            bg = BTN_HOVER if hovered else BTN_BG
            if key in ("host", "join") and hovered:
                bg = BTN_ACTIVE
            pygame.draw.rect(self._screen, bg, r, border_radius=8)
            pygame.draw.rect(self._screen, accent, r, width=2 if key != "cancel" else 1, border_radius=8)
            lbl = self._font_modal_btn.render(label, True, TEXT_PRIMARY)
            self._screen.blit(lbl, (r.centerx - lbl.get_width() // 2, r.centery - lbl.get_height() // 2))

        if self._lan_modal_error:
            err = self._font_modal_body.render(self._lan_modal_error[:56], True, P1_COLOR)
            self._screen.blit(err, (box.centerx - err.get_width() // 2, box.top + 82))

    # ------------------------------------------------------------------
    # Main 60 FPS Loop
    # ------------------------------------------------------------------
    def run(self) -> None:
        try:
            while self._running:
                dt = self._clock.tick(FPS) / 1000.0
                self._elapsed_time += dt
                mouse_pos = pygame.mouse.get_pos()

                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        self._running = False
                    elif event.type == pygame.KEYDOWN:
                        if self._show_lan_modal:
                            if event.key == pygame.K_ESCAPE:
                                self._show_lan_modal = False
                            elif event.key == pygame.K_BACKSPACE:
                                self._lan_ip_input = self._lan_ip_input[:-1]
                            elif event.key == pygame.K_RETURN:
                                self._start_lan_join(self._lan_ip_input, self._lan_port)
                            elif event.unicode and (event.unicode.isdigit() or event.unicode == "."):
                                if len(self._lan_ip_input) < 15:
                                    self._lan_ip_input += event.unicode
                        else:
                            if event.key == pygame.K_ESCAPE:
                                self._running = False
                            elif event.key == pygame.K_r and self._mode != "lan":
                                self._reset_match()
                    elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                        if self._show_lan_modal:
                            rects = self._lan_modal_rects()
                            if rects["host"].collidepoint(event.pos):
                                self._start_lan_host(self._lan_port)
                            elif rects["join"].collidepoint(event.pos):
                                self._start_lan_join(self._lan_ip_input, self._lan_port)
                            elif rects["cancel"].collidepoint(event.pos):
                                self._show_lan_modal = False
                            continue

                        hud_action = self._hud.handle_click(event.pos)
                        if hud_action is not None:
                            self._handle_hud_action(hud_action)
                        elif self._can_local_human_play():
                            cell = self._renderer.pixel_to_cell(
                                event.pos, self._state.rows, self._state.cols
                            )
                            if cell is not None and self._state.is_legal_move(*cell):
                                if self._mode == "lan":
                                    assert self._lan_client is not None
                                    self._lan_client.send_move(*cell)
                                else:
                                    self._execute_move(*cell)

                # Advance chain-reaction animation if active
                if self._animator.is_active:
                    finished_state = self._animator.update(dt)
                    if finished_state is not None:
                        self._state = finished_state
                        self._pending_anim_final = None
                        self._ai_delay_timer = 0.20

                self._poll_network()
                self._poll_background_workers()

                # Trigger AI move once animations finish
                if not self._animator.is_active and not self._ai_thinking and self._is_ai_turn():
                    self._ai_delay_timer -= dt
                    if self._ai_delay_timer <= 0.0:
                        self._start_ai_turn()

                # Render frame
                self._screen.fill(BG_DARK)
                hover_cell = self._renderer.pixel_to_cell(
                    mouse_pos, self._state.rows, self._state.cols
                )
                self._renderer.draw(
                    surface=self._screen,
                    state=self._state,
                    elapsed_time=self._elapsed_time,
                    hover_cell=hover_cell,
                    last_move=self._last_move,
                    allow_human_hover=self._can_local_human_play() and not self._show_lan_modal,
                    anim_snapshot=self._animator.get_snapshot(),
                )
                self._hud.draw(
                    surface=self._screen,
                    state=self._state,
                    heuristic=self._heuristic,
                    mode=self._mode,
                    board_size=self._board_size,
                    algo_key=self._algo_key,
                    ai_thinking=self._ai_thinking,
                    last_metrics=self._last_metrics,
                    benchmark_results=self._benchmark_results,
                    benchmark_running=self._benchmark_running,
                    can_undo=len(self._history) > 0 and self._mode not in ("aivai", "lan"),
                    mouse_pos=mouse_pos,
                    lan_info=self._build_lan_hud_info(),
                )

                if self._show_lan_modal:
                    self._draw_lan_modal(mouse_pos)

                pygame.display.flip()
        finally:
            self._shutdown_lan()
            pygame.quit()