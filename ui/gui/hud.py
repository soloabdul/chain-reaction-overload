"""Interactive sidebar HUD displaying live BFS heuristics, AI telemetry, and LAN status."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pygame

from ai.metrics import SearchMetrics
from config import PLAYER_1, PLAYER_2, PLAYER_NAMES
from domain.heuristics import CriticalClusterBFSHeuristic, find_critical_clusters_bfs
from domain.state import ChainReactionState
from ui.gui.theme import (
    ACCENT_GOLD,
    ACCENT_GREEN,
    ACCENT_PURPLE,
    BOARD_AREA_WIDTH,
    BTN_ACTIVE,
    BTN_ACTIVE_BORDER,
    BTN_BG,
    BTN_BORDER,
    BTN_DISABLED,
    BTN_HOVER,
    CARD_BG,
    P1_COLOR,
    P2_COLOR,
    PANEL_BG,
    PANEL_BORDER,
    SIDEBAR_WIDTH,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    WINDOW_HEIGHT,
    player_color,
)


@dataclass
class UIButton:
    key: str
    rect: pygame.Rect
    label: str
    active: bool = False
    enabled: bool = True

    def hit(self, pos: tuple[int, int]) -> bool:
        return self.enabled and self.rect.collidepoint(pos)

    def draw(
        self,
        surface: pygame.Surface,
        font: pygame.font.Font,
        mouse_pos: tuple[int, int],
    ) -> None:
        hovered = self.enabled and self.rect.collidepoint(mouse_pos)
        if not self.enabled:
            bg, border, txt_col = BTN_DISABLED, PANEL_BORDER, TEXT_MUTED
        elif self.active:
            bg, border, txt_col = BTN_ACTIVE, BTN_ACTIVE_BORDER, TEXT_PRIMARY
        elif hovered:
            bg, border, txt_col = BTN_HOVER, BTN_BORDER, TEXT_PRIMARY
        else:
            bg, border, txt_col = BTN_BG, BTN_BORDER, TEXT_SECONDARY

        pygame.draw.rect(surface, bg, self.rect, border_radius=7)
        pygame.draw.rect(surface, border, self.rect, width=1, border_radius=7)
        lbl = font.render(self.label, True, txt_col)
        surface.blit(
            lbl,
            (
                self.rect.centerx - lbl.get_width() // 2,
                self.rect.centery - lbl.get_height() // 2,
            ),
        )


class TelemetryHUD:
    """Right-side interactive control panel, LAN session monitor, and AI dashboard."""

    def __init__(self) -> None:
        self._x = BOARD_AREA_WIDTH
        self._pad = 16
        self._inner_w = SIDEBAR_WIDTH - 2 * self._pad

        self._font_title = pygame.font.SysFont("segoeui,arial", 20, bold=True)
        self._font_section = pygame.font.SysFont("segoeui,arial", 13, bold=True)
        self._font_btn = pygame.font.SysFont("segoeui,arial", 13, bold=True)
        self._font_mono = pygame.font.SysFont("consolas,segoeui,arial", 12)
        self._font_mono_bold = pygame.font.SysFont("consolas,segoeui,arial", 13, bold=True)

        self._buttons: dict[str, UIButton] = {}
        self._build_buttons()

    def _build_buttons(self) -> None:
        x0 = self._x + self._pad
        gap = 6

        # Mode buttons (4 across: PvP, PvE, AIvAI, LAN)
        mw = (self._inner_w - 3 * gap) // 4
        self._buttons["mode_pvp"] = UIButton("mode_pvp", pygame.Rect(x0, 216, mw, 32), "PvP")
        self._buttons["mode_pve"] = UIButton(
            "mode_pve", pygame.Rect(x0 + (mw + gap), 216, mw, 32), "PvE AI"
        )
        self._buttons["mode_aivai"] = UIButton(
            "mode_aivai", pygame.Rect(x0 + 2 * (mw + gap), 216, mw, 32), "AI v AI"
        )
        self._buttons["mode_lan"] = UIButton(
            "mode_lan", pygame.Rect(x0 + 3 * (mw + gap), 216, mw, 32), "LAN 2P"
        )

        # Board size buttons (2 across)
        gap2 = 8
        sw = (self._inner_w - gap2) // 2
        self._buttons["size_5"] = UIButton("size_5", pygame.Rect(x0, 254, sw, 28), "Board 5x5")
        self._buttons["size_6"] = UIButton(
            "size_6", pygame.Rect(x0 + sw + gap2, 254, sw, 28), "Board 6x6"
        )

        # AI algorithm selector (2x2 grid)
        aw = (self._inner_w - gap2) // 2
        self._buttons["algo_greedy"] = UIButton(
            "algo_greedy", pygame.Rect(x0, 314, aw, 32), "Greedy (1-ply)"
        )
        self._buttons["algo_minimax"] = UIButton(
            "algo_minimax", pygame.Rect(x0 + aw + gap2, 314, aw, 32), "Minimax (d=2)"
        )
        self._buttons["algo_ab"] = UIButton(
            "algo_ab", pygame.Rect(x0, 352, aw, 32), "Alpha-Beta (d=3)"
        )
        self._buttons["algo_beam"] = UIButton(
            "algo_beam", pygame.Rect(x0 + aw + gap2, 352, aw, 32), "Beam+AB (d=4)"
        )

        # On-demand live comparison button
        self._buttons["compare_ai"] = UIButton(
            "compare_ai", pygame.Rect(x0 + 188, 524, self._inner_w - 196, 28), "Compare Now"
        )

        # Bottom controls
        bw = (self._inner_w - gap2) // 2
        self._buttons["undo"] = UIButton("undo", pygame.Rect(x0, 706, bw, 36), "Undo Move")
        self._buttons["reset"] = UIButton(
            "reset", pygame.Rect(x0 + bw + gap2, 706, bw, 36), "New Match"
        )

    def handle_click(self, pos: tuple[int, int]) -> Optional[str]:
        """Returns clicked button key, or None."""
        for key, btn in self._buttons.items():
            if btn.hit(pos):
                return key
        return None

    def draw(
        self,
        surface: pygame.Surface,
        state: ChainReactionState,
        heuristic: CriticalClusterBFSHeuristic,
        mode: str,
        board_size: int,
        algo_key: str,
        ai_thinking: bool,
        last_metrics: Optional[SearchMetrics],
        benchmark_results: Optional[list[SearchMetrics]],
        benchmark_running: bool,
        can_undo: bool,
        mouse_pos: tuple[int, int],
        lan_info: Optional[dict[str, str]] = None,
    ) -> None:
        # Sidebar background & divider
        panel_rect = pygame.Rect(self._x, 0, SIDEBAR_WIDTH, WINDOW_HEIGHT)
        pygame.draw.rect(surface, PANEL_BG, panel_rect)
        pygame.draw.line(
            surface, PANEL_BORDER, (self._x, 0), (self._x, WINDOW_HEIGHT), width=2
        )

        x0 = self._x + self._pad

        # 1. Title
        title = self._font_title.render("CHAIN-REACTION OVERLOAD", True, TEXT_PRIMARY)
        sub = self._font_mono.render("sa2026 Search AI Engine | LAN Ready", True, TEXT_MUTED)
        surface.blit(title, (x0, 16))
        surface.blit(sub, (x0, 40))

        # 2. Active Turn / Status Pill
        pill_rect = pygame.Rect(x0, 62, self._inner_w, 34)
        winner = state.get_winner()
        if winner is not None:
            pill_border = player_color(winner)
            status_text = f"WINNER: {PLAYER_NAMES[winner].upper()} (Turn {state.turn_count})"
        elif mode == "lan" and lan_info is not None and lan_info.get("pill"):
            pill_border = ACCENT_GREEN if lan_info.get("my_turn") == "1" else ACCENT_GOLD
            status_text = lan_info["pill"]
        elif ai_thinking:
            pill_border = ACCENT_GOLD
            status_text = f"{PLAYER_NAMES[state.current_player]} AI thinking..."
        else:
            pill_border = player_color(state.current_player)
            status_text = f"Turn #{state.turn_count + 1} — {PLAYER_NAMES[state.current_player]}'s Move"

        pygame.draw.rect(surface, CARD_BG, pill_rect, border_radius=8)
        pygame.draw.rect(surface, pill_border, pill_rect, width=2, border_radius=8)
        st_surf = self._font_btn.render(status_text, True, TEXT_PRIMARY)
        surface.blit(
            st_surf,
            (pill_rect.centerx - st_surf.get_width() // 2, pill_rect.centery - st_surf.get_height() // 2),
        )

        # 3. Live Board Score & BFS Cluster Card
        score_card = pygame.Rect(x0, 104, self._inner_w, 82)
        pygame.draw.rect(surface, CARD_BG, score_card, border_radius=8)
        pygame.draw.rect(surface, PANEL_BORDER, score_card, width=1, border_radius=8)

        p1_orbs = state.count_orbs(PLAYER_1)
        p2_orbs = state.count_orbs(PLAYER_2)
        total_orbs = max(1, p1_orbs + p2_orbs)

        p1_lbl = self._font_btn.render(f"Red: {p1_orbs} orbs", True, P1_COLOR)
        p2_lbl = self._font_btn.render(f"Blue: {p2_orbs} orbs", True, P2_COLOR)
        surface.blit(p1_lbl, (x0 + 10, 112))
        surface.blit(p2_lbl, (x0 + self._inner_w - p2_lbl.get_width() - 10, 112))

        bar_rect = pygame.Rect(x0 + 10, 134, self._inner_w - 20, 10)
        pygame.draw.rect(surface, (36, 46, 66), bar_rect, border_radius=5)
        if p1_orbs + p2_orbs > 0:
            p1_w = int(bar_rect.width * (p1_orbs / total_orbs))
            if p1_w > 0:
                pygame.draw.rect(
                    surface, P1_COLOR, (bar_rect.left, bar_rect.top, p1_w, bar_rect.height), border_radius=5
                )
            p2_w = bar_rect.width - p1_w
            if p2_w > 0:
                pygame.draw.rect(
                    surface,
                    P2_COLOR,
                    (bar_rect.left + p1_w, bar_rect.top, p2_w, bar_rect.height),
                    border_radius=5,
                )

        p1_cl = find_critical_clusters_bfs(state, PLAYER_1)
        p2_cl = find_critical_clusters_bfs(state, PLAYER_2)
        h_val = heuristic.get_h(state)
        bfs_txt = f"BFS Critical Clusters -> R:{len(p1_cl)}  B:{len(p2_cl)}"
        h_txt = f"Heuristic h(s) [R+/B-]: {h_val:+.1f}"
        surface.blit(self._font_mono.render(bfs_txt, True, TEXT_SECONDARY), (x0 + 10, 150))
        surface.blit(self._font_mono_bold.render(h_txt, True, ACCENT_PURPLE), (x0 + 10, 166))

        # 4. Mode & Board Size Controls
        surface.blit(self._font_section.render("GAME MODE & GRID", True, TEXT_MUTED), (x0, 195))
        self._buttons["mode_pvp"].active = mode == "pvp"
        self._buttons["mode_pve"].active = mode == "pve"
        self._buttons["mode_aivai"].active = mode == "aivai"
        self._buttons["mode_lan"].active = mode == "lan"
        self._buttons["size_5"].active = board_size == 5
        self._buttons["size_6"].active = board_size == 6
        self._buttons["size_5"].enabled = mode != "lan"
        self._buttons["size_6"].enabled = mode != "lan"

        # 5. AI Engine Selector
        surface.blit(self._font_section.render("AI SEARCH ALGORITHM", True, TEXT_MUTED), (x0, 293))
        for k in ("algo_greedy", "algo_minimax", "algo_ab", "algo_beam"):
            self._buttons[k].enabled = mode != "lan"
        self._buttons["algo_greedy"].active = algo_key == "greedy"
        self._buttons["algo_minimax"].active = algo_key == "minimax"
        self._buttons["algo_ab"].active = algo_key == "ab"
        self._buttons["algo_beam"].active = algo_key == "beam"

        # 6. Telemetry Card OR LAN Session Card
        tele_rect = pygame.Rect(x0, 394, self._inner_w, 112)
        pygame.draw.rect(surface, CARD_BG, tele_rect, border_radius=8)
        pygame.draw.rect(surface, PANEL_BORDER, tele_rect, width=1, border_radius=8)

        if mode == "lan" and lan_info is not None:
            surface.blit(
                self._font_section.render("LAN MULTIPLAYER SESSION", True, ACCENT_GREEN),
                (x0 + 10, 402),
            )
            lines = [
                f"Role    : {lan_info.get('role', '-')}",
                f"Address : {lan_info.get('address', '-')}",
                f"Status  : {lan_info.get('status', '-')}",
                "Tip: Click 'Compare Now' to inspect AI!",
            ]
            for i, line in enumerate(lines):
                col = TEXT_PRIMARY if i < 2 else (ACCENT_GOLD if i == 2 else TEXT_MUTED)
                surface.blit(self._font_mono.render(line[:44], True, col), (x0 + 10, 424 + i * 19))
        else:
            surface.blit(
                self._font_section.render("LAST AI MOVE TELEMETRY", True, ACCENT_GOLD),
                (x0 + 10, 402),
            )
            if last_metrics is None:
                surface.blit(
                    self._font_mono.render("No AI move recorded yet.", True, TEXT_MUTED),
                    (x0 + 10, 434),
                )
                surface.blit(
                    self._font_mono.render("Play in PvE/AI-vs-AI to inspect search.", True, TEXT_MUTED),
                    (x0 + 10, 454),
                )
            else:
                lines = [
                    f"Engine  : {last_metrics.algorithm}",
                    f"Decision: {last_metrics.best_move}   Score: {last_metrics.score:+.2f}",
                    f"Expanded: {last_metrics.nodes_expanded} nodes   Cutoffs: {last_metrics.cutoffs}",
                    f"Latency : {last_metrics.elapsed_ms:.2f} ms   Depth: {last_metrics.depth}",
                ]
                for i, line in enumerate(lines):
                    surface.blit(
                        self._font_mono.render(line, True, TEXT_PRIMARY if i == 0 else TEXT_SECONDARY),
                        (x0 + 10, 424 + i * 19),
                    )

        # 7. Academic Benchmark Box (Works in ALL modes, including LAN!)
        bench_rect = pygame.Rect(x0, 516, self._inner_w, 178)
        pygame.draw.rect(surface, CARD_BG, bench_rect, border_radius=8)
        pygame.draw.rect(surface, PANEL_BORDER, bench_rect, width=1, border_radius=8)
        surface.blit(
            self._font_section.render("LIVE ALGORITHM COMPARE", True, ACCENT_GREEN),
            (x0 + 10, 529),
        )

        self._buttons["compare_ai"].enabled = not benchmark_running and not state.is_terminal()
        self._buttons["compare_ai"].label = "Running..." if benchmark_running else "Compare Now"

        if benchmark_running:
            surface.blit(
                self._font_mono.render("Benchmarking on current board...", True, ACCENT_GOLD),
                (x0 + 10, 574),
            )
        elif not benchmark_results:
            surface.blit(
                self._font_mono.render("Click 'Compare Now' to benchmark", True, TEXT_MUTED),
                (x0 + 10, 574),
            )
            surface.blit(
                self._font_mono.render("Minimax vs Alpha-Beta vs Beam+AB", True, TEXT_MUTED),
                (x0 + 10, 594),
            )
            surface.blit(
                self._font_mono.render("on the exact current board state.", True, TEXT_MUTED),
                (x0 + 10, 614),
            )
        else:
            hdr = f"{'Algorithm':<17} {'Nodes':>6} {'Cuts':>5} {'ms':>6}"
            surface.blit(self._font_mono_bold.render(hdr, True, TEXT_SECONDARY), (x0 + 10, 562))
            pygame.draw.line(
                surface, PANEL_BORDER, (x0 + 10, 579), (x0 + self._inner_w - 10, 579), width=1
            )
            for i, m in enumerate(benchmark_results[:4]):
                short_name = m.algorithm[:17]
                row = f"{short_name:<17} {m.nodes_expanded:>6} {m.cutoffs:>5} {m.elapsed_ms:>6.1f}"
                surface.blit(
                    self._font_mono.render(row, True, TEXT_PRIMARY),
                    (x0 + 10, 585 + i * 19),
                )

            if len(benchmark_results) >= 2 and benchmark_results[0].nodes_expanded > 0:
                mm_nodes = benchmark_results[0].nodes_expanded
                ab_nodes = benchmark_results[1].nodes_expanded
                saved_pct = (1.0 - ab_nodes / mm_nodes) * 100.0
                badge = f"Alpha-Beta pruned {saved_pct:.1f}% of Minimax nodes!"
                surface.blit(
                    self._font_mono_bold.render(badge, True, ACCENT_GREEN),
                    (x0 + 10, 668),
                )

        # Bottom controls
        self._buttons["undo"].enabled = can_undo and not ai_thinking and mode != "lan"
        self._buttons["reset"].label = "Rematch" if mode == "lan" else "New Match"

        for btn in self._buttons.values():
            btn.draw(surface, self._font_btn, mouse_pos)