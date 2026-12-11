"""Search telemetry and academic benchmarking helpers for AI agents."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class SearchMetrics:
    """Performance telemetry captured from a single AI move decision."""

    algorithm: str
    best_move: Optional[tuple[int, int]]
    score: float
    depth: int
    nodes_expanded: int
    cutoffs: int
    elapsed_ms: float
    beam_width: Optional[int] = None

    def summary_line(self) -> str:
        beam_part = f" | beam={self.beam_width}" if self.beam_width is not None else ""
        return (
            f"{self.algorithm:<22} | move={str(self.best_move):<8} | "
            f"score={self.score:+9.2f} | depth={self.depth}{beam_part} | "
            f"nodes={self.nodes_expanded:<6} | cutoffs={self.cutoffs:<5} | "
            f"time={self.elapsed_ms:7.2f} ms"
        )


def format_metrics_table(results: list[SearchMetrics]) -> str:
    """Formats a list of SearchMetrics into a clean comparison table."""
    if not results:
        return "No benchmark results."

    header = (
        f"{'Algorithm':<22} | {'Move':<8} | {'Score':>9} | {'Depth':>5} | "
        f"{'Nodes':>7} | {'Cutoffs':>7} | {'Time (ms)':>9}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for m in results:
        lines.append(
            f"{m.algorithm:<22} | {str(m.best_move):<8} | {m.score:+9.2f} | "
            f"{m.depth:>5} | {m.nodes_expanded:>7} | {m.cutoffs:>7} | {m.elapsed_ms:>9.2f}"
        )
    return "\n".join(lines)