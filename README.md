# Chain-Reaction Overload

An adversarial two-player strategy game built in Python for the **4th-Year AI Search Algorithms** course, engineered on top of the `sa2026` search framework architecture.

## Core Highlights
- **Course Framework Compatibility (`sa2026.core`):** Directly integrates with `State`, `IAction`, `Problem`, and `HeuristicFunction` via `core/adapter.py` (with identical standalone fallbacks).
- **Zero-Asset 60 FPS Neon GUI:** Built with `pygame-ce`, featuring rotating vector atoms, critical-mass warning jitter, and wave-by-wave chain-reaction explosion animations.
- **Four Playable Modes:** Local PvP, Human vs. AI (PvE), AI vs. AI spectator mode, and Authoritative 2-Player LAN Multiplayer.
- **Live Academic Benchmark HUD:** Compare `Minimax`, `Alpha-Beta Pruning`, `Beam + Alpha-Beta`, and `Greedy` side-by-side on the exact live board state (nodes expanded, cutoffs, and latency in ms).

## Project Structure
```text
chain_reaction_overload/
├── main.py                  # Entry point (GUI / CLI / LAN flags)
├── config.py                # Global board, AI, and network constants
├── core/adapter.py          # Bridge to sa2026.core base contracts
├── domain/
│   ├── state.py             # Immutable, hashable board state (flat tuples)
│   ├── action.py            # PlaceOrbAction conforming to IAction
│   ├── rules.py             # Simultaneous wave explosion physics + animation frames
│   ├── problem.py           # ChainReactionProblem conforming to Problem
│   └── heuristics.py        # SimpleOrbHeuristic & CriticalClusterBFSHeuristic (BFS)
├── ai/
│   ├── base_agent.py        # Unified BaseAgent contract + O(N) tactical move ordering
│   ├── greedy_agent.py      # 1-ply Greedy Best-First baseline
│   ├── minimax_agent.py     # Unpruned depth-limited Minimax reference
│   ├── alphabeta_agent.py   # Exact Alpha-Beta Pruning with move ordering
│   ├── beam_alphabeta_agent.py  # Hybrid Beam Search + Alpha-Beta deeper lookahead
│   └── metrics.py           # SearchMetrics telemetry & comparison tables
├── network/
│   ├── protocol.py          # Line-delimited JSON framing & state serialization
│   ├── server.py            # Authoritative 2-player TCP match server
│   └── client.py            # Non-blocking threaded TCP client
├── ui/
│   ├── cli/terminal_ui.py   # Lightweight terminal interface with live BFS stats
│   └── gui/                 # Theme, animations, vector renderer, telemetry HUD, app
└── tests/                   # Automated pytest suite (rules, BFS heuristic, AI, LAN)
```

## AI Agents & Heuristics

| Agent | Search Family | Lookahead | Role in Project |
| :--- | :--- | :--- | :--- |
| **CriticalClusterBFSHeuristic** | Uninformed (BFS) + Heuristic | Static | Finds connected critical-cell components via BFS and evaluates positional control & threats |
| **GreedyAgent** | Informed (Greedy) | 1-ply | Fast local baseline; falls into multi-turn chain-reaction traps |
| **MinimaxAgent** | Adversarial (Minimax) | Depth 2–3 | Exact unpruned game-tree reference |
| **AlphaBetaAgent** | Adversarial (Alpha-Beta) | Depth 3 | Exact Minimax equivalence with 60–90% node pruning via tactical move ordering |
| **BeamAlphaBetaAgent** | Local/Beam + Adversarial | Depth 4 (`k=6`) | Forward-prunes weak moves using `h(s)` to achieve deeper real-time tactical vision |

## Installation & Quick Start

```bash
pip install -r requirements.txt
```

### Run Desktop GUI (Default: 6x6)
```bash
python main.py
python main.py --size 5
```

### Run Terminal Mode (CLI)
```bash
python main.py --cli --size 5
```

### Run 2-Player LAN Multiplayer
* **Via GUI:** Click `LAN 2P` on the sidebar, then click `HOST MATCH` on Machine 1 and `JOIN MATCH` (entering the Host's LAN IP) on Machine 2.
* **Via CLI Flags:**
```bash
# Machine 1 (Host - Red)
python main.py --host

# Machine 2 (Client - Blue)
python main.py --join <HOST_LAN_IP>
```

### Run Automated Test Suite
```bash
pytest -v
```
