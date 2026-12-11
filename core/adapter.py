"""
Adapter layer bridging the course framework (`sa2026.core`) with this project.

If the `sa2026` package is available on PYTHONPATH, the exact course base classes
are imported directly. Otherwise, identical abstract contracts are exposed so the
project runs standalone without breaking compatibility.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from random import Random

try:
    from sa2026.core.heuristic_function import HeuristicFunction
    from sa2026.core.i_action import IAction
    from sa2026.core.problem import Problem
    from sa2026.core.state import State

    USING_COURSE_CORE = True
except ImportError:
    USING_COURSE_CORE = False

    class State(ABC):
        """Fallback contract matching `sa2026.core.state.State`."""

        @abstractmethod
        def __eq__(self, other: object) -> bool:
            raise NotImplementedError

        @abstractmethod
        def __hash__(self) -> int:
            raise NotImplementedError

        @abstractmethod
        def __str__(self) -> str:
            raise NotImplementedError

    class IAction(ABC):
        """Fallback contract matching `sa2026.core.i_action.IAction`."""

        @abstractmethod
        def apply(self, s: State) -> list[State]:
            raise NotImplementedError

        @abstractmethod
        def get_name(self) -> str:
            raise NotImplementedError

    class HeuristicFunction(ABC):
        """Fallback contract matching `sa2026.core.heuristic_function.HeuristicFunction`."""

        @abstractmethod
        def get_h(self, s: State) -> float:
            raise NotImplementedError

    class Problem(ABC):
        """Fallback contract matching `sa2026.core.problem.Problem`."""

        @abstractmethod
        def get_initial_state(self) -> State:
            raise NotImplementedError

        @abstractmethod
        def is_goal(self, state: State) -> bool:
            raise NotImplementedError

        @abstractmethod
        def get_actions(self) -> list[IAction]:
            raise NotImplementedError

        @abstractmethod
        def get_action_cost(self, s: State, a: IAction, next_state: State) -> float:
            raise NotImplementedError

        @abstractmethod
        def get_heuristic_function(self) -> HeuristicFunction:
            raise NotImplementedError

        def get_random_state(self, random: Random) -> State:
            raise NotImplementedError


__all__ = [
    "State",
    "IAction",
    "Problem",
    "HeuristicFunction",
    "USING_COURSE_CORE",
]