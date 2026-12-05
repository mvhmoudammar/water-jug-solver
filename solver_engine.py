"""Core Water Jug logic: state space, validation, and search algorithms.

This module has no Streamlit or ML dependencies, so it can be tested alone.
A state is a tuple ``(a, b)``: litres currently held in Jug 1 and Jug 2.
"""
from __future__ import annotations

import heapq
import time
from collections import deque
from dataclasses import dataclass, field, replace
from itertools import count
from math import gcd
from typing import Callable, Dict, List, Optional, Sequence, Tuple

State = Tuple[int, int]
Parents = Dict[State, Tuple[Optional[State], str]]

START: State = (0, 0)
ALGORITHMS: Tuple[str, ...] = ("BFS", "DFS", "A* (Optimized)")
WEIGHT_CANDIDATES: Tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0)


@dataclass(frozen=True)
class Problem:
    """A Water Jug instance. The goal is ``target`` litres in either jug."""

    cap1: int
    cap2: int
    target: int


@dataclass
class SearchResult:
    """Outcome of one search run.

    ``path`` holds every state from start to goal, and ``actions[i]`` is the
    move that turns ``path[i]`` into ``path[i + 1]``.
    """

    algorithm: str
    solved: bool
    path: List[State] = field(default_factory=list)
    actions: List[str] = field(default_factory=list)
    nodes_explored: int = 0
    time_ms: float = 0.0
    message: str = ""
    weight: Optional[float] = None
    tuning_ms: float = 0.0

    @property
    def steps(self) -> int:
        """Number of moves in the solution."""
        return len(self.actions)


def validate(problem: Problem) -> Tuple[bool, str]:
    """Check solvability and explain the verdict.

    Every volume reachable in a jug is a multiple of gcd(cap1, cap2) (Bezout's
    identity), and a single jug cannot hold more than the larger capacity.
    """
    c1, c2, t = problem.cap1, problem.cap2, problem.target
    if c1 <= 0 or c2 <= 0:
        return False, "Both jug capacities must be positive whole numbers."
    if t < 0:
        return False, "The target volume cannot be negative."
    if t > max(c1, c2):
        return False, f"Target {t} L is larger than the biggest jug ({max(c1, c2)} L)."
    divisor = gcd(c1, c2)
    if t % divisor != 0:
        return False, f"Target {t} L is not a multiple of gcd({c1}, {c2}) = {divisor}."
    return True, f"Solvable: {t} is a multiple of gcd({c1}, {c2}) = {divisor}."


def is_goal(state: State, target: int) -> bool:
    """Return True if either jug holds exactly the target volume."""
    return target in state


def successors(state: State, problem: Problem) -> List[Tuple[str, State]]:
    """Return all ``(action, next_state)`` pairs that actually change the state."""
    a, b = state
    c1, c2 = problem.cap1, problem.cap2
    to_2 = min(a, c2 - b)  # amount that can move from Jug 1 to Jug 2
    to_1 = min(b, c1 - a)  # amount that can move from Jug 2 to Jug 1
    moves = [
        ("Fill Jug 1", (c1, b)),
        ("Fill Jug 2", (a, c2)),
        ("Empty Jug 1", (0, b)),
        ("Empty Jug 2", (a, 0)),
        ("Pour Jug 1 → Jug 2", (a - to_2, b + to_2)),
        ("Pour Jug 2 → Jug 1", (a + to_1, b - to_1)),
    ]
    return [(name, nxt) for name, nxt in moves if nxt != state]


def _build_result(
    name: str, parents: Parents, goal: Optional[State], explored: int, started: float
) -> SearchResult:
    """Walk parent links back from the goal and package a ``SearchResult``."""
    path: List[State] = []
    actions: List[str] = []
    node = goal
    while node is not None:
        path.append(node)
        previous, action = parents[node]
        if previous is not None:
            actions.append(action)
        node = previous
    path.reverse()
    actions.reverse()
    solved = goal is not None
    return SearchResult(
        algorithm=name,
        solved=solved,
        path=path,
        actions=actions,
        nodes_explored=explored,
        time_ms=(time.perf_counter() - started) * 1000,
        message="Solved" if solved else "No solution found",
    )


def bfs(problem: Problem) -> SearchResult:
    """Breadth-first search. Guarantees the fewest moves."""
    started = time.perf_counter()
    parents: Parents = {START: (None, "")}
    queue: deque[State] = deque([START])
    explored = 0
    while queue:
        state = queue.popleft()
        explored += 1
        if is_goal(state, problem.target):
            return _build_result("BFS", parents, state, explored, started)
        for action, nxt in successors(state, problem):
            if nxt not in parents:
                parents[nxt] = (state, action)
                queue.append(nxt)
    return _build_result("BFS", parents, None, explored, started)


def dfs(problem: Problem) -> SearchResult:
    """Iterative depth-first search. Finds *a* path, not necessarily the shortest.

    An explicit stack avoids Python's recursion limit on large capacities.
    """
    started = time.perf_counter()
    parents: Parents = {}
    stack: List[Tuple[State, Optional[State], str]] = [(START, None, "")]
    explored = 0
    while stack:
        state, previous, action = stack.pop()
        if state in parents:
            continue
        parents[state] = (previous, action)
        explored += 1
        if is_goal(state, problem.target):
            return _build_result("DFS", parents, state, explored, started)
        # Reversed so that the first listed action is tried first.
        for next_action, nxt in reversed(successors(state, problem)):
            if nxt not in parents:
                stack.append((nxt, state, next_action))
    return _build_result("DFS", parents, None, explored, started)


def heuristic(state: State, problem: Problem) -> float:
    """Estimate closeness to the goal (0 at the goal).

    ``1 + gap / largest_capacity``, where ``gap`` is how far Jug 1, Jug 2, or
    their combined volume is from the target. It is informative but not
    guaranteed admissible, which is why weight tuning keeps ``w = 0``.
    """
    if is_goal(state, problem.target):
        return 0.0
    a, b = state
    t = problem.target
    gap = min(abs(a - t), abs(b - t), abs(a + b - t))
    return 1.0 + gap / max(problem.cap1, problem.cap2)


def weighted_a_star(problem: Problem, weight: float = 1.0) -> SearchResult:
    """A* ordered by ``f(n) = g(n) + weight * h(n)``.

    A state is re-queued whenever a cheaper route to it is found.
    """
    started = time.perf_counter()
    parents: Parents = {START: (None, "")}
    best_g: Dict[State, int] = {START: 0}
    tie = count()  # FIFO tie-breaker keeps runs deterministic
    frontier: List[Tuple[float, int, int, State]] = [(0.0, next(tie), 0, START)]
    explored = 0
    goal: Optional[State] = None
    while frontier:
        _, _, g, state = heapq.heappop(frontier)
        if g > best_g[state]:
            continue  # outdated queue entry
        explored += 1
        if is_goal(state, problem.target):
            goal = state
            break
        for action, nxt in successors(state, problem):
            new_g = g + 1
            if new_g < best_g.get(nxt, float("inf")):
                best_g[nxt] = new_g
                parents[nxt] = (state, action)
                f = new_g + weight * heuristic(nxt, problem)
                heapq.heappush(frontier, (f, next(tie), new_g, nxt))
    result = _build_result("A* (Optimized)", parents, goal, explored, started)
    result.weight = weight
    return result


def optimized_a_star(
    problem: Problem, weights: Sequence[float] = WEIGHT_CANDIDATES
) -> SearchResult:
    """Try several heuristic weights and keep the best run.

    Runs are ranked by (steps, nodes explored, weight). Because ``w = 0`` is
    uniform-cost search, which is optimal, the winner is always a shortest path
    as long as 0 is among the candidates. ``time_ms`` is the winning run only;
    ``tuning_ms`` is the cost of the whole weight sweep.
    """
    started = time.perf_counter()
    runs = [weighted_a_star(problem, w) for w in weights]
    best = min(runs, key=lambda r: (not r.solved, r.steps, r.nodes_explored, r.weight))
    return replace(best, tuning_ms=(time.perf_counter() - started) * 1000)


_SOLVERS: Dict[str, Callable[[Problem], SearchResult]] = {
    "BFS": bfs,
    "DFS": dfs,
    "A* (Optimized)": optimized_a_star,
}


def solve(problem: Problem, algorithm: str) -> SearchResult:
    """Validate the problem, then run the chosen algorithm."""
    if algorithm not in _SOLVERS:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    ok, message = validate(problem)
    if not ok:
        return SearchResult(algorithm=algorithm, solved=False, message=message)
    return _SOLVERS[algorithm](problem)


def compare_algorithms(problem: Problem) -> List[SearchResult]:
    """Run every algorithm on the same problem."""
    return [solve(problem, name) for name in ALGORITHMS]


def distances_to_goal(problem: Problem) -> Dict[State, int]:
    """Exact shortest remaining moves for every state reachable from the start.

    Explores the graph once, then runs a multi-source BFS backwards from all
    goal states. Used to label the ML data and to show the true value in the UI.
    """
    seen = {START}
    queue: deque[State] = deque([START])
    reverse: Dict[State, List[State]] = {}
    while queue:
        state = queue.popleft()
        for _, nxt in successors(state, problem):
            reverse.setdefault(nxt, []).append(state)
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    dist = {s: 0 for s in seen if is_goal(s, problem.target)}
    queue = deque(dist)
    while queue:
        state = queue.popleft()
        for previous in reverse.get(state, []):
            if previous not in dist:
                dist[previous] = dist[state] + 1
                queue.append(previous)
    return dist
