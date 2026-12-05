"""Machine-learning estimate of the remaining moves from any state.

Labels come from exact shortest-path distances computed by ``solver_engine``.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import gcd
from typing import List, Tuple

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit

from solver_engine import Problem, State, distances_to_goal, is_goal, validate

TRAIN_MAX_CAPACITY = 20
RANDOM_SEED = 42


@dataclass
class ModelBundle:
    """A trained model plus the facts needed to judge its predictions."""

    model: RandomForestRegressor
    max_capacity: int
    samples: int
    holdout_mae: float


def _cycle_count(target: int, source: int, sink: int) -> int:
    """Solve ``k * source ≡ target (mod sink)`` for the smallest ``k >= 0``.

    ``k`` indicates how many times the source jug must be filled to measure the
    target, which relates strongly to solution length. All arguments must
    already be divided by gcd(source, sink).
    """
    return 0 if sink == 1 else (target * pow(source, -1, sink)) % sink


def make_features(problem: Problem, state: State) -> List[float]:
    """Turn a problem and state into a numeric feature vector."""
    c1, c2, t = problem.cap1, problem.cap2, problem.target
    a, b = state
    divisor = gcd(c1, c2)
    largest = max(c1, c2)
    r1, r2, rt = c1 // divisor, c2 // divisor, t // divisor
    k1, k2 = _cycle_count(rt, r1, r2), _cycle_count(rt, r2, r1)
    # Same idea for the current contents: how "far along" each jug already is.
    now_a, now_b = (a + b) // divisor, abs(a - b) // divisor
    return [
        c1, c2, t, a, b,
        k1, k2, min(k1 * (r1 + r2) / r2, k2 * (r1 + r2) / r1),
        _cycle_count(now_a, r1, r2), _cycle_count(now_b, r1, r2),
        divisor,
        r1, r2, rt,
        a / c1, b / c2, t / largest,
        a - t, b - t, a + b - t,
        c1 - a, c2 - b,
    ]


def generate_dataset(
    max_capacity: int = TRAIN_MAX_CAPACITY,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build ``(X, y, groups)`` from every solvable problem up to ``max_capacity``.

    ``y`` is the shortest number of remaining moves. ``groups`` identifies the
    capacity pair, so evaluation can hold out whole pairs.
    """
    features: List[List[float]] = []
    labels: List[int] = []
    groups: List[int] = []
    for c1 in range(1, max_capacity + 1):
        for c2 in range(1, max_capacity + 1):
            for target in range(max(c1, c2) + 1):
                problem = Problem(c1, c2, target)
                if not validate(problem)[0]:
                    continue
                for state, remaining in distances_to_goal(problem).items():
                    features.append(make_features(problem, state))
                    labels.append(remaining)
                    groups.append(c1 * 1000 + c2)
    return np.array(features, dtype=float), np.array(labels, dtype=float), np.array(groups)


def _new_forest() -> RandomForestRegressor:
    """Create the regressor with settings that balance accuracy and speed."""
    return RandomForestRegressor(
        n_estimators=40,
        min_samples_leaf=2,
        max_features=0.7,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )


def train_model(max_capacity: int = TRAIN_MAX_CAPACITY) -> ModelBundle:
    """Measure error on unseen capacity pairs, then refit on all the data."""
    x, y, groups = generate_dataset(max_capacity)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_SEED)
    train_idx, test_idx = next(splitter.split(x, y, groups))
    evaluator = _new_forest().fit(x[train_idx], y[train_idx])
    mae = float(mean_absolute_error(y[test_idx], evaluator.predict(x[test_idx])))

    model = _new_forest().fit(x, y)
    model.n_jobs = 1  # single-row predictions are faster without worker threads
    return ModelBundle(model=model, max_capacity=max_capacity, samples=len(y), holdout_mae=mae)


def predict_remaining(bundle: ModelBundle, problem: Problem, state: State) -> float:
    """Predict the shortest remaining moves from ``state``.

    Goal states return 0 directly, since no estimate is needed.
    """
    if is_goal(state, problem.target):
        return 0.0
    row = np.array([make_features(problem, state)], dtype=float)
    return max(0.0, float(bundle.model.predict(row)[0]))


def in_training_range(bundle: ModelBundle, problem: Problem) -> bool:
    """Random forests cannot extrapolate, so flag capacities beyond training."""
    return max(problem.cap1, problem.cap2) <= bundle.max_capacity
