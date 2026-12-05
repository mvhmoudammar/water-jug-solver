"""Single-page Streamlit entry point for the Water Jug Problem.

Run with:  python3 -m streamlit run app_web.py
"""
from __future__ import annotations

import streamlit as st

from ml_predictor import ModelBundle, in_training_range, predict_remaining, train_model
from solver_engine import ALGORITHMS, Problem, compare_algorithms, distances_to_goal, validate
from ui_components import inject_styles, render_comparison_table, render_jugs, render_results_cards

MAX_INPUT = 1000


@st.cache_resource(show_spinner="Training the ML model (first run only)…")
def load_model() -> ModelBundle:
    """Train once per server process and reuse across reruns and sessions."""
    return train_model()


def solve_current(problem: Problem, algorithm: str) -> None:
    """Validate, solve with all algorithms, and store the outcome in session state."""
    ok, message = validate(problem)
    st.session_state.step = 0
    if not ok:
        st.session_state.pop("solution", None)
        st.session_state.error = message
        return
    results = compare_algorithms(problem)
    st.session_state.error = None
    st.session_state.solution = {
        "problem": problem,
        "algorithm": algorithm,
        "results": results,
        # The selected result comes from the same run shown in the table.
        "result": next(r for r in results if r.algorithm == algorithm),
        "distances": distances_to_goal(problem),
        "message": message,
    }


def move_step(delta: int, last: int) -> None:
    """Button callback. Runs before widgets are redrawn, so the slider stays in sync."""
    st.session_state.step = min(max(st.session_state.step + delta, 0), last)


def render_inputs() -> None:
    """Header, problem inputs, algorithm selector, and Solve button."""
    st.title("Water Jug Problem")
    st.write(
        "Measure an exact volume using two unmarked jugs. You can fill a jug, "
        "empty it, or pour one into the other until either is full or empty."
    )
    col1, col2, col3 = st.columns(3)
    cap1 = col1.number_input("Jug 1 capacity (L)", 1, MAX_INPUT, 4, step=1)
    cap2 = col2.number_input("Jug 2 capacity (L)", 1, MAX_INPUT, 3, step=1)
    target = col3.number_input("Target volume (L)", 0, MAX_INPUT, 2, step=1)
    algorithm = st.selectbox("Algorithm", ALGORITHMS)
    problem = Problem(int(cap1), int(cap2), int(target))

    if st.button("Solve", type="primary"):
        solve_current(problem, algorithm)

    if st.session_state.get("error"):
        st.error(st.session_state.error)
    solution = st.session_state.get("solution")
    if solution and (solution["problem"], solution["algorithm"]) != (problem, algorithm):
        st.info("Inputs changed. Press Solve to update the results below.")


def render_solution(model: ModelBundle) -> None:
    """Simulation, step controls, result cards, and comparison table."""
    solution = st.session_state.solution
    problem: Problem = solution["problem"]
    result = solution["result"]
    last = result.steps

    st.divider()
    st.subheader("Step-by-step simulation")
    st.caption(
        f"Jugs {problem.cap1} L and {problem.cap2} L · target {problem.target} L · "
        f"{result.algorithm}. {solution['message']}"
    )

    # Controls come before the jugs in code so that `step` is final when drawing.
    jug_area = st.container()
    if last > 0:
        previous_col, slider_col, next_col = st.columns([1, 4, 1], vertical_alignment="bottom")
        previous_col.button(
            "← Previous", on_click=move_step, args=(-1, last),
            disabled=st.session_state.step <= 0,
        )
        slider_col.slider("Step", 0, last, key="step")
        next_col.button(
            "Next →", on_click=move_step, args=(1, last),
            disabled=st.session_state.step >= last,
        )

    step = st.session_state.step
    state = result.path[step]
    with jug_area:
        action = "Start: both jugs empty" if step == 0 else result.actions[step - 1]
        st.markdown(f"**Step {step} of {last}** · {action}")
        render_jugs(problem, state)
    if last == 0:
        st.success("The target is already met at the start, so no moves are needed.")

    st.divider()
    st.subheader("Results")
    render_results_cards(
        result,
        step,
        predicted=predict_remaining(model, problem, state),
        true_shortest=solution["distances"].get(state),
        holdout_mae=model.holdout_mae,
        in_range=in_training_range(model, problem),
    )
    with st.expander("Full solution path"):
        lines = [f"0. Start → {result.path[0]}"]
        lines += [f"{i}. {a} → {result.path[i]}" for i, a in enumerate(result.actions, 1)]
        st.text("\n".join(lines))

    st.divider()
    st.subheader("Algorithm comparison")
    render_comparison_table(solution["results"], result.algorithm)


def main() -> None:
    """Assemble the page."""
    st.set_page_config(page_title="Water Jug Problem", page_icon="💧", layout="centered")
    inject_styles()
    st.session_state.setdefault("step", 0)
    # Re-assigning keeps the value if the slider is not drawn on some rerun.
    st.session_state.step = st.session_state.step
    model = load_model()
    render_inputs()
    if "solution" in st.session_state:
        render_solution(model)


if __name__ == "__main__":
    main()
