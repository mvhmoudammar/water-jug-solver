# Water Jug Problem: Streamlit App

## Setup and run (macOS)

Needs Python 3.10 or newer (`python3 --version`).

```bash
cd path/to/water_jug
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
python3 -m streamlit run app_web.py
```
cd /Users/mahmoudammar/Desktop/jug/water_jug
source .venv/bin/activate
python3 -m streamlit run app_web.py



The app opens at http://localhost:8501. The first load trains the model, which can take
some seconds. Stop with `Ctrl+C`, leave the environment with `deactivate`, and next time
run only `source .venv/bin/activate` and the last command.

## Common pitfalls

| Symptom or mistake | Fix |
|---|---|
| `python3 app_web.py` shows warnings and no page | Use `python3 -m streamlit run app_web.py`. |
| `No module named streamlit` | Activate `.venv`, then install the requirements. `which python3` should point inside `.venv`. |
| `externally-managed-environment` from pip | You are installing outside the virtual environment (common with Homebrew Python). |
| `ModuleNotFoundError: solver_engine` | Keep all `.py` files in one folder and run from it. |
| Theme looks different | Keep `.streamlit/config.toml` in the folder you run from. Finder hides it; press `Cmd+Shift+.`. |
| Port 8501 is busy | Add `--server.port 8502`. |
| Model changes have no effect | Clear the cache (app menu, "Clear cache") or restart the server. |
| `session_state.step cannot be modified` after editing | Change a widget's state only in a callback or before the widget is drawn. |
| HTML shows up as raw text | Markdown treats indented lines as code, so build HTML strings without indentation. |
| Moving a venv to another folder breaks it | Delete `.venv` and create it again. |

## How the modules interact

```
app_web.py ──> solver_engine.py   (validate, search, exact distances)
    │ ───────> ml_predictor.py ──> solver_engine.py   (training labels)
    └ ───────> ui_components.py   (draws results; no search logic)
```

| Module | Role |
|---|---|
| `solver_engine.py` | Pure Python: problem and result types, validation, moves, BFS, DFS, A*, weight tuning, comparison. |
| `ml_predictor.py` | Builds the dataset, trains and evaluates the forest, exposes `predict_remaining`. |
| `ui_components.py` | CSS, jugs, the two result cards, the comparison table. |
| `app_web.py` | Inputs, session state, step navigation, model caching, page assembly. |

On **Solve**, the app validates the inputs, runs all three algorithms once, and stores the
results and exact distances in `st.session_state`. Moving between steps reuses them. The
selected algorithm's card and its table row come from the same run.

## Search algorithms

A state is `(a, b)`. There are six moves: fill either jug, empty either jug, or pour one
into the other. No-op moves are dropped. The goal is the target volume in **either** jug.

**Solvability:** the target must be between 0 and the larger capacity, and a multiple of
`gcd(c1, c2)`. Every move keeps volumes multiples of the gcd, and Bezout's identity makes
each such volume up to the larger capacity measurable.

- **BFS** explores level by level with a queue, so it returns the fewest moves.
- **DFS** follows one branch deeply using an explicit stack (no recursion limit). Its
  path can be longer than necessary.
- **Weighted A\*** expands the state with the lowest `f = g + w·h`, where `g` is moves so far
  and `h = 1 + gap / max(c1, c2)` (0 at the goal). `gap` is the distance from the target to
  Jug 1, Jug 2, or their sum.

**Weight optimization:** A* runs once for each `w` in `{0, 0.25, 0.5, 1, 1.5, 2, 3, 5}`.
The winner has the fewest steps, then the fewest nodes explored, then the smallest `w`.
`h` is not guaranteed admissible, but `w = 0` is uniform-cost search, which is optimal,
so the selected path is always a shortest one.

**Reading the metrics:** *Nodes Explored* counts states expanded. The A* *Time* is the
winning run only; the cost of the whole sweep is shown separately on the summary card.
So "Optimized" means fewer or equal nodes than `w = 0`, not less total work. Sub-millisecond
timings vary from run to run.

## ML remaining-steps predictor

1. **Data:** every solvable problem with capacities 1–20. For each state reachable from
   `(0, 0)`, a backward multi-source BFS from the goal states gives the exact shortest
   remaining moves (about 186,000 rows).
2. **Features:** capacities, target, contents, gcd-reduced values, fill ratios, differences
   from the target, free space, and modular "cycle counts" (`k·c1 ≡ target (mod c2)` and
   the reverse), which tell the forest roughly how many pour cycles a target needs.
3. **Model:** `RandomForestRegressor` (40 trees, `min_samples_leaf=2`, `max_features=0.7`).
4. **Evaluation:** 20% of capacity pairs are held out entirely. Mean absolute error was
   about **0.54 steps** in testing. The model is then refit on all data.
5. **In the app:** `st.cache_resource` trains it once per server process. Goal states
   return 0 without calling the model.

**Limits:** the 0.54 figure applies to capacities up to 20. Random forests cannot
extrapolate, so the card warns when a jug is larger. The prediction estimates the
*shortest* remaining moves, so on a DFS path it can differ from the moves left on that
path. The card shows all three numbers. Exact values are cheap to compute for this
puzzle, so the model is a demonstration of ML rather than a necessity.

## A 2-minute demo

1. Solve `4, 3, 2` with BFS (4 steps) and step through it.
2. Switch to DFS (6 steps) and compare the "Left on this path" and "True shortest" values.
3. Try `6, 4, 3` to show the gcd check rejecting an impossible target.
