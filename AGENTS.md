# AGENTS

This repository implements HEDAC (Heat Equation Driven Area Coverage) in Python.
Use this guide when making changes so agentic tools follow the project
conventions and can run the right commands.

## Quick Commands
- Install deps (recommended): `uv sync`
- Run main simulation: `uv run python examples/run_hedac.py --config configs/default_params.yaml`
- Run GP single-robot demo: `uv run python examples/run_gp_single_robot.py --config configs/default_params.yaml`
- Run without plots: `uv run python examples/run_hedac.py --config configs/default_params.yaml --no-plot`

## Build / Lint / Test
- Build: no dedicated build step; install deps with `uv sync` and run scripts with `uv run`.
- Lint: `uv run ruff check .`
- Format (optional, no config present): `uv run ruff format .`
- Test (if/when tests exist): `uv run pytest`

### Running a Single Test
There is no `tests/` directory in the repo right now, but when tests are added
use these patterns:
- `uv run pytest tests/test_file.py::TestClass::test_name`
- `uv run pytest tests/test_file.py -k "pattern"`

## Repo Layout
- `src/core/`: main algorithm and parameter handling
- `src/models/`: agent and team models
- `src/utils/`: math, GP helpers, visualization
- `examples/`: CLI entry points for simulations
- `configs/`: YAML configuration files

## Configuration Rules
- Configs live in YAML (see `configs/default_params.yaml`).
- Load configs via `HEDACParams.from_yaml(...)` and access nested values with
  `params.get("section.key", default)`.
- When adding or changing config keys, update:
  - `configs/default_params.yaml`
  - `YAML_CONFIG_GUIDE.md`
  - `README.md` if the user-facing setup changes

## Code Style Guidelines

### Imports
- Order imports as: standard library, third-party, local.
- Prefer explicit imports over wildcard.
- Use relative imports inside `src/` modules (e.g., `from ..utils.math_utils import ...`).
- In `examples/`, follow the existing `sys.path` insertion approach unless
  you are refactoring the package structure.

### Formatting
- 4 spaces per indent; blank line between top-level definitions.
- Keep docstrings in triple double quotes for public classes/functions.
- Avoid large reformatting passes; there is no formatter config in the repo.

### Types
- Add type hints for public functions and class methods.
- Use `np.ndarray` or `numpy.typing.NDArray` for arrays, consistent with
  existing modules.
- Use `Optional[...]` for nullable values and return types when appropriate.
- Convert config values to concrete types (`int`, `float`, `bool`) when read.

### Naming
- Classes: `CapWords`.
- Functions/variables: `snake_case`.
- Constants: `UPPER_SNAKE_CASE`.
- Keep semantic names aligned with the math/controls literature (e.g.,
  `goal_density`, `ergodic_metric`, `heat_field`).

### Error Handling
- Fail fast with clear exceptions (e.g., `ValueError`, `FileNotFoundError`).
- Validate config file paths and required keys before use.
- Avoid swallowing exceptions; let the caller handle failures.

### Numerical and Array Conventions
- Map arrays are `(height, width)` with `0 = free`, `1 = obstacle`.
- `free_cells` from `np.where(map == 0)` are `(y, x)`; agent positions are
  `[x, y]` floats. Convert carefully when indexing.
- Normalize probability-like arrays with `normalize_to_pdf` or explicit
  sum-based normalization (`+ 1e-10` for stability).
- Prefer vectorized NumPy operations; only use Python loops where needed.
- Numba-accelerated routines should remain pure and avoid Python objects.

### Randomness and Reproducibility
- Seed with `params.random_seed` via `np.random.seed(...)` in entry points.
- Avoid hidden sources of randomness in utility functions unless documented.

### Plotting and Output
- Plotting is optional; respect `--no-plot` in CLI flows.
- Output artifacts (plots, results) should go under `output/`.
- Keep plotting helpers in `src/utils/visualize_gp.py` or examples.

### File and Path Handling
- Use `os.path` utilities to match existing code style.
- Handle relative paths in configs by resolving against the config file
  directory.

## Linting Notes
- `ruff` is the configured linter (dev dependency in `pyproject.toml`).
- No explicit rule set is present; keep changes minimal and consistent with
  existing patterns.

## Cursor / Copilot Rules
- No `.cursor/rules/`, `.cursorrules`, or `.github/copilot-instructions.md`
  files were found at the time of writing.

## When Adding New Functionality
- Put algorithmic logic in `src/core/` and reusable helpers in `src/utils/`.
- Update examples if behavior or config changes affect usage.
- Keep public APIs documented with docstrings and basic parameter validation.
