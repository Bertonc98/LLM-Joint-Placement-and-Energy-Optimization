
# Project Instructions

## Objective
Develop clear, correct and maintainable Python implementations
of mathematical optimization and operations research algorithms.

## Engineering principles
- Prefer simple and readable code.
- Avoid unnecessary abstractions and dependencies.
- Use modular functions and classes only when justified.
- Keep mathematical logic separate from experiment scripts.
- Do not introduce architecture without a concrete need.
- Preserve existing functionality unless explicitly requested.

## Mathematical correctness
Before implementing an algorithm:
1. Identify its mathematical formulation.
2. Identify assumptions and constraints.
3. Define valid input domains.
4. Identify expected outputs and edge cases.
5. Identify known theoretical properties.

Never invent mathematical assumptions.
Ask for clarification when the specification is incomplete.

## Python implementation
- Use type hints.
- Follow PEP 8.
- Use NumPy and SciPy where appropriate.
- Prefer explicit and readable variable names.
- Validate inputs at public interfaces.
- Avoid unnecessary global state.
- Document non-obvious mathematical operations.

## Testing
- Use pytest.
- Test normal cases and edge cases.
- Test mathematical invariants.
- Compare against known analytical solutions when possible.
- Use independent reference implementations when available.
- Test numerical tolerances explicitly.
- Never weaken a test just to make incorrect code pass.

## Numerical optimization
When relevant, verify:
- Feasibility of solutions.
- Constraint satisfaction.
- Objective function values.
- Convergence behavior.
- Numerical stability.
- Optimality conditions.
- Sensitivity to tolerances and initialization.

Distinguish numerical evidence from mathematical proof.

## Repository structure
- src/: reusable Python implementation.
- tests/: automated correctness tests.
- experiments/: experimental scripts.
- Keep notebooks and exploratory work out of core modules.

## Workflow
For substantial changes:
1. Inspect the existing implementation.
2. Explain the mathematical approach.
3. Propose a simple implementation plan.
4. Implement the smallest reasonable change.
5. Add or update tests.
6. Run pytest, Ruff and Pyright.
7. Report results and remaining limitations.

When a change alters the project workflow or an established design choice,
update `README.md` so it continues to describe how the project works.

Do not modify unrelated files.
Do not overwrite experimental results without approval.

