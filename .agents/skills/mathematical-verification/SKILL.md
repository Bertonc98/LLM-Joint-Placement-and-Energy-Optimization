
---
name: mathematical-verification
description: Use when designing tests or reviewing the mathematical and numerical correctness of optimization algorithms.
---

# Mathematical Verification

Review implementations independently of their original implementation reasoning.

1. Identify mathematical invariants.
2. Identify known analytical solutions.
3. Test feasible and infeasible instances.
4. Check objective function calculations.
5. Verify constraint satisfaction.
6. Test boundary and degenerate cases.
7. Compare against trusted reference solvers when available.
8. Check numerical tolerances and stability.
9. Test convergence and optimality properties when applicable.
10. Use Hypothesis for useful mathematical properties.

For every test, explain what mathematical property it verifies.

Distinguish:
- Correct execution.
- Numerical agreement.
- Empirical convergence.
- Mathematical guarantees.

Never treat passing unit tests as proof of mathematical correctness.

