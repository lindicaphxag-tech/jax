# Poisson higher-order AD follow-up (2026-12-13)

Exploratory CPU study; no claim of full upstream CI or acceptance.
Source candidate commit: 62076ee1c0b02a714d60fa54dfa2352d1ed8c88b.
The comparison was run with isolated function bodies on installed JAX 0.9.0.1,
not a full checkout of either source version.

Seed 20261214, 8192 generated float32 pairs; positive far tail,
finite primal and normal representable reference derivatives.
3391 eligible finite-primal cases for each method.
Error means nonfinite or relative error > 1e-5.

| Source | Rate gradient errors | Reverse second derivative errors | Forward-over-reverse errors |
|---|---:|---:|---:|
| Original PR head 2beab456 | 1445 | 1121 | 1121 |
| First-order research candidate | 0 | 552 | 552 |
| Staged-quotient research candidate | 0 | 0 | 0 |
| Updated upstream PR head 01511e8 | 0 | 552 | 552 |

The staged candidate and original PR source produced bitwise-equal forward
values on all 3391 cases. Maximum finite relative error in the staged
candidate: first derivative 8.432120063858358e-08, second derivative
1.0595973164947088e-07. No claim of bitwise equality against the newer head.

Compiler observation: for a custom-JVP count/rate helper at count=1e38,
rate=1e37, eager rate derivative is -1e-36 and compiled output is -0.0
without the barrier. Optimized CPU HLO explicitly multiplies rate by itself
and divides count by that product. With the barrier, optimized HLO retains
two divides and compiled output is -1e-36. The simple negative staged
division expression alone need not exhibit the same failure.

OpenXLA already has related issue #50214 and PR #50221; rollback #55136
was open when checked. The current simplifier uses ShouldReassociateDivide().
Do not submit a duplicate compiler patch based only on the older local runtime.

The official Poisson PR advanced independently during this audit. Do not
replace its newer scaled-division or constant-count fixes with this research
branch. The checkout probe is provided for subsequent exact-head execution;
the isolated test is not a native full-checkout run. Need broader mixed
tangent, boundary, constant operand, dtype/device, and performance validation.
AI-assisted analysis and experimental code. No additional upstream merge
or formal paper authorship is claimed.
