# Active-lane rejection sampling: CPU experiment

PR #41228 head 01511e81047a49283b7a748a8b9067ffd60d0894, base d3f12669d7db55596d413eba9cfcd214ae5a3ea4.
Candidate source commit 2b32189282d6d62b85f13ac6a070caaf06bf8d69 on this independent branch.
AI-assisted research; not a new upstream PR. No change to the existing PR branch.
Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python study.py` with JAX 0.9.0.1 CPU, NumPy 2.3.5.
The source-equivalent harness reconstructs PTRS with ordinary random.split/uniform, keeps the current PR's first accepted output, and uses the installed Stirling helper. It does not run the newer private Threefry counts path or the exact native checkout.

For each lane, needs_pmf = !accepted && !accept1 && !reject. All other
lanes' acceptance outcome or saved sample is independent of log-PMF.
Substituting lambda for k in those lanes cannot change acceptance in
exact arithmetic, while preventing irrelevant tails from triggering the
vector's general deviance path. Induction over the loop preserves
accepted flags, retained samples and random keys. The fast/general
branch may be lowered differently by a compiler; this is not a universal
bitwise floating-point equivalence proof.

18 configurations: shapes 512,8192,65536; rates 10,100,1e4,3e6,1e8 and
mixed repeated [10,100,1e4,3e6,1e8]; 12 keys each, 5,345,280 compared
samples, all exactly equal between reconstructed current PR and mask.
No negative/unaccepted output. Timing uses warmed JIT and synchronous
completion, randomized order, median of 12 calls, noninstrumented version.
Separate instrumented replay counts general branches (not timed).
Large rates only: general branches 303 -> 9 (-97.03%), geometric mean
masked/head time ratio .945905 (~5.41% lower); all 18 ratio .973808
(~2.62% lower). These single-machine timings are noisy and not universal.
At size65536 rate10, masked time 13.129 ms vs head 12.301 ms (+6.7%);
at mixed size65536 12.033 vs 11.673 ms (+3.1%).
At size65536 rate3e6 and1e8, normalized variance:
baseline .9046 and1.4572; current PR .9978 and .9978; mask exactly same.
These are empirical moments, not a formal distributional proof.
Raw measurements are in the local reproducibility archive; this branch
contains source-equivalent scripts and the summary.
Native tests, new JAX/XLA CPU/GPU profiling, and maintainers' scope
approval are still required before incorporating into the active PR.
