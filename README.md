# forge-self-evolve

[forge](https://github.com/supernaiter/llm-forge) is a small harness for LLM-driven
heuristic discovery, FunSearch-style: an LLM mutates candidate programs, a deterministic
scoring function evaluates each one in a sandboxed subprocess, and an archive of
survivors feeds the next generation's prompts.

This repository is forge turned on itself: instead of only evolving solutions to a
fixed problem, forge evolves parts of its own search process — starting with the
handful of English sentences (`forge/operators.py`'s `PERTURBATIONS`) that steer how
the cheap mutation model rewrites a candidate each generation.

It is a superset of [llm-forge](https://github.com/supernaiter/llm-forge) (same core
harness, same license, same author) plus everything needed to run self-evolution:
two additional generic benchmark packs (`bench_capset`, `bench_jssp`), the
self-evolution packs themselves (`projects/forge_meta`, `projects/forge_meta_prompt`),
and a calibration/acceptance pipeline to tell a real improvement from noise.

## Why a separate repo

Self-evolution scoring is one to two orders of magnitude more expensive than normal
forge usage: scoring *one candidate* mutation-prompt means running the whole harness
one or more times end to end, not evaluating one function call. That cost profile
deserves its own repo, its own README, and its own honest results section rather than
being buried as a subdirectory. It was developed and run to date on a single
consumer GPU (enough for a 1.5B cheap model and a 30B model, both local, $0 inference
cost) — the point of publishing it here is to hand it to bigger hardware.

## The playground pattern

A self-evolution candidate is scored by running the *entire* harness against it — which
means the harness needs a disposable copy of itself to run in, isolated from the copy
doing the evolving. Set one up once:

```bash
git clone . /tmp/forge_playground   # or: git clone <this-repo-url> /tmp/forge_playground
export FORGE_META_PLAYGROUND=/tmp/forge_playground
```

`projects/forge_meta/problem.py` and `projects/forge_meta_prompt/problem.py` write a
candidate config into the playground's copy of the relevant problem pack(s), run
`cli.py` there as a subprocess with a real-run gate override, read back the resulting
metrics, and delete the run directory — all under a lock, since the playground's
`config.json` and the cheap-layer's request slots are shared across candidates.
The playground is disposable by design: nothing is ever pushed or pulled from it,
and pointing `FORGE_META_PLAYGROUND` at the wrong directory only costs you a `git
clean` there, never here.

## Two self-evolution packs

**`projects/forge_meta`** evolves four numeric knobs (`batch_size`, `parents`,
`temperature`, `dedup_hamming`) — pure parameter search, no LLM calls in the outer
loop (`param_space`/`render` make it a `param_mode` pack; see `forge/loop.py`).
Score = `auc_by_candidate` from one shortened inner run of `bench_obp`.

**`projects/forge_meta_prompt`** is the harder case: the candidate *is* a JSON list of
3-8 mutation-prompt sentences (`{"perturbations": [...]}`), so the outer loop needs an
LLM to invent new candidates too. Score = the mean z-score (against a one-time
calibration run) of `auc_by_candidate` across three "train" problems
(`bench_obp`/`bench_tsp`/`bench_jssp`); `bench_capset` is held out entirely from
scoring and used only for acceptance testing, specifically to catch a candidate that
overfits the training problems' idiosyncrasies rather than genuinely improving
mutation.

```bash
# one-time: calibrate mu/sigma for the three training problems (15 inner runs)
python3 tools/calibrate_forge_meta_prompt.py --playground /tmp/forge_playground

# run evolution (uses tools/run_real.sh; real-run gate + daily lock apply)
zsh tools/run_real.sh forge_meta_prompt
```

Two cost optimizations live in `projects/forge_meta_prompt/problem.py`: an early-kill
gate (a candidate that tanks the first training problem's score is rejected before
paying for the other two) and running the remaining two training problems in
parallel rather than serially.

## Does it actually work? (honest results)

Three rounds were run to date, each producing a "best" perturbation set by
seed-vs-evolved z-score, then checked against a real acceptance bar: a multi-seed
A/B (`tools/run_ab.sh`, 19 metrics with a stated minimum detectable effect) of the
evolved set against the current production set, on the held-out problem plus one
training problem at full scale.

| round | best z (1 seed, noisy) | what happened | acceptance A/B |
|---|---|---|---|
| 1 | +2.0 | best set was near-verbatim the strategy examples listed in the problem's own prompt (an anchoring effect, not invention) | held-out: +10.0 avg (n=3), not significant vs. MDE |
| 2 (examples removed from the prompt) | +1.49 | genuinely novel set, no plateau across generations | held-out: +13.4 avg (n=5), **3x the round-1 effect size**, still not significant vs. MDE |
| 3 (added early-kill + parallel eval) | +0.48 | mode collapse — six near-duplicate rephrasings of one template | acceptance skipped (below round 2's already-unaccepted result) |

None of the three rounds cleared the acceptance bar — the production perturbation set
was never changed. That is the headline result, stated plainly rather than buried:
**three rounds of self-evolution did not produce a significant, accepted improvement.**

What *is* real: the held-out problem trended in the same direction two rounds running,
with the effect size tripling round-over-round, on two candidate sets with no
sentence in common. That is a genuine (if still statistically unconfirmed) signal
worth more evaluation budget than a single-seed inner run can currently buy — which is
exactly the gap bigger hardware closes. The single-evaluation-per-candidate design
(one inner run, not an average of several) is the known noise source; it was an
explicit cost/signal tradeoff on the hardware this was developed on, not a design
constraint of the approach.

Failure modes actually observed, for anyone extending this:
- **Anchoring**: if the problem description shows example strategies, the model's
  "best" answer tends to be those examples verbatim, not an invention.
- **Mode collapse**: without enough outer-loop diversity pressure, six-way novel sets
  can degenerate into six rephrasings of one template within a handful of generations.
- **Evaluation noise dominates a single-seed inner run**: the same candidate config,
  scored twice with the same random seed, does not necessarily reproduce closely — LLM
  sampling variance in the inner run is a first-order noise source, not a rounding
  error.

This repo excludes prior run artifacts (`runs/`, `reports/`) — they are large and not
byte-for-byte reproducible across different hardware/model choices anyway. The design
rationale above is the durable summary; the numbers are what to reproduce, not what to
trust as absolute.

## Everything else forge can do

See [llm-forge](https://github.com/supernaiter/llm-forge)'s README for the base
harness: writing a new problem pack, islands, model pools, the cheap/smart two-tier
split, and `bench_obp`/`bench_tsp` — the benchmarks this repo also uses as two of the
three self-evolution training problems. `bench_capset` (cap set construction) and
`bench_jssp` (job-shop scheduling dispatch) are this repo's two additions, both
independently implemented from a written specification (no reference implementation
code was read) — see each pack's `BASELINES.md`.

## Setup

```bash
cp .env.example .env.local   # fill in your LLM endpoint(s)
python3 -m pytest tests/ -q  # 180+ tests, no network required (FORGE_MOCK is used throughout)
python3 cli.py projects/stringmax --mock   # smoke-test the plumbing without an API key
```

Depends only on the Python 3.10+ standard library.

## Judging what to add here

Same bar as llm-forge: can the candidate's quality be scored by a deterministic
function, without a human or an LLM in the loop? If yes, write a `problem.py`. If the
scorer itself needs judgment, that judgment has to be formalized first — or it stays
outside the harness.
