# taosc-llm

Prepared-evidence ERM predicate synthesizer (`ERM generic` and `ERM CWE-805`)
built on top of **BinRadar >= 0.5.4** (matching local checkout for the shared
saved-GPE collector `binradar.gpe_collection`; package versions remain unbumped
until stabilization). The local Guix recipe includes the incremental CLI and
GPE runtime sources; compatible native peers still need to be supplied and
deployed separately.

It supports three synthesis modes on the same cached runtime (BRCH v4 writes;
v3 and v4 reads):

- **`no-llm`** *(default)* — deterministic host-side search (no LLM, no REA/Ghidra required)
- **`llm`** — iterative refinement via an isolated Pi SDK 1.4.0 session with 7 restricted read/evaluate tools
- **`manual`** — evaluate and publish a user-supplied predicate directly

> **Boundaries:**
> - Single-first patch selection belongs to BinRadar (`binradar-select-patch`); `taosc-llm` consumes its authenticated `patch-selection.json` and has no legacy `taosc-llm-patch` shim.
> - ERM synthesis and Single mutation checks are rejection-only (`verified=false`), not proof of repair or BinRadar `FINAL`. Ordinary Single setup/FINAL remains a separate runner path.
> - Native execution runs under the caller's container permissions and limits—not a security sandbox.

Mutation imports support current `coverage-v9` compact v6 / feedback v5 captures
and historical v8 / v5 / v4 and v7 / v4 / v3 archives without relabelling them. Current resident
replay captures require explicit `finding_stopped` booleans; deploy compatible
BinRadar/tracer peers together. A finding stop is an authenticated oracle
rejection with `process_outcome=unknown`, not a guest signal or normal exit.
Such captures can supply baseline/mutation data and reject candidates, but the
stopped observation itself cannot establish normal completion or repair. A
separately completed normal candidate can still show observed oracle improvement
under rejection-only scoring, never general repair/FINAL verification. Incomplete
captures and mismatched stop flags are unavailable.

---

## Incremental GPE evidence (opt-in)

A matching development checkout also provides `taosc-llm-gpe`
(`python -m taosc_llm.incremental`) for committed-case warming, retained
FUNCTION import, immutable epoch sealing and delta evaluation. See
[the evidence-pool guide](../../docs/incremental-evidence.md) for commands,
ownership and native-oracle limits. `synthesize` and `select` add
[fixed-first GPE search](../../docs/gpe-synthesis.md) and exact selector publication
on these epochs. `coordinate` and `coordinate-paired` add the
[concurrent subject workflow](../../docs/coordinator.md): private producers,
concrete-first epochs, shared-epoch paired arms, LLM slot gating, cumulative
resume budgets and final-pool reconciliation, always `verified=false`.
Independent verification belongs to BinRadar (`binradar-verify-gpe`, emitting
`gpe-verification-v1`). `taosc-llm-collect-results` projects GPE subject,
paired, publication, and independent verification JSON without loading execution
modules. This does not switch the default staged workflow or claim a
package/channel release.

## Setup

### 1. Python environment
From the repository root:
```sh
uv sync --project utils/taosc-llm
uv run --project utils/taosc-llm taosc-llm-run --help
```

### 2. Optional: Pi SDK & REA/Ghidra (only needed for `llm` mode / static views)
- **Pi SDK 1.4.0** (requires Node >= 22.19):
  ```sh
  npm --prefix utils/taosc-llm/thirdparty/pi ci --ignore-scripts --no-audit --no-fund
  ```
- **Provider credentials**: create a private `provider.env` file (see [`.env.example`](.env.example)) and pass it explicitly via `--provider-env /abs/path/to/provider.env` (never discovered from `$HOME`). Set `OPENAI_MODEL` to the exact provider model ID, including any tag. `llm` and `paired` send it unchanged, with no default or fallback. Only the direct `taosc-llm --model` option overrides it. Optionally add `TAOSC_LLM_REASONING_EFFORT=high`. The per-turn provider budget (`TAOSC_LLM_TIMEOUT_SECONDS`, default 3600) pauses during `test_candidate`. Model calls, host tests and final evaluation share one synthesis deadline across rounds (`--synthesis-timeout` on the runner or `--timeout` on `taosc-llm`, default 10800 seconds). Remove `TAOSC_LLM_HOST_EVALUATION_TIMEOUT_SECONDS` from existing provider files; unknown fields are rejected. Allow extra time for worker cleanup and optional session feedback. The packaged Node adapter is pinned across rounds; keep the checkout and SDK fixed for the whole batch.
- **REA / Ghidra static views** (optional; `no-llm` skips REA automatically):
  ```sh
  guix build -f utils/taosc-llm/static-runtime.scm
  # Or keep a local profile:
  guix package --profile=utils/taosc-llm/.guix-rea \
    --install-from-file=utils/taosc-llm/static-runtime.scm
  ```
  Pass the resolved binary path via `--rea /path/to/rea` (avoid a `mise` shim; resolve with `(cd utils/taosc-llm && mise which rea)`).

### OpenRouter provider pinning

In the private file passed to `--provider-env`, keep `OPENAI_API_KEY` and set:

```dotenv
TAOSC_LLM_PROFILE=openai-compatible
OPENAI_BASE_URL=https://openrouter.ai/api/v1
OPENAI_MODEL=deepseek/deepseek-v4.1-flash-1214
TAOSC_LLM_OPENROUTER_PROVIDER=deepseek
```

`OPENAI_MODEL` chooses the model; the last line pins one serving provider, not
just a preference. Change the slug independently when switching models. A base
slug allows that provider's variants; an exact endpoint slug can narrow them.
The pin applies to synthesis and session feedback. No other provider is tried
when the selected provider is unavailable.

To also exclude low or undisclosed precision, add
`TAOSC_LLM_OPENROUTER_QUANTIZATIONS=bf16,fp16,fp32`. This independent allowlist
can leave **no eligible endpoint**. A provider name alone does not establish
precision. See [OpenRouter routing](https://openrouter.ai/docs/guides/routing/provider-selection).
Both filters require the exact base URL above. Omit both for default routing;
do not set them to empty strings. The runner never auto-selects `.env.openrouter`.

### 3. Quick smoke test (harmless fixture)
```sh
uv run --project utils/taosc-llm taosc-llm-fixture \
  --directory /tmp/taosc-llm-example
```
Add `--rea /path/to/rea` to include static analysis, or `--provider-env /abs/provider.env --pi-sdk-root utils/taosc-llm/thirdparty/pi` for a real LLM smoke run.

---

## Local research defaults

- Source `.py` edits do not invalidate running searches or prepared builds; explicit compatibility versions and actual artifacts govern reuse.
- Dataset loads check structure/required files. Audit all hashes with `taosc-llm-evaluate --dataset DATASET --verify`; use `--strict-verify` alongside evaluation for an admission audit.
- Selector, `taosc-llm-setup`, `taosc-llm` and `taosc-llm-no-llm` accept `--overwrite` for explicit output replacement. No-LLM overwrite and `--resume` are mutually exclusive; active journals stay protected.
- Planning uses one seed-85 pass. Direct `binradar-plan-observations --require-stability` requests paired stability checks.
- Resident external-state audit is off unless `BINRADAR_REPLAY_STRICT_AUDIT=1`; file writes/time/randomness are not rolled back or claimed deterministic. Host FD/process protection remains.

## Experiment runner

`taosc-llm-run` (`python -m taosc_llm.runner`) is the main entry point for running
end-to-end synthesis experiments. Supported modes are `--mode no-llm` (default),
`--mode llm`, and `--mode manual`. For a matched comparison on one live producer,
`--mode paired` runs the no-LLM and LLM modes in order. `--mode single` is a
verification-only mode for a fixed Single, not another synthesis engine.

### Single-first selector

Start from a completed upstream init workdir (`X`) and original-only concrete
corpus (`X/out/br-gen-con`), then run BinRadar's independent selector to publish
a fresh `X-patch` workdir containing schema-5 `patch-selection.json` (`target-normal-v2`):

```sh
guix shell taosc -- \
  uv run --project . binradar-select-patch \
  --subject SUBJECT --workdir X --concrete-run X/out/br-gen-con --workers 4
```

When `taosc-llm-run` is pointed at `X-patch`:
- **Selected Single, mutation only**: `taosc-llm-run --mode single --workdir X-patch` runs `PROBE` then `--run-single-phase binradar` in fresh scratch. It checks the selected `.brpatched` (patch 0 vs candidate 1), not a rebuilt patch or a neutral ERM cache. It does not rerun concrete generation, call a provider, or write `FINAL`. Use matching BinRadar and runner checkouts.
- **Selected Single, ordinary verification**: without `--mode single`, the default runner skips synthesis and runs ordinary BinRadar setup + `FINAL` in fresh scratch. Only a completed, uncut `FINAL` with actual concrete evidence, a valid mutation reference, both verdicts verified and complete mutation coverage can set `verified=true`.
- **Selected ERM**: automatically reuses the authenticated concrete corpus from `patch-selection.json` without mutating `X-patch`, and proceeds to observation import/planning, caching, and predicate synthesis.

Normal controls must remain normal without any fired repair branch, including
for `Single CWE-617`; libc/native abort-PC equality is not required.
`normal_controls=0` is explicit, not normal-preservation or abort-only proof.
Schema-4/v1 **ERM** directories remain usable after full source/corpus/artifact
and original/trial evidence authentication, without rewriting saved metadata.
Schema-4 Singles require fresh selection into a new output. The read-only
collector also reports schemas 2/3 without conferring execution admission.

Mutation-only attempts write `X-patch/out/post-patch-single-NNNNN/run.json`.
`verification.run_directory` points to the attempt's `progress.sbsv` and
`binradar.br`. `verification.status` and `binradar_verification` report:

- `rejected`: a committed same-target or introduced-target crash; `reason` and `iteration` identify the first witness, even if the run later reaches its budget.
- `not_rejected`: no counterexample in the usable comparisons, including a partial sweep stopped by the BinRadar generation deadline, representative-run budget or child `failure-limit`. Normal branch differences are counted separately, not proof that normal behavior was preserved.
- `unavailable`: no usable baseline, no usable candidate observations, missing acknowledged evidence, or an unsupported stop reason.

At `wall-time-reached`, `representative-budget-reached` or `failure-limit`, only
acknowledged attempts count, with at least one comparable mutation and matching
committed counts required for `not_rejected`. An interrupted baseline or mutation
attempt does not count. A `br=null` observation excludes only that pair, not the
remaining comparisons. Gaps and failed attempts retain `binradar-coverage=partial`,
the stop reason and observed/committed counts. `patch0-no-observation`,
`candidate-no-observation` (when patch 0 is usable), and `mutation-discarded`
report what was excluded; none is counted as passing evidence. An exhausted
queue after a symbolic query/expression capacity cutoff likewise preserves its
observed verdict with partial coverage.
The runner's own `--stage-timeout` is a separate operational stop, not a completed
mutation check. Ordinary Single FINAL verification retains its complete-evidence
requirements: producer search budget exhaustion alone is not a verification
cutoff, while MINIMIZER/VERIFIER/BINRADAR deadlines remain disqualifying.

These completed outcomes exit 0. Operational errors exit nonzero and never
promote a partial attempt. `--generation-timeout` must be positive; use
`--forkserver-child-timeout` and `--binradar-representative-budget` to bound a
fresh run. `--mode single --resume --output RUN` starts a fresh attempt for the
same selection, not a continuation of an earlier queue. Neither the selection
nor its `verified=false` publication is rewritten.

### Extended observations after selection

For a selected ERM, plan once and freeze the neutral E9 build for both modes:

```sh
# 1. Fresh output. Requires setup tools, not REA, a provider or a resident.
p=X-patch/out/observations
uv run --project utils/taosc-llm taosc-llm-run \
  --workdir X-patch --stop-after preparation --output "$p"

# 2. Use the completed run directory, not the plan file or prepared/ subdirectory.
uv run --project utils/taosc-llm taosc-llm-run \
  --workdir X-patch --prepared-run "$p" --mode no-llm

# 3. May run concurrently with step 2 after step 1 succeeds.
uv run --project utils/taosc-llm taosc-llm-run \
  --workdir X-patch --prepared-run "$p" --mode llm \
  --provider-env /abs/path/to/provider.env \
  --pi-sdk-root utils/taosc-llm/thirdparty/pi --session-feedback
```

Preparation validates `observation-analysis/observation-plan.json`, then runs
`binradar-setup --generate-binradar`. Only a completed `run.json` and matching
`prepared/manifest.json` authorize reuse. Consumers authenticate the selection,
exact plan (including K=0), setup compatibility version/runtime sources and private copies of the
listed artifacts before generation. They never rebuild on a missing or stale
handoff. A diagnostic-only plan or setup failure fails preparation but retains
analysis and logs. Retry with fresh output. Do not edit a published run.

`--stop-after observations` remains analysis-only; it can report diagnostic
completion. Planning runs (`--plan-observations` and `--stop-after observations|preparation`)
pass `--config <subject/config.env>` (resolved from explicit `--subject` or the
selection's authoritative `source.configuration.subject`) so subject-specific
`BINRADAR_OBS_*` capacity and timeout overrides apply without mutating the
selected workdir. Use `--observation-plan FILE` for a standalone plan, including
older plan-only runs, to build privately on each invocation; imported plans and
`--prepared-run` consumers do not parse live `BINRADAR_OBS_*` settings. `--prepared-run`,
`--observation-plan` and `--plan-observations` are mutually exclusive and not
resume inputs. All three default no-LLM search to `stratified-v2`.

#### Matched no-LLM and LLM evaluation

Separate runs above share a plan and build, **not** a live snapshot. For a comparison on
one function corpus, replace steps 2 and 3 with:

```sh
uv run --project utils/taosc-llm taosc-llm-run \
  --workdir X-patch --prepared-run "$p" --mode paired \
  --provider-env /abs/path/to/provider.env \
  --pi-sdk-root utils/taosc-llm/thirdparty/pi --session-feedback
```

Paired mode requires an authenticated selected ERM, `--prepared-run DIR` or a
runtime-ready `--observation-plan FILE`, and explicit provider configuration.
Provider/SDK and REA preflight apply before generation. One private cached
runtime and resident producer serve both arms. The coordinator warms neutral
concrete cases **once**. Both arms read that cache and keep private candidate
caches. Keep the coordinator directory with its arms. Both datasets freeze
before either search starts. No-LLM then LLM use the same system case IDs:
omit cases left unstarted at the shared cutoff, except the original PoC.
All function cases remain in scope. Only the LLM arm prepares
static views or receives provider options.
The runner checks the live endpoint owner and retained inventory, and compares
all frozen evidence except static views and dataset ID. Missing replay or a
corpus mismatch fails the pair, never switches to offline evaluation. Empty
retained inventory is still zero replay coverage, not a verification result.
Resident replay may reuse prior evaluations, so arm timings are not independent.

Runner `--llm-slots N [--llm-slot-dir DIR]` optionally coordinates the LLM synthesis
stage across local `llm`/`paired` runners sharing that pool (default directory
`/tmp/binradar-llm-slots-<uid>`). Direct runners remain
ungated unless configured; this is not a provider-file setting. The LLM arm waits
after dataset preparation and warming, outside the synthesis/provider timeout,
and retains its live resident. Slot ownership spans the whole synthesis child,
including local tool work and review, and its supervised descendant cleanup.
`--progress-file FILE` publishes host-only diagnostic phases, including
`wait_llm`; it neither changes the frozen pair nor certifies completion. Slots limit
local workers, not remote requests still in flight after a timeout.

The coordinator's `run.json` records shared stages and `arms`. Numbered runs use
`PREFIX-NNNNN`, `PREFIX-no-llm-NNNNN` and `PREFIX-llm-NNNNN` under `out/`;
`PREFIX` defaults to `taosc-llm-paired`. With `--output DIR`, the arm directories
are `DIR/no-llm` and `DIR/llm`. Collect the arm runs, not the coordinator. Check
that the coordinator finished, the pair directories match and both records have
the same `paired_evidence` before comparing. Operational failures stop the pair;
a completed first arm is preserved. Do not resume a pair or either arm: start a
fresh pair. `--dataset`, `--binradar-run`, `--replay-socket`, `--concrete-only`,
`--plan-observations` and early stage stops are not paired inputs.

#### Loftix `just` recipes (single subject & cohort)
From a subject directory (`benchmarks/loftix/<project>/<cve>`):
```sh
w=workdir-0.3.0-alpha.1-init-patch
just post-patch single "$w"      # selected Single only; no provider or plan
# For a selected ERM instead:
just post-patch plan "$w"        # plan and freeze setup; use a fresh run directory
just post-patch no-llm "$w"
just post-patch llm "$w"
# Or instead of those two synthesis jobs:
just post-patch paired "$w"
```

For a **fresh** `exp.list` campaign from `benchmarks/loftix/` or `benchmarks/arvo/`,
use `just experiment-taosc-llm [WORKDIR [PATCHDIR [PLAN]]]`. Run the same command
from `benchmarks/` to interleave both cohorts under one shared job budget.
In that mode, prefix subjects in `--exp-list` with `loftix/` or `arvo/`.
Defaults: `workdir`,
`WORKDIR-patch`, `PATCHDIR/out/observations`, relative to each subject. This
streams each subject through init, concrete generation and selection without
waiting for slower subjects. Singles run `post-patch-single` (MUT) once under
`--jobs`, including in paired campaigns. `--from-stage post-patch-single` checks
only retained Singles without provider calls; planning and synthesis restarts
skip them. ERM preparation releases independent
`no-llm` and `llm` jobs. The campaign defaults to `--jobs 50` ordinary jobs,
`--llm-jobs 10` independent LLM runners, and `--llm-slots 3` simultaneous LLM
syntheses. Explicit flags override `BINRADAR_EXPERIMENT_JOBS`,
`BINRADAR_EXPERIMENT_LLM_JOBS` and `BINRADAR_EXPERIMENT_LLM_SLOTS`, respectively.
Resident startup, dataset preparation and warming can overlap other runners'
syntheses. `WAIT_LLM` holds a runner and its resident but not a synthesis slot.
To reproduce the old coupled limit N, pass `--llm-jobs N --llm-slots N`.
The campaign authorizes provider calls. Failed subjects drop out at each handoff;
any failure makes the overall exit nonzero. It does not run `paired` or FINAL. Read-only views work from either cohort or `benchmarks/`:

- `just experiment-status [RUN]` prints one snapshot and exits. A `*` on PLAN
  marks explicit K=0 fallback; reasons are listed separately, not inside the table.
- `just experiment-watch [RUN]` follows the same run every second until it ends.
  In a terminal use arrows or `j`/`k`, PgUp/PgDn and Home/End to select a subject.
  Use `r` running, `f` failed, `b` fallback, `/` search, `a` reset, Space pause.
  The detail area shows the selected subject's phase, fallback reason or failure.
  `q` or Ctrl-C restores the shell without stopping any jobs. Redirected watch
  output is plain text, not a full-screen display.
- `just experiment-web [RUN] [--bind ADDRESS] [--port PORT]` serves the same snapshot at
  `http://127.0.0.1:8080/` by default. `--bind 0.0.0.0` exposes the history and logs
  on all IPv4 interfaces without authentication. **History** lists run IDs and
  workdirs. From `benchmarks/`, combined runs replace their cohort mirrors in
  the menu; standalone runs and direct cohort links remain available. Sort by
  subject or a stage's running status or duration, toggle **Hide stage times**,
  and click a stage for the last 100 lines (up to 64 KiB) of stdout
  or stderr. Live updates stop on completion or owner loss. Ctrl-C stops only the
  viewer. Python's standard library and bundled HTMX suffice; no CDN or build.
  **Patches** reads the exact saved runner directories from that campaign, not
  the newest numbered runs. **Hide Single** is the initial and Reset setting;
  **All patch types** and **Single only** remain available. **Copy TSV** copies
  the current filtered and sorted overview or the subject comparison for Google
  Sheets. **Copy page TSV** copies only the displayed case page. Sort by either
  arm's rates and counts. The table shows both predicates inline and
  distinguishes checkpoints and rejected diagnostics. Open a subject for publication
  and verification status, then **Inspect cases** for observations.
  Independent arms are shown without deltas. Paired deltas require finished,
  matching evidence and eligible candidates; displayed denominators can differ.
  Single filtering recognizes explicit downstream skips. A **Prior SELECT** label
  identifies the unique matching earlier run when SELECT was skipped. The
  **post-patch-single** line shows the mutation verdict, coverage, counts and
  reasons separately from SELECT, including in **Copy TSV**. A scheduler-only
  verdict is labeled **Campaign status only**. Native concrete transitions are
  not ERM scores. **Branch 0 only** counts normal →
  normal cases with no firing on a complete nonempty candidate trace. **All 0 +
  same hits** also requires equal site visit counts. **Branch match** is N/A
  without both vectors; native originals usually record hits only.
- `just experiment-log SUBJECT [STAGE [RUN]]` follows stdout and stderr.

`RUN` defaults to `latest` under `logs/experiment-taosc-llm/` and is resolved once.
Use `--from-stage` with a filtered `--exp-list` to retry affected subjects;
reuse only compatible prerequisites and choose fresh output paths.

Use `just experiment-taosc-llm-paired [WORKDIR [PATCHDIR [PLAN]]]` instead for one
shared mutation resident per subject, with no-LLM followed by LLM. Pairs use
`--jobs` for their entire lifetime, not `--llm-jobs`. Only the LLM synthesis
subprocess acquires a shared pool slot (`--llm-slots`, default 3). Mutation,
no-LLM, static preparation and warming remain outside that limit. `experiment-taosc-llm-paired-tmp` applies the same
temporary QASAN overlay as `experiment-taosc-llm-tmp`. These authorize provider
calls and require fresh paths. Waiting pairs retain resident memory and an outer
job slot; the monitor shows `WAIT_LLM`. Use the same `--llm-slot-dir` and
`--llm-slots` across simultaneous campaigns for a consistent shared cap. Other
clients and hosts are not covered. After a failure start a fresh
pair; do not splice results from different residents.

For existing selections, use the separate batch stages instead. Skip `plan`
when reusing a completed preparation. From `benchmarks/loftix/` across `exp.list`:
```sh
w=workdir-0.3.0-alpha.1-init-patch
just post-patch-list "$w" exp.list single
just post-patch single "$w" exp.list 4
# For ERMs instead:
just post-patch-list "$w" exp.list
TAOSC_LLM_OBSERVATION_TIMEOUT=1800 just post-patch plan "$w" exp.list 4
just post-patch no-llm "$w" exp.list 4
just post-patch llm "$w" exp.list 2
# Or instead of those two synthesis jobs:
just post-patch paired "$w" exp.list 2
```

- The `llm` and `paired` recipes explicitly pass the private `utils/taosc-llm/.env` provider file and authorize provider requests. `plan` and `no-llm` do not.
- For individual synthesis modes, pass `--plan-observations` to run planning and synthesis in one invocation.
- Use `--observation-timeout SECONDS` (default `1800`, max `3600`) for the total planner wall budget; pass `--observation-fault-reference HEX_PC` only when the native tracer fault PC is independently known to differ from QASAN's `selection.target.fault_addr`.
- Only plans with `analysis_status` of `ok` or `no_additional_separating_slot` (K=0) activate by default; diagnostic-only failures never silently downgrade. Pass `--allow-k0-fallback` on generated planning with runtime activation (enabled by `post-patch plan`) to record explicit `k0_fallback: true` on non-fatal empty diagnostic plans (excluding `execution_error`) and build/reuse a K=0 neutral runtime while preserving the original `analysis_status` and diagnostics. Downstream runs consuming a `k0_fallback: true` plan also skip owned `binradar --generate-binradar` mutation generation (recording `sources.binradar_skipped_reason="observation-k0-fallback"`) and proceed with concrete-only dataset/synthesis.

### Common `taosc-llm-run` patterns

```sh
# Fresh concrete + resident mutation generation, then no-LLM synthesis
uv run --project utils/taosc-llm taosc-llm-run \
  --subject SUBJECT --workdir WORKDIR --generation-timeout 600

# Concrete-only run (skip mutation generation / resident server)
uv run --project utils/taosc-llm taosc-llm-run \
  --subject SUBJECT --workdir WORKDIR --concrete-only

# Reuse completed producers (mutations stay offline unless --replay-socket is given)
uv run --project utils/taosc-llm taosc-llm-run \
  --subject SUBJECT --workdir WORKDIR \
  --concrete-run OLD/concrete --binradar-run OLD/binradar

# Reuse a frozen dataset directly (skip native setup/producers/REA)
uv run --project utils/taosc-llm taosc-llm-run \
  --dataset DATASET --output NEW_RUN --mode no-llm --search-timeout 900

# Resume an existing runner output directory (repeat original search limits)
uv run --project utils/taosc-llm taosc-llm-run \
  --subject SUBJECT --workdir X-patch --output EXISTING_RUN --resume

# Manual predicate check on a frozen dataset
uv run --project utils/taosc-llm taosc-llm-run \
  --dataset DATASET --mode manual --predicate 'rax <= 0'
```

### Key runner options

| Option | Default / Behavior |
|---|---|
| `--mode` | `no-llm` (default), `llm`, `manual`, `paired` (selected ERM comparison), or `single` (fixed-artifact mutation only). |
| `--subject` / `--workdir` | `--subject` defaults to cwd; `--workdir` defaults to `workdir-0.1.24` relative to subject. |
| `--output` / `--run-prefix` | Without `--output`, allocates `<workdir>/out/<prefix>-00000` (`taosc-llm-no-llm-out` for `no-llm`, `taosc-llm-paired` for `paired`, `post-patch-single` for `single`, `taosc-llm-out` otherwise). |
| `--stop-after` | `observations` (analysis only), `preparation` (analysis + neutral build), `generation`, `dataset`, `warm`, or `synthesis` (default). |
| `--prepared-run DIR` | Reuse a completed preparation; no new E9 build. Independent runs own separate resident producers and outputs. |
| `--mount-namespace` | Off by default. Give the owned mutation producer a private Linux user/mount namespace and stable `/mnt` workdir; see below. |
| `--generation-timeout` | Per-phase generation cap in seconds (`7200`; `0` disables). |
| `--warm-timeout` | Soft neutral warm-up limit per run, shared in `paired` (`7200` seconds; `0` unlimited). Loftix and ARVO synthesis recipes accept `TAOSC_LLM_WARM_TIMEOUT`. |
| `--stage-timeout` | Independent hard wall cap for planning/setup/dataset/warm/synthesis (`0` disabled). This can interrupt active workers. |
| `--execution-workers` | Parallel concrete evaluation workers (`1..32`, default `4`). |
| `--search-policy` | `balanced` (default) or `stratified-v2` (default when observation slots are enabled), plus `baseline`, `boundaries`, `refine`, `composed`, `adaptive`. |
| `--max-rounds` / `--session-feedback` | LLM refinement rounds (`1..16`, default `4`) and optional tool-free post-run review (`session-feedback.md`). |
| `--synthesis-timeout` | Overall LLM synthesis wall-clock budget in seconds shared across all refinement rounds (default `10800`; `taosc-llm --timeout`). On expiry, terminates gracefully with `termination="wall-time-reached"`, publishing any incumbent without promoting an unproposed checkpoint. |

---

### Warm-up and synthesis coverage

With `--concrete-run` or a selected ERM, a fresh mutation producer and neutral
warm-up run concurrently for `--stop-after warm` and synthesis. The runner
prepares a temporary system-only dataset without REA, then waits for both
warm-up and replay readiness before freezing the final dataset. `--ready-timeout`
still covers readiness during warm-up. Reduce `--execution-workers` or campaign
job counts if the extra CPU or memory load slows generation. When the runner
also generates concrete cases, reuses a mutation run or has no resident,
warm-up follows dataset preparation. Generation and dataset stops never warm.

Warm-up prioritizes the frozen PoC, then normal controls, then other inputs.
The report keeps dataset order. At the soft cutoff the runner stops launching
new cases and waits for active workers to finish and save their observations.
`warm.json` marks unstarted rows `unavailable` / `warm-timeout`; this is not a
failed stage. The runner continues unless `--stop-after warm` was requested.

`run.json` records `warm.warm_budget` and `synthesis_scope` (original and selected
counts, exclusions by original outcome). For a reduced population, `warm-scope.json`
pins the included system IDs and exclusions. The runner passes its path and digest
to synthesis and reuses them on no-LLM resume. Excluded cases do not drive search,
tools, ranking or publication. Coverage applies only to the selected population;
the dataset and independent FINAL verification are unchanged. A fresh run can
warm the omitted cases. `warm_dataset_id` identifies the input to `warm.json`,
not necessarily the final `dataset_id`. The runner checks the concrete execution
context, ordered inputs and PoC before applying early exclusions. Use
`synthesis_scope.function_cases` for the final function count. A pair reports
the same warm budget in both arm rows; do not add those counts together.

System captures under `evaluation-v3/` are keyed by concrete execution context
and case, not by mutation evidence or static analysis. Matching complete
captures still require authenticated bytes and equal ordered branch vectors.
Old dataset-keyed caches may need warming again. Candidate reports and search
journals remain bound to their actual dataset.

Standalone `taosc-llm-evaluate --dataset DATASET --warm [--timeout SECONDS]`
accepts a positive finite soft budget and otherwise warms without a deadline.
It does not narrow a subsequent independent evaluation. A completed execution
that hit the BRCH capture limit can avoid a repeat for the exact same input,
runtime and descriptor, including nonneutral candidates. Its partial trace
remains unavailable for inference and cannot represent another candidate.

### Stable mutation generation paths (Linux)

Pass `--mount-namespace` to `taosc-llm-run` or set `TAOSC_LLM_MOUNT_NAMESPACE=1`
for Loftix `post-patch no-llm`, `llm` or `paired`. Example from a subject:

```sh
TAOSC_LLM_MOUNT_NAMESPACE=1 just post-patch no-llm "$w"
```

Each owned BinRadar producer privately bind-mounts its workdir at `/mnt`.
The executable, cwd and `@@` input use this fixed prefix; output, logs and
socket remain at host paths. Requires user/mount namespaces, an existing
non-symlink `/mnt`, host workdir/output outside it and a workdir-local PoC.
Namespace errors stop generation, never fall back. The bind is writable and
**not a sandbox**. Setup, concrete evaluation workers and model calls run as
before. Incompatible with `--dataset`, `--binradar-run`, `--concrete-only`,
`--resume`, planning/preparation-only runs and selected Single verification.
Use `paired` for matched evidence: equal path prefixes do not guarantee equal
mutation populations.

## Non-LLM branch-selection synthesis

To run the deterministic host-only synthesizer directly on an already-prepared dataset:

```sh
uv run --project utils/taosc-llm taosc-llm-no-llm \
  --dataset DATASET --output NEW_RESULT --execution-workers 4

# Optional live mutation replay against the dataset's own resident server:
uv run --project utils/taosc-llm taosc-llm-no-llm \
  --dataset DATASET --output NEW_RESULT --replay-socket RUN/replay.sock

# Resume from an existing journal (repeat original limits/policy):
uv run --project utils/taosc-llm taosc-llm-no-llm \
  --dataset DATASET --output EXISTING_RESULT --execution-workers 4 --resume
```

- Uses no LLM provider, no Pi SDK, and (via `taosc-llm-run --mode no-llm`) prepares datasets with `--analysis-provider none`.
- Direct standalone `taosc-llm-no-llm` defaults to `--search-policy balanced`; pass `--search-policy stratified-v2` when working with an observation-enabled dataset.
- **Selection objective** (shared with `llm` mode): reject candidates with known predicate traps before ranking, then minimize designated target crashes on shared known outcomes, then minimize authenticated branch regressions on shared comparable vectors (ties retain the incumbent). Without admitted normal controls, generic search skips the unconditional `(1)` seed. A nonconstant expression still does not prove normal preservation.
- **Stopping:** `observed-goals-met` requires complete evidence. The standalone command and the no-LLM arm of `taosc-llm-run` (including paired mode) also support two independent partial-result limits. Both require a selected candidate with at least one covered target, zero known designated target crashes and zero branch regressions. A known normal target outcome with an authenticated non-firing vector blocks both cutoffs.
  - `--partial-stall-evaluations N` (default `32`): `partial-evidence-stalled` when only evidence gaps remain. These include a known normal exit with unknown activation (e.g. a truncated capture), not an authenticated missed repair hit.
  - `--objective-stall-evaluations N` (default `8`): `objective-stalled` when at least one uncovered target produced a different crash and the rest are other crashes or evidence gaps. Different crashes remain **known, unresolved**, not successful repairs.
  - Each limit counts distinct candidate descriptors evaluated since the last archive improvement, excluding the baseline, cached proposals and repeated proofs. `0` disables that limit only. Neither stop implies verification. Resume preserves the count and requires the same limits.
- **Resume:** repeat the original search limits, policy, workers and replay options. Completed searches return the same selection, not a fresh budget. Implementation changes require a new output; do not rewrite or migrate saved journals.

---

## Standalone Dataset, Evaluation & Manual/LLM CLIs

Setup and evaluation require a matching BinRadar checkout with the v3 runtime
manifest (`brpatches.sbsv`). Rebuild cached artifacts and regenerate producer
runs and datasets that used `brpatches.json`, even for schema-3 datasets. Renaming
files or transferring hashes does not migrate evidence.

For lower-level debugging or dataset iteration outside `taosc-llm-run`:

```sh
# 1. Freeze explicit producer runs into an immutable schema-3 dataset
uv run --project utils/taosc-llm taosc-llm-setup \
  --config SUBJECT/config.env --workdir PREPARED_WORKDIR \
  --concrete-run CONCRETE_RUN --output DATASET \
  --analysis-provider ghidra --rea /path/to/rea   # or --analysis-provider none

# 2. Evaluate a single predicate on the dataset (add --offline to forbid target execution)
uv run --project utils/taosc-llm taosc-llm-evaluate \
  --dataset DATASET --predicate 'rax <= 0' --workers 4

# 3. Synthesize directly on the dataset (manual or Pi LLM)
uv run --project utils/taosc-llm taosc-llm \
  --dataset DATASET --predicate 'rax <= 0' --output MANUAL_RESULT --execution-workers 4

uv run --project utils/taosc-llm taosc-llm \
  --dataset DATASET --provider-env /abs/provider.env \
  --pi-sdk-root utils/taosc-llm/thirdparty/pi \
  --output LLM_RESULT --execution-workers 4 --max-rounds 4
```

- **Predicate grammar**:
  - `ERM generic`: signed 64-bit register/observation expressions (`oN`, `valid(oN)`, `&&`/`||` short-circuit); **nonzero triggers the repair jump**.
  - `ERM CWE-805`: closed safe-clamp grammar over registers, stack cells and bound observations. Size checks use `<` or `<=` against the whole clamp length, not the space remaining from a pointer. `<=` accepts an exact fit only on a nonempty clamp. Guard unsigned observation comparisons with `valid(oN) && ...` or `!valid(oN) || ...` and short-circuit logic; evaluating an unavailable slot traps.

**LLM proposals.** Use the seven requested fields and copy the checked guard. The host
accepts an unambiguous JSON wrapper or non-operative notes, not a different guard,
stale identity or invented citation. `address_like_operands` flags possible pointers
from the plan and inline examples. Model tools and final proposals reject suspected
absolute heap/stack/code address cutoffs (small fixed NULL/low-page offset guards
remain distinct from ASLR layout cutoffs); use supported relations or object bounds instead. This
heuristic is not a type guarantee and does not change the manual grammar.

Pi automatically compacts long context through tool-free summaries using the same
configured provider (`TAOSC_LLM_COMPACTION_THRESHOLD` optionally sets an explicit
token trigger below `TAOSC_LLM_CONTEXT_WINDOW`; otherwise Pi's 16,384-token reserve
applies). Summary requests consume the active phase's request/token/time
budgets. Compaction shortens model context without deleting original tool
results or feedback from private host logs.

`--session-feedback` asks for one short, tool-free critique (250 words/four bullets)
after the verdict is frozen. Its separate accounting includes up to two preparation
summary requests plus one review response, all within the fresh review deadline.
The response budget includes reasoning and is capped at
`min(max_tokens, 32768)`; explicit reasoning effort above `low` is reduced for this
review only. Unset stays unset. `feedback_output_limit` means the response was
truncated; no partial review is saved as Markdown or used to change the candidate.

### Results and artifacts

A completed run directory typically contains:

| Path | Contents |
|---|---|
| `run.json` | Runner lifecycle, options, authenticated `patch_selection` / `observation_plan`, stage timings, and `verified` status. |
| `dataset/` | Immutable schema-3 dataset (`manifest.json`, frozen inputs/raw captures, optional static views). |
| `cache/evaluation-v3/` (or configured cache) | Private evaluation records and `states/` captures. `.brch` is raw; `.brch.zlib` is a single zlib stream for compressible captures up to 64 MiB. Both use SHA-256 of the raw BRCH bytes. Keep the recorded paths; do not rename or recompress files. |
| `result/` (or `--output` for direct CLIs) | Synthesis results. For `no-llm`, `identity.json`, `segments/*.jsonl` and `payloads/` form the append-only journal. `result_record` points to plain JSON; its selected `evaluation` is also plain JSON. Large private evaluations, checkpoints and captures may use `.json.zlib` or `.brch.zlib`; SHA-256 references bind **uncompressed** bytes. Preserve the full journal for resume. |
| `candidates/<round>/evaluation.json` | Exact completed evaluation used to adjudicate the proposal. A later confirmed trap can disqualify an incumbent; its separate `rejection.json` is bound by the round's `disqualification`, without rewriting the original evaluation. |
| `trials/<round>/` | Per-round LLM proposals and Pi session logs. |
| `session-feedback.md` | Optional tool-free post-run critique when `--session-feedback` is enabled (informational only; never alters the verdict). |

### Inspecting model sessions

Pi synthesis attempts automatically save private transcripts under `<run-directory>/trials/<round>/`:

| File | Contents |
|---|---|
| `turn-<attempt>.jsonl` | Host protocol log (prompts, tool calls/results, terminal status). |
| `turn-<attempt>.pi.jsonl` | Native Pi session log (messages, thinking, tool calls, SDK usage/errors). |
| `turn-<attempt>.errors/` | Lazily created raw HTTP error metadata (`events.jsonl`) and non-2xx response bodies (`request-<index>.body`). |
| `final.txt` | Final assistant text of the settled attempt. |

Export a native `.pi.jsonl` session to an interactive HTML transcript (requires Node >= 22.19 or `TAOSC_LLM_NODE`):

```sh
SESSION=/absolute/path/to/run/trials/1/turn-1.pi.jsonl
"${TAOSC_LLM_NODE:-node}" \
  utils/taosc-llm/thirdparty/pi/node_modules/@earendil-works/pi-coding-agent/dist/bundle/cli.js \
  --export "$SESSION" "$SESSION.html"
```

> **Privacy notice:** `turn-*.pi.jsonl` and `turn-*.errors/` are created with mode `0600`/`0700` and are **unredacted**—they may contain provider API keys or secrets echoed in errors. Keep raw logs and exported HTML private.

---

## Result collection

For the web dashboard, `taosc_llm.collect_results.collect_report(spec, cases=False)`
adds `target_normal` counts, saved ERM location/format, source dependencies and
optional lightweight `case_rows` to the Python result. Legacy score meanings remain
unchanged; saved GPE metadata uses the separate reporting fields below.
For all, system or function cases, **Target removed** divides `target_fixed` by
observed target baselines (`target_baselines - target_unobserved`, excluding
unobserved/unknown outcomes from the denominator). **Target →
normal** uses the same denominator but counts only normal candidate outcomes.
**Branch match** is the share of `branch_comparable` actual vectors with no
regression; equality does not imply normal termination or semantic equivalence.
**Known outcomes** is `candidate_known / candidate_total`: normal, target-crash
and other-crash outcomes count as known. Unknowns (e.g. timeouts) count only in
the denominator. This measures coverage, not success. Missing scores and zero
denominators show `N/A`.

`taosc-llm-collect-results` (`python -m taosc_llm.collect_results`) aggregates
saved runs without loading datasets, running targets, or needing credentials.
A selected proposal may differ from its retained evaluation in whitespace or
parentheses when both parse to the same canonical runtime descriptor. Collection
keeps the proposal spelling and validates available descriptor/family identities;
it never rewrites the evaluation bytes or checksum. Confirmed trap diagnostics
remain non-candidates, including when a later rejection invalidates an incumbent
before a provider failure or cancellation.

#### Saved GPE metadata (read-only)

The same collector accepts a coordinator directory containing
`gpe-subject-result-v1` `result.json`, or a standalone
`gpe-synthesis-publication-v1` `candidate.json`. Use `--run-directory DIR`
(alias `--run-dir`), or existing `--exp` / `--workdir` / `--run-prefix` numeric
run discovery, with optional `--mode gpe`. This only reads saved JSON: it does
not start or resume a campaign, load an evaluator, authenticate binaries, scan
a corpus, call a model or run native verification. Archived artifact paths and
hashes are reported without requiring the original files.

GPE rows retain `mode=gpe`, separate `workflow` / `format`, generation, context,
epoch, scope, candidate statement/ID, descriptor and origin identities. Full
output adds `gpe_summary`, budget, closure warm/gaps/exclusions, cleanup gaps and
elapsed time; structured table cells contain JSON. The saved GPE summary keeps
its own semantics: `repairs` requires a target-scoped normal outcome with known
hits and a firing, nontrapping selector; other crashes are not repairs.
`comparable` counts the GPE report's nonnull regression observations, not legacy
ERM branch-vector comparisons. Legacy predicate/target-baseline/branch metrics
stay unavailable rather than inventing compatible denominators or case rows.

An evaluated, reconciled subject must match its completed final epoch before its
embedded publication appears as `candidate_role=selected`. Partial or
unreconciled subjects retain an embedded old publication only as
`checkpoint_candidate_id`, `checkpoint_statement`, `checkpoint_epoch_id` and
`gpe_checkpoint_summary`, never as a selected winner. `result.json` takes
precedence over a stale standalone `candidate.json`. `no_candidate` is a valid
completed quality outcome; `infrastructure_error` remains a failed lifecycle.
Malformed identities, contradictory summaries, missing coverage and verification
claims become per-run collection errors without erasing other rows.

Current GPE formats remain **`verified=false`**, with independent
`verification_status=not_run`, `binradar_verification=not_run` and
`final_observed=false`. Even complete coverage or final-pool reconciliation is
saved synthesis metadata, **never BinRadar FINAL or independent verification**.
These reporting additions do not change campaign gates, defaults or execution.

Example:

```sh
# Single mutation results; bare selections without an attempt remain not_run
uv run --project utils/taosc-llm taosc-llm-collect-results \
  --exp benchmarks/loftix/exp.list --workdir workdir-patch --mode single --format tsv --output -

# Collect post-patch no-LLM cohort results to TSV
uv run --project utils/taosc-llm taosc-llm-collect-results \
  --exp benchmarks/loftix/exp.list \
  --workdir workdir-0.3.0-alpha.1-init-patch \
  --run-prefix post-patch-no-llm --mode no-llm \
  --format tsv --output /tmp/post-patch-no-llm.tsv

# Collect LLM results (compact columns)
uv run --project utils/taosc-llm taosc-llm-collect-results \
  --exp benchmarks/loftix/exp.list \
  --workdir workdir-0.3.0-alpha.1-init-patch \
  --run-prefix post-patch-llm --mode llm \
  --verbose compact --format csv --output /tmp/post-patch-llm.csv

# Collect specific saved directories directly (runner dirs, standalone outputs, or X-patch workdirs)
uv run --project utils/taosc-llm taosc-llm-collect-results \
  --run-dir PATH_A --run-dir PATH_B --format json --output -

# Read already-saved GPE result.json / candidate.json metadata only
uv run --project utils/taosc-llm taosc-llm-collect-results \
  --run-directory SAVED_GPE_DIRECTORY --mode gpe --format json --output -
```

- For `just post-patch paired`, use `--run-prefix post-patch-paired-no-llm --mode no-llm` and `--run-prefix post-patch-paired-llm --mode llm`. Match the same pair, not unrelated latest successes.
- `--mode` accepts `all`, `no-llm`, `llm`, `manual`, `single`, or read-only saved `gpe`. Single discovery defaults to prefix `post-patch-single`; pass the original `--run-prefix` to report other verification runners. Full output separates `verification_kind`, `mutation_coverage`, `mutation_reason`, `mutation_iteration`, committed/observed counts and normal branch differences from selector observations and `final_observed`. Compact output includes the BinRadar verdict, mutation coverage and reason.
- `--runs latest` (default) picks the highest numeric run (including failed runs); `--runs all` emits every run. Use `-n` to omit the subject column for side-by-side spreadsheet diffs.
- Compact output includes `observation_fallback`, the original `observation_analysis_status`, and literal `target_status`. `target_absent` means only that no target crash was observed in the known candidate outcomes: it is neither a repair/success verdict nor a failure because other crashes remain. Lifecycle, publication, unknown outcomes, other crashes and recorded verification remain separate fields in full output.
- Full log/JSON/CSV/TSV output also includes `observation_slots`, `observation_plan_source`, `observation_plan_reason`, `binradar_skipped_reason`, `checkpoint_predicate`, and `checkpoint_status`, copied from saved runner/synthesis metadata only. `checkpoint_predicate`/`checkpoint_status` surface an unpublished best evaluated checkpoint (for example after a first-round budget or provider failure) without promoting it into `predicate`, `publication_status`, or `final_admission`. `observation_fallback=true` records `observation_plan.k0_fallback=true` or the historical skip reason `observation-k0-fallback`; ordinary `no_additional_separating_slot` K=0 plans are not fallback. Explicit false or an ordinary admitted analysis status yields false; missing legacy evidence stays null (blank in CSV/TSV), not false. A selected Single's `not_applicable` / `selected-single` metadata is separate from fallback and does not invent observed target metrics.

---

## Packaging & Guix

Build the full local closure (checkout BinRadar 0.5.4 + `taosc-llm` 0.3.4 + Node + Pi SDK 1.4.0 + REA 6.8.0 + Ghidra 12.1):

```sh
guix build -f utils/taosc-llm/guix.scm
guix shell -f utils/taosc-llm/guix.scm -- \
  taosc-llm-fixture --directory /tmp/taosc-llm-guix-example
```

The local BinRadar recipe uses the checkout's Python package, including its
model-address helper, and installs the three native sources from
`resources/patches/` under `$out/share/binradar/`. No sibling utility checkout
is needed for that source input. The recipe uses Loftix's native packages
without changing the channel's pinned BinRadar package.

Installed console scripts in `taosc-llm` **0.3.4** (7 total):
`taosc-llm-run`, `taosc-llm-no-llm`, `taosc-llm`, `taosc-llm-setup`,
`taosc-llm-evaluate`, `taosc-llm-fixture`, and `taosc-llm-collect-results`
(collector stays read-only without native/Pi wrappers; `binradar-select-patch` is
installed and wrapped by BinRadar).
