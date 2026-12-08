# taosc-llm

Prepared-evidence ERM predicate synthesizer (`ERM generic` and `ERM CWE-805`)
built on top of **BinRadar >= 0.4.0**. It supports three synthesis modes on the
same cached runtime (`BRCH v3`):

- **`no-llm`** *(default)* — deterministic host-side search (no LLM, no REA/Ghidra required)
- **`llm`** — iterative refinement via an isolated Pi SDK 1.4.0 session with 7 restricted read/evaluate tools
- **`manual`** — evaluate and publish a user-supplied predicate directly

> **Boundaries:**
> - Single-first patch selection belongs to BinRadar (`binradar-select-patch`); `taosc-llm` consumes its authenticated `patch-selection.json` and has no legacy `taosc-llm-patch` shim.
> - ERM synthesis evaluation is rejection-only (`verified=false`), not proof of repair or BinRadar `FINAL`. (For an authenticated **Single** selection, `taosc-llm-run` bypasses synthesis and runs ordinary BinRadar setup/FINAL.)
> - Native execution runs under the caller's container permissions and limits—not a security sandbox.

---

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
- **Provider credentials**: create a private `provider.env` file and pass it explicitly via `--provider-env /abs/path/to/provider.env` (never discovered from `$HOME`). Optionally add `TAOSC_LLM_REASONING_EFFORT=high`. See [PROVIDER_AND_PI.md](../../agent-docs/taosc-llm/PROVIDER_AND_PI.md#explicit-configuration).
- **REA / Ghidra static views** (optional; `no-llm` skips REA automatically):
  ```sh
  guix build -f utils/taosc-llm/static-runtime.scm
  # Or keep a local profile:
  guix package --profile=utils/taosc-llm/.guix-rea \
    --install-from-file=utils/taosc-llm/static-runtime.scm
  ```
  Pass the resolved binary path via `--rea /path/to/rea` (avoid a `mise` shim; resolve with `(cd utils/taosc-llm && mise which rea)`).

### 3. Quick smoke test (harmless fixture)
```sh
uv run --project utils/taosc-llm taosc-llm-fixture \
  --directory /tmp/taosc-llm-example
```
Add `--rea /path/to/rea` to include static analysis, or `--provider-env /abs/provider.env --pi-sdk-root utils/taosc-llm/thirdparty/pi` for a real LLM smoke run.

---

## Experiment runner

`taosc-llm-run` (`python -m taosc_llm.runner`) is the main entry point for running
end-to-end synthesis experiments. Supported modes are `--mode no-llm` (default),
`--mode llm`, and `--mode manual`.

### Single-first selector

Start from a completed upstream init workdir (`X`) and original-only concrete
corpus (`X/out/br-gen-con`), then run BinRadar's independent selector to publish
a fresh `X-patch` workdir containing schema-4 `patch-selection.json`:

```sh
guix shell -L utils/loftix taosc -- \
  uv run --project . binradar-select-patch \
  --subject SUBJECT --workdir X --concrete-run X/out/br-gen-con --workers 4
```

When `taosc-llm-run` is pointed at `X-patch`:
- **Selected Single**: skips dataset/cache/synthesis and runs ordinary BinRadar setup + `FINAL` verification in fresh attempt-local scratch. Only a completed `FINAL` with full concrete and mutation verdicts sets `verified=true`.
- **Selected ERM**: automatically reuses the authenticated concrete corpus from `patch-selection.json` without mutating `X-patch`, and proceeds to observation import/planning, caching, and predicate synthesis.

Existing compatible schema-4 `workdir-0.3.0-alpha.1-init-patch` directories work unchanged. See [BinRadar's selector contract](../../agent-docs/BINRADAR.md#single-first-patch-selection).

### Extended observations after selection

For selected ERM subjects, generate an observation plan once and reuse it across
both `no-llm` and `llm` runs:

```sh
# 1. Generate observation-plan.json once (no provider, REA, or cache build needed)
uv run --project utils/taosc-llm taosc-llm-run \
  --workdir X-patch --stop-after observations --output X-patch/out/observations

plan=X-patch/out/observations/observation-analysis/observation-plan.json

# 2. Run no-LLM synthesis (automatically selects --search-policy stratified-v2)
uv run --project utils/taosc-llm taosc-llm-run \
  --workdir X-patch --observation-plan "$plan" --mode no-llm

# 3. Run LLM synthesis on the same plan
uv run --project utils/taosc-llm taosc-llm-run \
  --workdir X-patch --observation-plan "$plan" --mode llm \
  --provider-env /abs/path/to/provider.env \
  --pi-sdk-root utils/taosc-llm/thirdparty/pi --session-feedback
```

#### Loftix `just` recipes (single subject & cohort)
From a subject directory (`benchmarks/loftix/<project>/<cve>`):
```sh
w=workdir-0.3.0-alpha.1-init-patch
just post-patch plan "$w"        # calls binradar-plan-observations (via taosc-llm-run --stop-after observations)
just post-patch no-llm "$w"
just post-patch llm "$w"
```

From `benchmarks/loftix/` across `exp.list`:
```sh
w=workdir-0.3.0-alpha.1-init-patch
just post-patch-list "$w" exp.list
TAOSC_LLM_OBSERVATION_TIMEOUT=1800 just post-patch plan "$w" exp.list 4
just post-patch no-llm "$w" exp.list 4
just post-patch llm "$w" exp.list 2
```

- Pass `--plan-observations` to run planning and synthesis in one invocation.
- Use `--observation-timeout SECONDS` (default `1800`, max `3600`) for the total planner wall budget; pass `--observation-fault-reference HEX_PC` only when the native tracer fault PC is independently known to differ from QASAN's `selection.target.fault_addr`.
- Only plans with `analysis_status` of `ok` or `no_additional_separating_slot` (K=0) activate; diagnostic-only failures never silently downgrade.
- See [batch recipes and retained logs](../../agent-docs/info/EXPERIMENT_SCRIPTS.md#continue-from-binradar-select-patch).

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
| `--mode` | `no-llm` (default), `llm`, or `manual`. |
| `--subject` / `--workdir` | `--subject` defaults to cwd; `--workdir` defaults to `workdir-0.1.24` relative to subject. |
| `--output` / `--run-prefix` | Without `--output`, allocates `<workdir>/out/<prefix>-00000` (`taosc-llm-no-llm-out` for `no-llm`, `taosc-llm-out` otherwise). |
| `--stop-after` | `observations`, `generation`, `dataset`, `warm`, or `synthesis` (default). |
| `--generation-timeout` | Per-phase generation cap in seconds (`7200`; `0` disables). |
| `--stage-timeout` | Optional wall cap for planning/setup/dataset/warm/synthesis (`0` disabled). |
| `--workers` | Parallel concrete evaluation workers (`1..32`, default `4`). |
| `--search-policy` | `balanced` (default) or `stratified-v2` (default when observation slots are enabled), plus `baseline`, `boundaries`, `refine`, `composed`, `adaptive`. |
| `--max-rounds` / `--session-feedback` | LLM refinement rounds (`1..16`, default `4`) and optional tool-free post-run review (`session-feedback.md`). |

---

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
- **Selection objective** (shared with `llm` mode): reject candidates with known predicate traps before ranking, then minimize designated target crashes on shared known outcomes, then minimize authenticated branch regressions on shared comparable vectors (ties retain the incumbent).

---

## Standalone Dataset, Evaluation & Manual/LLM CLIs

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
  - `ERM CWE-805`: closed pointer/size safe-clamp grammar over captured stack/observation slots.

### Results and artifacts

A completed run directory typically contains:

| Path | Contents |
|---|---|
| `run.json` | Runner lifecycle, options, authenticated `patch_selection` / `observation_plan`, stage timings, and `verified` status. |
| `dataset/` | Immutable schema-3 dataset (`manifest.json`, frozen inputs/captures, optional static views). |
| `synthesis/` (or `--output` for direct CLIs) | Published `result.json` (terminal status, selected predicate, paired comparison, objective/diagnostics), `candidate.json`, and `search-journal.jsonl` (`no-llm`). |
| `trials/<round>/` | Per-round LLM proposals, evaluations, and Pi session logs. |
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

`taosc-llm-collect-results` (`python -m taosc_llm.collect_results`) aggregates
saved runs without loading datasets, running targets, or needing credentials:

```sh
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
```

- `--mode` accepts `all`, `no-llm`, `llm`, `manual`, or `single` (reports selected Single workdirs and their verification runners separately from ERM synthesis).
- `--runs latest` (default) picks the highest numeric run (including failed runs); `--runs all` emits every run. Use `-n` to omit the subject column for side-by-side spreadsheet diffs.

---

## Packaging & Guix

Build the full local closure (checkout BinRadar 0.4.0 + `taosc-llm` 0.2.0 + Node + Pi SDK 1.4.0 + REA 6.8.0 + Ghidra 12.1):

```sh
guix build -L utils/loftix -f utils/taosc-llm/guix.scm
guix shell -L utils/loftix -f utils/taosc-llm/guix.scm -- \
  taosc-llm-fixture --directory /tmp/taosc-llm-guix-example
```

Installed console scripts in `taosc-llm` **0.2.0** (7 total):
`taosc-llm-run`, `taosc-llm-no-llm`, `taosc-llm`, `taosc-llm-setup`,
`taosc-llm-evaluate`, `taosc-llm-fixture`, and `taosc-llm-collect-results`
(collector stays read-only without native/Pi wrappers; `binradar-select-patch` is
installed and wrapped by BinRadar).

---

## Detailed References

- [Maintained boundaries & contracts](../../agent-docs/taosc-llm/README.md)
- [Trust, execution & isolation boundaries](../../agent-docs/taosc-llm/TOOLS_AND_TRUST.md)
- [Provider configuration, Pi SDK & raw error privacy](../../agent-docs/taosc-llm/PROVIDER_AND_PI.md)
- [Prompts, evidence projection & objective](../../agent-docs/taosc-llm/PROMPTS_AND_EVIDENCE.md)
- [Implementation plan & packaging notes](../../agent-docs/taosc-llm/IMPLEMENTATION_PLAN.md)
- [BinRadar Single-first selector contract](../../agent-docs/BINRADAR.md#single-first-patch-selection)
- [Loftix cohort recipes](../../agent-docs/info/EXPERIMENT_SCRIPTS.md#continue-from-binradar-select-patch)
