# taosc-llm

Prepare immutable BinRadar evidence, evaluate an ERM predicate, and publish a manual
or isolated Pi-driven predicate on the same cached runtime. Predicate synthesis supports
`ERM generic` and `ERM CWE-805`. The separate `taosc-llm-patch` selector prefers
validated fixed Single artifacts, falling back to selected ERM metadata. Existing
`taosc-fix` and `taosc-refine` orchestration is unchanged. Predicate evaluation is
rejection-only, not final BinRadar verification or proof of repair; the runner's
selected-Single path separately invokes ordinary BinRadar verification.

## Setup: import explicit producer runs

```sh
uv run --project utils/taosc-llm taosc-llm-setup \
  --config /path/to/config.env --workdir /path/to/prepared-workdir \
  --concrete-run /path/to/concrete-run \
  --output /path/to/new-dataset --rea /path/to/rea
```

Optionally add `--binradar-run /path/to/binradar-run` for committed patch-zero
mutation evidence from a `--generate-binradar` run. Setup does not call an LLM
or generate fresh mutation tests.
`--analysis-provider` defaults to `ghidra`; REA/Ghidra are local static analysis
backends, not model-accessible services. Setup keeps one private REA stdio session
for the binary, rather than importing it for every view. It resolves both selected
addresses to actual Ghidra function bodies (including stripped binaries). If they
share a function, function/instruction/decompilation work is reused; exact-address
references remain separate. A destination is a selected repair entry point, not
an assertion that its function is a safe error handler.

`--analysis-timeout SECONDS` controls initial Ghidra import/analysis (default
**900**). `--analysis-query-timeout SECONDS` controls each subsequent query
(default **120**). Both accept positive whole seconds, at most 2147483. The first
native query gets both budgets because opening REA does not necessarily start
Ghidra. Native decompilation gets 75% of the query budget (at least one second),
leaving time to return its unavailable-facet diagnostics. For larger subjects:

```sh
# Add to the setup command; these are not provider/LLM timeouts.
--analysis-timeout 1800 --analysis-query-timeout 240
```

Instructions and address references are frozen before the function dossier;
pseudocode is extracted from that same dossier without a second decompile.
Timeout cancellation retires the session, awaits REA's detached-backend cleanup,
and leaves completed views intact; it does not repeat cold startup for each
missing view. Model context lists each canonical procedure once, binds patch and
destination as site roles, and supplies bounded instruction windows and exact-site
references. Available facets survive unrelated partial dossier relationships;
limitations remain explicit. Decompilation pages contain actual pseudocode (up to
120 lines/8192 UTF-8 bytes), never the raw dossier. `prepared`
means dataset publication, not that all static views succeeded. Inspect
`manifest.json`'s `analysis` entries before relying on that context.

Required workdir inputs:

```text
<BINARY>.orig                  little-endian x86-64 ELF
<BINARY>.brcached               existing cached-state executable
<BINARY>.brcached.json          its E9 command stream
<BINARY>.brcached.e9map.json     exact artifact/original-bound instruction map
brpatches.json
patch-format                   exactly ERM generic or ERM CWE-805
patch-location                 one nonzero hexadecimal ELF virtual address
patch-destination              one selected hexadecimal ELF virtual address, or 0 for exit(128)
generate-concrete.env
```

`config.env` is loaded as data, not executed. It must supply `BINARY` and an
invocation/POC consistent with generation metadata; the POC must resolve locally.
Address files accept an optional `0x` prefix. The location and every nonzero
destination must identify executable, file-backed original ELF ranges. Destination
`0` is Taosc's `exit(128)` action, not a jump to null: only a firing repair branch
terminates; neutral/non-firing/trapping branches retain original flow. Setup skips
REA lookup for this action and explicitly describes termination in model context.
The caller owns instruction boundaries and nonzero handler/frame compatibility.
CWE-805 additionally requires complete allocator traces under `trace/` and
`stack-size`. Mutation import also requires
`generate-binradar.env` and artifact-bound capture context plus committed evidence.

The concrete run supplies `minimizer.sbsv` original-only baseline v1 observations
and matching hashed inputs under `minimized/`; incomplete or replaced producer
rows are not admitted. Optional `probe-results.sbsv` supplies original reference
observations. Do not invent runtime states or substitute caller-written evidence
JSON. See the [evidence contract](../../agent-docs/taosc-llm/PROMPTS_AND_EVIDENCE.md)
for capture identities and the system/function domain distinction.

Setup publishes a schema-3 dataset containing `manifest.json`, `cases.jsonl`,
frozen workdir artifacts, input bytes, source records and static analysis. A new
explicit output directory is required; existing revisions are not overwritten.
Without `--output`, revisions live under `workdir/taosc-llm-datasets/<dataset-id>`.
Later commands accept either the dataset directory or its `manifest.json`.

## Evaluate, warm, and offline operation

```sh
uv run --project utils/taosc-llm taosc-llm-evaluate \
  --dataset /path/to/new-dataset --warm --workers 4
uv run --project utils/taosc-llm taosc-llm-evaluate \
  --dataset /path/to/new-dataset --predicate 'rax <= 0' --workers 4
uv run --project utils/taosc-llm taosc-llm-evaluate \
  --dataset /path/to/new-dataset --predicate 'rax <= 0' --offline
```

`--warm` collects neutral `p0` concrete observations, including empty-manifest
cases; it does not test a repair. It cannot be combined with `--offline` or
`--case`. For predicate evaluation, repeat `--case system:ID` or
`--case function:ID` to select prepared cases. `--cache-dir` selects private
host-owned cache storage; the default is `~/.cache/taosc-llm`. A relative cache
directory is resolved before each worker starts, because native work runs with
private scratch as its cwd. Producer files are never modified.

Reuse requires a complete, identity-bound capture, a valid evaluator mirror of
its recorded descriptor, and an **equal full ordered branch vector** for the
candidate. Missing, incomplete, mismatched or divergent concrete captures trigger
candidate execution unless `--offline` is set. Each host worker owns copied
artifacts, input, environment, cwd and runner. Offline missing/divergent evidence
is `unavailable`, not an inferred successful execution.

### Live function evaluation (trusted-host replay bridge)

Function (`--binradar-run`) cases are **offline by default**. An explicit
trusted-host option evaluates them against the dataset's own resident
`--generate-binradar --replay-server` snapshot:

```sh
uv run --project utils/taosc-llm taosc-llm-evaluate \
  --dataset /path/to/new-dataset --predicate 'rax <= 0' \
  --replay-socket workdir/out/br-gen-bin/replay.sock \
  --cache-dir workdir/out/taosc-llm-cache --workers 4
uv run --project utils/taosc-llm taosc-llm \
  --dataset /path/to/new-dataset --provider-env /abs/provider.env \
  --output /path/to/model-result --execution-workers 4 \
  --replay-socket workdir/out/br-gen-bin/replay.sock \
  --cache-dir workdir/out/taosc-llm-cache
```

- The socket must identify the dataset's own `--binradar-run` endpoint. Canonical
  paths are compared for identity. BinRadar publishes `<run>/replay.sock` as a
  symlink to its short private `/tmp` socket; the common client transport resolves
  that link before every connection. A missing or dangling endpoint remains
  unavailable, not ready. Pass the public path even when it exceeds 107 bytes;
  do not pass it directly to a raw `socket.connect()` without resolving it.
- The service must report `ready` or `evaluating`. Its `retained_mutations` and
  returned IDs must match the frozen **useful subset**: normal observations or
  authenticated target crashes, certified timeout-free by canonical v4 iteration
  flag `TIMEOUT_EXCLUDED`. Deadline-killed attempts are excluded even when crash
  provenance was salvaged. Unflagged old mutation runs/prepared function datasets
  require regeneration; never retrofit flags or reuse their candidate caches.
  System-only datasets are unaffected. Other committed crashes remain offline
  evidence; they are not missing native plans. Offline divergence remains
  unavailable. Synthesis checks replay binding before original execution or any
  provider request.
- Concrete `system:*` cases keep their existing capture/cache/worker path and
  never use the mutation snapshot.
- The model never sees the socket, and no tool schema accepts a path, endpoint or
  execution switch. `test_candidate` gains live function cases only because the
  host configured the bridge; `evaluate_predicate` stays offline. The Python
  API's `execute=False` also prohibits all socket access, even with a configured
  endpoint; the CLI rejects `--offline` combined with `--replay-socket`.
- Per-case target-oracle diagnostics keep the existing vocabulary: `target-crash` (the artifact's
  committed attempt-1 oracle) is `reject_same_crash`; `normal` and `other-crash`
  are `not_rejected`; cancellation and incomplete observation are `unavailable`.
  Authenticated `unavailable/predicate-trap` becomes `reject_predicate_trap` in
  the host evaluator and blocks final admission, without a reusable capture.
  Native `ignored` is reserved for unsupported-external-state and child timeout:
  host evidence stays unavailable with `ignored:true` and the original reason,
  excluded from scores without claiming repair. Terminal replay counts separate
  `ignored` from `unavailable`; either means partial coverage. Python and tracer
  require resident protocol `0x41464C09` together; old resident peers are rejected (ordinary v5 is unchanged).
  Nonretained function cases remain offline even with a live bridge, so offline
  branch-divergence remains possible. Every result keeps
  `verified=false`; nothing is FINAL verification.
- `busy` is retried within a bounded admission window so a debugging CLI
  evaluation can finish first. Any other protocol error aborts the batch.

Debug the wire directly, without building a candidate:

```sh
uv run --project utils/taosc-llm python -m taosc_llm.replay status   --socket <run>/replay.sock
uv run --project utils/taosc-llm python -m taosc_llm.replay wait     --socket <run>/replay.sock --pid <launcher-pid> --timeout 7200
uv run --project utils/taosc-llm python -m taosc_llm.replay evaluate --dataset <dataset> --predicate 'rax <= 0'
uv run --project utils/taosc-llm python -m taosc_llm.replay shutdown --socket <run>/replay.sock
```

`wait --timeout 0` waits indefinitely, but a dead launcher or stopping server
still fails. A positive timeout bounds the entire wait, including status calls.

The server's own acceptance boundaries (fresh-target/multiwrite replay, large
capture sets, measured cost) are unchanged; see the
[replay plan](../../agent-docs/memo/BINRADAR_REPLAY_SERVER_PLAN.md).

Concrete workers are bounded to 1–32 (`--workers` here, `--execution-workers` in
synthesis). They do not limit LLM concurrency; external orchestration owns any
account-wide provider limits.
A supplied PIE `.brcached` still reports nonneutral descriptor execution as
`unavailable`, including destination `0`. Zero needs no jump relocation, but
QASAN patch-hit tracking and E9/oracle address normalization also need consistent
load-bias support. Do not bypass this existing observation-capability boundary
or weaken capture checks. Native fixed/selectable PIE builds support zero termination.

Previously compiled zero-destination artifacts silently continued on branch 1;
they must be rebuilt with the updated shared runtime. `taosc-llm-run` rebuilds
`.brcached` when no `--binradar-run` is supplied, including when `--concrete-run`
is reused. Explicit datasets/mutation runs are immutable and are not silently
rebuilt: regenerate the cached artifact and its bound mutation evidence before
preparing a fresh dataset. Do not combine new binaries with old artifact-bound
captures or modify a workdir in use by another run.

A harmless non-PIE original→dataset→manual-CLI smoke with real QASAN/REA/E9
completed with CLI exit 0 and three known normal candidate outcomes. The built
fixed binary exited 128 for negative/zero inputs and retained exit 17 for the
normal input; selectable ID 0 preserved the original abort and ID 1 terminated
only when the predicate fired. This is runtime proof, not benchmark repair or
FINAL verification. Collector tests passed 32 cases; the final execution/capability
and fresh-build-worker check passed 19. Native E9 tests also covered generic and
CWE-805 fixed/selectable/cached zero termination, neutral and arithmetic-trap
behavior, and logging/capture before exit, with PIE and non-PIE artifacts.

## Non-LLM branch-selection synthesis

The no-LLM runner prepares static views with `--analysis-provider none`: it never
discovers, installs or starts REA, even if `--rea`/`TAOSC_LLM_REA` is supplied.
Direct `taosc-llm-setup` accepts the same opt-out; views are explicitly unavailable,
not fabricated. Manual/LLM preparation keeps its Ghidra path, and existing
datasets remain unchanged.

```sh
uv run --project utils/taosc-llm taosc-llm-no-llm \
  --dataset DATASET --output NEW_RESULT --execution-workers 4
# Optional existing, dataset-bound mutation server:
uv run --project utils/taosc-llm taosc-llm-no-llm \
  --dataset DATASET --output NEW_RESULT --replay-socket RUN/replay.sock
# Repeat the original limits/execution policy when resuming:
uv run --project utils/taosc-llm taosc-llm-no-llm \
  --dataset DATASET --output EXISTING_RESULT --execution-workers 4 --resume
```

`python -m taosc_llm.no_llm` is equivalent. This host-only path imports no
provider, model context or Pi loop; it accepts no provider/model/session-review
options. It consumes the same prepared dataset, canonical family parser,
full-vector evaluator, optional explicit replay bridge and cached-predicate publisher.
It neither prepares a dataset nor invokes REA, starts a replay server or runs
BinRadar FINAL. The wheel/Guix closure still includes the existing Pi tools.
The reusable library entry is `taosc_llm.no_llm.run.synthesize(dataset,
output=..., limits=SearchLimits(...), execution_workers=..., cache_dir=...,
replay_socket=..., resume=...)`; `SearchEngine` accepts the host execution backend,
not CLI arguments or a model session.

Final selection shares LLM mode's **target-first, branch-second objective**
and `collection_metrics.compare_selection`, over the full evaluated dataset.
Compare target counts only on shared known outcomes, then branch differences on
shared authenticated comparable vectors; ties retain the incumbent. There is no
all-normal-evidence veto or expression-cost tiebreak. Unsupported external state
and timeout are skipped, never successful repairs. Normal→other-crash uses the
same whole ordered vector comparison as normal→normal: different is a regression,
equal is diagnostic, unavailable is neither.

Search-internal clause coverage remains stricter than the final observed objective:
a target case is covered only with a compatible target-crashing neutral control,
an actual normal candidate outcome and a complete vector with repair selected.
Other-location crashes, traps, unknown/missing observations and normal-without-repair
supply no ownership proof. Original/neutral outcome or reachability
disagreement remains a baseline gap, not an excluded target. A POC absent from
the producer inventory receives separate original and neutral observations.
Known baseline no-hit cases are excluded; missing captures are never zero hits.
Concrete and mutation domains retain their distinct oracles and counts.

Search uses ordered generic repair DNF; CWE-805 uses its ordered dual safe CNF
against one same clamp. No new runtime grammar or independently reduced clamp
OR is introduced. Bounded atom/beam exploration shortlists candidates using
captured values; only actual execution or equal complete-vector reuse establishes
coverage. Each branch considers all unresolved targets: an unavailable anchor
cannot veto another case’s actual repair. A bounded, deterministic frontier gives
work to high-coverage, low-regression and different case-membership alternatives.
Early clause acceptance preserves alternative draft continuations, so a locally
stuck or full-repair decomposition is not the only path. Identical prediction
states preserve caches; only genuine new evidence reopens exhausted work.
Each branch keeps immutable clause-introduction owners, prefix evaluations and
decisive-hit witnesses. Refinement preserves both local obligations without later
clauses and that branch’s global owners; selecting a different branch never
transfers ownership. Losing evidence alone cannot improve final selection, but
unrelated gaps cannot veto a supported improvement.

All modes share `candidate_admission`: a known predicate trap anywhere in the
full evaluation (system, function or original POC, including mixed `[1,2]` hits)
rejects final selection before target/branch ranking. `admission` reports
`eligible|rejected-predicate-trap|not_evaluated` and trap case IDs/counts. Eligibility
means no known trap, not totality or repair proof. Trap-capable atoms/drafts remain
available for ordered short-circuit composition; re-evaluate the complete guarded
expression. Unknown/timeout/unsupported evidence is not itself a trap. An offline
trap can reject only on the matching representative prefix, before or at first
divergence; later reference-state predictions cannot establish reachable traps.

An independent best-result archive uses the common final comparator, without
requiring clause owners. The first eligible actually evaluated nonneutral program can be
selected, including a generic constant-1 seed with no owners; no candidate is
invented for an unsupported grammar. The archive persists its exact program,
expression and evaluation separately from working-branch metadata. Normal/budget
termination reauthenticates that evidence without new execution or overwriting the
working frontier; ownership proofs remain required only for branch commits. Artifact
publication binds that selected predicate to the evaluated cached artifact, not a newly linked binary.
Cancellation never promotes a draft.

| Search option | Finite default | Bound |
|---|---:|---|
| `--timeout` | 10800 seconds | Positive finite admission budget |
| `--max-evaluations` | 512 | Positive; includes baseline admission |
| `--max-atoms` | 1024 | 1–65536 |
| `--beam-width` | 12 | 1–256 |
| `--max-clauses` | 12 | 1–128 |
| `--max-factors` | 6 | 1–128 |
| `--operand-depth` | 2 | 1–4; generic leaves have depth 1 |
| `--search-policy` | `balanced` | `baseline`, `boundaries`, `refine`, `balanced`, `composed`, `adaptive`, `stratified-v2` |

Both the direct CLI and experiment runner accept `--search-policy`; the library
uses `SearchLimits(search_policy=...)`. The policy is part of the saved limits
and resume identity. Use separate runner `--run-prefix` values for comparisons,
not a changed policy on an existing journal. `baseline` retains ordinary bounded
enumeration; `boundaries` adds case-derived generic thresholds; `refine` reserves
early refinement opportunities; `balanced` combines those two. `composed` also
shortlists bounded multi-factor continuations; `adaptive` additionally guides
proposals using actually evaluated improvements. `stratified-v2` uses bound
slots, case-weighted cuts and per-hit behavior compression on generic ERM,
plus residual-local proposals; CWE uses guarded closed same-clamp leaves.
K=0 follows `balanced`. [Policy and limits](../../agent-docs/memo/extended-observation/3_ATOM_POOL_SCALING.md).
All policies use the same
parser, family semantics, owner proofs, trap admission and final comparator.

Canonical source/descriptor/depth and stack bounds override search bounds.
There is no target-execution count limit or corpus-size reservation. Target work
is bounded by the persistent search timeout and existing native per-child caps.
The evaluation-count cap still charges baseline/candidate operations before
admission and persists across interruption. In-flight evaluation drains under
existing per-execution limits. Finalization is separate from search admission,
remains cancellable under host wall deadlines, and may finish after the search deadline;
it does not reset spent search time. A time/evaluation-budget stop selects the
already evaluated best-result archive after reauthenticating its exact program
and evaluation; it does not commit a working draft or admit new evaluation.
Cancellation never promotes a draft; positive branch regressions remain visible. Search stop reasons
distinguish goals, budgets, bounded exhaustion,
interruption and evidence gaps; no global optimum or out-of-corpus repair is
claimed. `coverage` retains the admitted search population's evidence-completeness
diagnostic, not all-target repair or full-dataset completeness. Read the full-dataset
known/unknown and comparable denominators from the shared `objective`.

The output is a private, single-writer schema-1 session: immutable `identity.json`,
`segments/*.jsonl`, content-addressed `payloads/` and private `cache/`. The published
candidate references the frozen dataset artifact; there is no rebuilt candidate directory. Stdout is one JSON result; diagnostics go to stderr.
`result_record` names the immutable summary payload; journal events are the source
of truth. Resume never overwrites old segments/payloads or interprets manual/Pi
`run.json`. Checksums, chains and transitive evidence references are checked;
a torn final record remains on disk, while complete corruption is fatal.
Directory/file locks, restrictive permissions, symlink rejection and fsync ordering
protect publication. The best-result archive, active and pending branches,
scheduling order, capture revision, atom order, owner proofs and spent budgets
are restored. Different dataset/artifact/oracle,
implementation, limits, workers or replay policy refuses resume. Identity also
includes `final_admission_policy=reject-known-predicate-traps-v1`; pre-policy
checkpoints require a fresh output. Saved evaluations are rechecked for trap
admission before restoring final selection or reusing a publication. SIGINT/TERM
stop admission and drain registered children. SIGKILL cannot report its stop time:
the interval since the last durable budget timestamp, including downtime, is
conservatively charged; cleanly closed sessions do not charge downtime.
The removed `--max-executions` option is rejected by both entrypoints, not silently
ignored. Older count-reservation sessions are not migrated: implementation and
limit identity changes require a fresh output, though immutable datasets and
completed producers can still be reused.

A missing old replay server allows offline/concrete continuation; an endpoint
replacement cannot rebind old mutation IDs. BRCH is not a process checkpoint.
A completed `publication` event stores the selected predicate binding to the exact
frozen `.brcached` path/hash and its explicit activation. Resume reauthenticates
the dataset, runtime bytes, descriptor, activation and complete evaluation;
publication schema 2 binds its canonical SHA-256. Both publication APIs require
`evaluation=` with all dataset cases and the applicable original POC, matching
candidate descriptors and eligible admission. They do not rebuild or compare
different executable layouts. `publication_status=published` means the
binding is durable, not that targets or regressions are absent. Mutation evidence
remains bound to its original cached artifact and replay limitations. Every result
retains `verified=false` and `binradar_verification=not_run`. Older search sessions
fail the changed implementation identity; start a fresh result directory.

Exit status: **0** for every completed search outcome, including remaining
crashes/regressions, no candidate, exhausted budget/grammar and partial evidence; **130** interrupted; **1** input/storage/engine/publication failure.
Invalid CLI usage remains nonzero. `objective` is the same collector projection
used by LLM mode; `score` also retains search coverage/ownership diagnostics.
Judge observed results from `objective`, `score`, `termination`,
`coverage`, `publication_status` and the artifacts, never process exit alone.
Acceptance and remaining representative-corpus/live-replay gates are recorded in
the [implementation record](../../agent-docs/taosc-llm/memo/patch-synthesizer/README.md).

## Manual and Pi synthesis

```sh
uv run --project utils/taosc-llm taosc-llm \
  --dataset /path/to/new-dataset --predicate 'rax <= 0' \
  --output /path/to/manual-result --execution-workers 4
uv run --project utils/taosc-llm taosc-llm \
  --dataset /path/to/new-dataset --provider-env /absolute/path/to/provider.env \
  --pi-sdk-root utils/taosc-llm/thirdparty/pi \
  --output /path/to/model-result --execution-workers 4 --max-rounds 4
```

`python -m taosc_llm` is the synthesis CLI. Manual mode loads no provider and
makes no model request; it uses the same direct native execution and
candidate-owned outputs as model mode. Execution/evidence controls remain the
same in both modes; outer deployment isolation is the caller's responsibility.
Both paths publish and evaluate the family-specific candidate on the frozen `.brcached`. Generic predicates
are signed-i64 register expressions: **nonzero means jump to the selected repair
destination**. The family parser lowers the safe condition `(expression) == 0` through
BinRadar's parser, never interpolating model text as C. CWE-805 instead accepts
the closed pointer/size safe-clamp grammar; it is not generic C or an arbitrary
memory-expression interface. Both families support parentheses and logical
`&&`/`||`, with `&&` binding tighter and left-to-right short circuit. Generic
logical results are exactly 0/1; bitwise `&`/`|` remain eager. For example,
`rax != 0 && 10 / rax > 1` skips division at zero. Visited arithmetic traps stay
branch 2, never repair success.

CWE atoms compose against one **same allocation clamp** before existential
reduction, in raw clamp order 255→0. All leaves, including skipped ones, must fit
the captured stack. Source is bounded to 4096 UTF-8 bytes; the final lowered
descriptor to 4095 bytes and depth 256. Inspect the dataset's family grammar.
Rebuild all components and regenerate workdirs/datasets together; no additional
language version, capability metadata or compatibility check is used.

Pi SDK 1.4.0 receives exactly seven restricted host tools:
`get_patch_context`, `get_function_analysis`, `list_cases`, `get_case`,
`evaluate_predicate`, `test_candidate`, and `get_candidate_result`.
`evaluate_predicate` is offline; `test_candidate` requests bounded host-controlled
evaluation of concrete cases and, when the trusted host configured a replay
bridge, of loaded function cases as well. No shell, arbitrary file access, debugger, built-in tools,
extensions, MCP, REA invocation or subagents are exposed. REA views were frozen at
setup. Inline context satisfies context availability; `get_patch_context` is optional.
Initial context includes the original POC's sanitized invocation, input size,
observed outcome and neutral patch-site register example. Before the first provider
prompt, the host reuses authenticated evidence or actually collects missing original
and neutral observations. A POC absent from prepared cases is still included in
candidate evaluation. No values are invented; neutral registers are labeled separately
from the original artifact. Saved QASAN diagnostics are summarized inline; deeper
frames/allocation/free histories require bounded `get_patch_context(view="poc_log")`
pages. Neither saved-log addresses nor site values replace the configured target
oracle. See [POC evidence](../../agent-docs/taosc-llm/PROMPTS_AND_EVIDENCE.md#original-poc-diagnostic-summary).
Candidate proposals require evaluation of the exact expression. The shared
`admission` hard gate rejects known predicate traps before objective ranking;
`predicate_traps` provides a count and at most three counterexamples. A guarded
composition is evaluated as a new complete expression, not rejected merely
because one of its parts previously trapped. Context and
`list_cases` show at most three crash/three normal examples. Feedback's authoritative
`objective` reports observed designated-target crashes first, then authenticated
normal-control→normal/other-crash complete-vector branch regressions, with
system/function denominators. Equal-vector normal→other-crash is diagnostic only;
different vectors count as regression errors. Private `cases[].report.diagnostic`
and warnings preserve equal/different/unavailable comparisons for later analysis.
Other crashes without a branch regression, observation/control gaps and legacy
strict quality are separate `diagnostics`, never additional rejection criteria or
selection tiebreakers. Target→other crash
removes the designated target; it is not evidence of general functional correctness.
Failure groups have counts and at most three examples; optional scoped filters
retrieve more. Hashes and private paths stay host-only. Static `function` views
default to available facets; select a facet/address for local CFG/value-flow evidence.

Provider refinement (`--max-rounds` 1–16, default 4) parses, evaluates, applies
shared admission, then selects an incumbent. Only the terminal eligible incumbent
is published; round proposals/evaluations are diagnostic, never published
candidates. A trap cannot displace an eligible incumbent or trigger the observed
minimum. All evaluated proposals rejected by admission yield `status=no_candidate`;
manual trap rejection yields `status=reject_predicate_trap`. Both retain diagnostics
without `candidate` or `publication_status=published`, and exit 0. Manual mode
rejects LLM-only options.
Incumbent selection compares target-crash counts on case IDs whose outcomes are
known in **both** evaluations. A strict target improvement takes precedence over
branch differences. Otherwise it compares branch-regression counts on case IDs
with authenticated comparable vectors in **both** evaluations. Ties retain the
incumbent. Losing observations alone cannot improve either score; unrelated gaps
do not veto a demonstrated improvement. Previously repaired/normal case sets are
not independent preservation gates. `selection.comparison` records the paired
denominators and counts; raw totals remain in `objective`. Domain-specific target
identities are unchanged. `selected_round` binds the retained proposal/candidate/evaluation.

The observed lower bound—at least one known outcome, zero observed target crashes
and zero observed branch regressions—ends refinement with
`termination=observed_objective_minimum`. Empty/all-unknown populations cannot
meet it. Gaps and other crashes remain diagnostic even at this stopping point;
this is not a universal repair/equivalence claim, and `verified` remains false.
Each new round receives the full prior proposal, rationale/assumptions, observed
objective, bounded feedback, incumbent and remaining budget. Two consecutive
evaluated rounds with the same canonical predicate and unchanged objective and
selection case sets end with `termination=repeated_result`; matching counts alone
do not suffice. Otherwise refinement ends at `termination=round_limit`. Both retain
the incumbent and report residuals normally; branch regressions are not process errors.
Without an evaluated candidate a valid abstention stops without a candidate;
a later abstention retains an already evaluated incumbent. Invalid model
proposals can receive bounded corrective feedback, but an unrecovered final
parse error with no incumbent remains an error. Publication/storage/integrity and
provider failures propagate; they are not `refinement_exhausted` outcomes.
No final BinRadar verification is run.

Validation: 618 focused synthesis, feedback/context, metrics/collection, evidence,
runner and no-LLM tests passed. Read-only re-selection of saved
`libming/CVE-2018-8806` run `taosc-llm-out-00003` retained round 1 (`rdx >= 4`),
not historical round 4: round 2 had four authenticated branch regressions versus
zero, and rounds 3/4 did not improve the objective. No provider/target execution
was repeated. API and actual direct/runner CLI parsers confirmed the new no-LLM
budgets and explicit overrides; parsing stopped before dataset access/search.
All 111 local documentation targets/anchors across the six changed documents resolved.

Provider routing, credential-file syntax, isolated SDK setup, per-operation
bounds and externally managed scheduling are specified in
[PROVIDER_AND_PI.md](../../agent-docs/taosc-llm/PROVIDER_AND_PI.md).
There is no global provider lock, call counter or recovery command. Separate CLI
invocations may run concurrently; each invocation still processes one context
sequentially. Remove obsolete `TAOSC_LLM_MAX_IN_FLIGHT`/`TAOSC_LLM_WORKERS` fields
from provider files. Provider `--max-in-flight`/`--workers` are also removed;
evaluator `--workers` and synthesis `--execution-workers` remain supported.
Use an explicit provider file; no home credentials, ambient provider defaults or
fallback models are discovered. To request reasoning effort, add
`TAOSC_LLM_REASONING_EFFORT=high` to that file. Exact accepted values and the
omitted/default behavior are in the [provider configuration contract](../../agent-docs/taosc-llm/PROVIDER_AND_PI.md#explicit-configuration);
this is not a CLI option or an ambient environment override. Guix supplies its
SDK root automatically.

### Evaluate the original session after its result

Add `--session-feedback` to LLM synthesis (or `taosc-llm-run --mode llm`):

```sh
uv run --project utils/taosc-llm taosc-llm \
  --dataset /path/to/new-dataset --provider-env /absolute/path/to/provider.env \
  --pi-sdk-root utils/taosc-llm/thirdparty/pi \
  --output /path/to/model-result --session-feedback
```

After the final host result is persisted, the **same live Pi SDK session** receives
that result and a tool-free review request. It evaluates its prompts, tool calls,
evidence interpretation and workflow; it cannot change the candidate or host verdict.
The final run directory contains private `session-feedback.md`, with separate
status/usage/request/settlement metadata in `run.json.session_feedback`. Review gets
one model response, at most `min(TAOSC_LLM_MAX_TOKENS, 4096)` output tokens,
and a fresh configured timeout, not another synthesis loop. The request asks for
at most 600 words/eight bullets and reviews the retained candidate, not an
unselected last attempt. Failure is recorded separately and leaves the settled result intact. Manual mode
rejects the flag. It is disabled by default and consumes an additional provider
request when used; this self-review is not independent correctness verification.

This preserves the original custom tool history unlike `pi --session` reopening,
which does not restore the taosc host. See the [review lifecycle and limits](../../agent-docs/taosc-llm/PROVIDER_AND_PI.md#optional-post-result-session-feedback).

### Results and artifacts

Stdout contains one JSON result; diagnostics go to stderr. Common CLI exits:

| Exit | Meaning |
|---|---|
| 0 | Completed setup/evaluation/synthesis, including abstention, no candidate, remaining crashes/regressions, evidence gaps and bounded exhaustion; never repair or FINAL proof |
| 1 | Input, provider/API, unrecovered parser, storage, engine or publication failure |
| 2 | Invalid CLI arguments, not candidate quality |
| 130 | Interrupted; local cleanup does not prove remote provider completion |

`evaluation.status` is `reject_predicate_trap` if any case has a confirmed
predicate trap, otherwise `reject_same_crash` if any same-target crash remains.
Otherwise a nonempty case set is `not_rejected`, including unavailable cases;
an empty set is `unavailable`. Per-case status and summary counts preserve the
trap/target distinction. The shared `admission` is independent of raw outcomes. Do not aggregate this field as repair
success. Provider/manual result `objective` is the observed target/branch view;
its run status distinguishes `target_present`, `target_absent` and `not_observed`
as `reject_same_crash`, `not_rejected` and `unavailable`. The separate legacy
`evaluation.quality` is diagnostic only and carries status, orthogonal counts and
reasons. Original-target/neutral-normal disagreement is `baseline_gaps`, not an
improvement. Other crashes, unavailable evidence and unproven repair remain
separate from `improved`/`preserved_normal`; facet counts can overlap.
Candidate quality remains in the result, independent of CLI exit status. A
completed all-unavailable or rejected candidate exits 0 without changing its
quality or evidence. `--warm` is acquisition rather than candidate assessment;
its JSON status is not guaranteed to be `warmed`, and its completed outcomes
also exit 0.
Full private `report_summary` retains actual firing, paired transitions, capture
gaps and oracle warnings; offline predictions are not actual activity. See the
[quality classification contract](../../agent-docs/taosc-llm/PROMPTS_AND_EVIDENCE.md#capture-and-outcome-interpretation)
for exact eligibility and bounded model-facing failure evidence.
With `--replay-socket`, a result also carries a `replay` block (endpoint,
coverage, mutation count, unavailable count). The endpoint never enters the
model projection or a tool result, and it is not a patch field.
`unavailable` is not evidence of improvement. Synthesis results retain
`verified=false` and `binradar_verification=not_run` even when a candidate is published.

`--output` is the exact private result directory, not a parent for UUID directories.
Without it, synthesis allocates one temporary directory. Model results go directly
into `run.json` (including private `context_provenance`), `context.json`, private
preflight `poc.json`, `trials/<round>/` journals/final text, and
`candidates/<round>/evaluation.json`. Only final publication creates root
`candidate.json`; no round-level candidate binding is emitted. Rejected proposals
remain in round/evaluation diagnostics, not the final candidate field.
Optional review writes `session-feedback.md` in that same root. Manual results use
`candidate.json`, `context.json` and `run.json` directly under `--output`.
Protocol `run_id` remains metadata; use returned `run_directory`, never append
`run_id` to locate files.

Choose an unused output directory for every invocation. New/empty directories are
accepted, as is a directory containing only a real `cache/` initialized by context
preparation. Existing results, unrelated content and legacy UUID subdirectories
are rejected before context preparation can change caches. Atomic exclusive
`run.json` creation admits only one concurrent owner; failed/interrupted runs are
not automatically resumed. The root is private mode 0700. Keep reusable caches
outside the result via `--cache-dir`, or use the default `<output>/cache`.
Previous outputs and source workdir candidate artifacts are not overwritten.

For `taosc-llm-run --mode llm`, model output is:

```text
taosc-llm-out-00000/result/
  run.json
  context.json
  poc.json
  candidate.json               # only for terminal eligible publication
  session-feedback.md          # only with successful --session-feedback
  trials/
  candidates/
```

| `candidate` field | Meaning |
|---|---|
| `artifact.path`, `artifact.sha256` | Exact frozen `<BINARY>.brcached` used for evaluation; no binary copy or rebuild |
| `predicate`, `source_predicate`, `descriptor` | Canonical candidate, family polarity and runtime descriptor |
| `activation` | Explicit `PATCH_ID=0`, `TAOSC_PRED=<descriptor>`, `BRCACHE_STACK_SIZE` |
| `dataset_id`, `patch_location`, `patch_destination` | Immutable evidence and existing repair-site/action binding |
| `evaluation_sha256` | Canonical complete evaluation bound by publication schema 2; rechecked with admission on resume |

Keep the frozen dataset with the result. Apply all `candidate.activation` entries
when executing `candidate.artifact.path` with the original target arguments.
In direct cached mode `PATCH_ID=0` labels the observation; the explicit descriptor
selects the predicate (`TAOSC_PRED=p0` is neutral). This is not an always-enabled
`.patched` executable and must not be advertised as one. The existing selector
SHM protocol remains available to BinRadar; the emitted direct activation does not
inherit its magic selector. No new `.patched` or `.brpatched` is produced by
manual, LLM or no-LLM synthesis. Low-level developer builds remain separate.
Publication authenticates bytes and metadata, not cross-run machine-state
stability or out-of-corpus repair; see [the publication boundary](../../agent-docs/taosc-llm/TOOLS_AND_TRUST.md#cached-candidate-publication).

```python
from pathlib import Path
from taosc_llm.preparation import prepare_dataset
from taosc_llm.evaluation import evaluate_dataset, warm_dataset
from taosc_llm.synthesis import generate_manual, generate_with_pi

dataset = prepare_dataset(Path("config.env"), Path("workdir"),
                          Path("concrete-run"), None,
                          output=Path("new-dataset"), rea="/path/to/rea")
neutral = warm_dataset(dataset, workers=4)
checked = evaluate_dataset(dataset, "rax <= 0", workers=4, execute=False)
manual = generate_manual(dataset.root, "rax <= 0", execution_workers=4)
proposed = generate_with_pi(dataset.root, Path("provider.env"),
                           sdk_root=Path("utils/taosc-llm/thirdparty/pi"),
                           execution_workers=4, max_rounds=4, session_feedback=True)
```

### Inspecting model sessions

New Pi synthesis attempts automatically retain these private files under
`<run-directory>/trials/<round>/`; no additional option is needed:

| File | Contents |
|---|---|
| `turn-<attempt>.jsonl` | Host protocol: initial prompts, tool requests/results, terminal status/final text |
| `turn-<attempt>.pi.jsonl` | Native Pi session: system/user messages, intermediate assistant text/thinking when returned, tool calls/results, final response, SDK usage and unmodified SDK errors |
| `turn-<attempt>.errors/events.jsonl` | Lazily created unredacted HTTP response metadata, body-end status and full Node exception diagnostics |
| `turn-<attempt>.errors/request-<index>.body` | Exact HTTP non-2xx payload bytes seen by fetch, including blocked redirects; index is the attempt's 1-based guarded request count |
| `final.txt` | Final assistant text of the successfully settled attempt in that round |

Use the pinned Pi 1.4.0 CLI to export a native capture without changing it. From
the repository root, with Node >=22.19 (or `TAOSC_LLM_NODE` set):

```sh
SESSION=/absolute/path/to/run/trials/1/turn-1.pi.jsonl
"${TAOSC_LLM_NODE:-node}" \
  utils/taosc-llm/thirdparty/pi/node_modules/@earendil-works/pi-coding-agent/dist/bundle/cli.js \
  --export "$SESSION" "$SESSION.html"
```

Open the HTML in a browser; `Toggle thinking` and `Toggle tools` control details.
Pi 1.4.0's HTML transcript does not render the system prompt sections, although
its tree lists `[system]`; those sections and `toolsAdded` remain in the native
JSONL's system message. A normal Pi session viewer does not restore taosc's
custom host tools or resume synthesis.

Native and diagnostic files are created exclusively with mode 0600; error
directories use exclusive mode 0700, refusing existing directories and symlinks.
Completed native records remain on failure/cancellation; unfinished streaming text
is not guaranteed. **SDK errors and raw response files are unredacted and may
contain the configured API key or other secrets.** This is the explicit
user-approved retention policy: no error clipping, masking or credential-based
record dropping. Keep captures, diagnostics and exported HTML private; do not
publish them or feed them back to model tools/native workers.

HTTP body EOF records `complete:true`; interruption/cancellation retains received
bytes with `complete:false`. SIGKILL may omit the end row, and deadlines still
bound execution: capture cannot promise bytes never received. Node fetch's
normal decompression/header normalization apply; this is not raw TCP capture.
Redirects remain blocked, success wire bodies need not be logged, and private raw
files do not travel through bounded, sanitized stdout protocol frames. Diagnostic
creation/write failure terminates with `diagnostic_persistence_error`.

SDK zero cost fields are not real billing. Existing host journals are not converted
into native sessions; no old-results migration or deletion is performed. See the
[native persistence contract](../../agent-docs/taosc-llm/PROVIDER_AND_PI.md#native-pi-session-artifacts)
and the single authoritative
[raw error schema and privacy contract](../../agent-docs/taosc-llm/PROVIDER_AND_PI.md#raw-error-artifacts-authoritative-persistence-contract).

## Result collection

`taosc-llm-collect-results` reads saved LLM/manual/no-LLM results without
loading a dataset, running a target/model, or contacting a replay server. The
checkout launcher is `collect-results.py` in this package; the module entry is
`python -m taosc_llm.collect_results`. No native tools or credentials are needed.

```sh
uv run --project utils/taosc-llm taosc-llm-collect-results \
  --exp benchmarks/loftix/exp.list --workdir workdir-0.1.24-new \
  --run-prefix taosc-llm-out --mode llm \
  --format csv --output /tmp/taosc-llm-results.csv
```

For no-LLM use its workdir and `--run-prefix taosc-llm-no-llm-out --mode no-llm`.
Alternatively, repeat `--run-dir SAVED_RUN` to collect exact runner directories,
standalone LLM/manual outputs, standalone no-LLM journals, or a selected
`X-patch` workdir. This bypasses experiment discovery and does not select a new
candidate. Authenticated Single workdirs are no longer classified as unsupported.
Full output retains `selection`, patch family/site/destination, fixed artifact
path/hash, publication, verification status, actual FINAL presence, and runner
lifecycle even when verification failed. Single has no predicate and no invented
cached-state candidate or neutral-capture metrics. Before a runner exists, its
lifecycle is `selected`, never `finished` or verified. The collector rechecks the
selected fixed artifact and evaluation hashes without running native code.
`--mode single` includes both selected workdirs and their verification runner
records, regardless of the runner's requested synthesis mode. Such records are
not LLM/manual/no-LLM synthesis rows; the saved runner options still retain
the original request.

### Independent result axes

Collection recomputes the same observed `objective` used by LLM and no-LLM
final selection, rather than trusting saved `quality` or search ownership `score`.
`target_status` describes **only the designated target crash**; branch regressions
and observation gaps remain separate axes, not a claim of complete repair.

| `target_status` | Meaning |
|---|---|
| `target_present` | At least one observed candidate reproduces the target crash. |
| `target_absent` | At least one candidate outcome is observed and none reproduces the target; normal and other-crash outcomes both qualify. |
| `not_observed` | A candidate exists but no outcome is classified; never counted as target removal. |
| `no_candidate` | No selected predicate was produced. |

These labels describe the **observed cohort**, not universal repair or causal
attribution. Unknown cases do not turn `target_absent` into an incomplete patch,
but remain explicitly counted. Baseline gaps, other crashes and branch differences
do not change `target_status`. Branch differences still count in the shared
selection objective. Collection never reranks saved candidates or rewrites reports;
historical outputs retain their original raw publication and outcome counts.
`final_admission` separately reports current known-trap eligibility; a historical
trapped publication or newly rejected proposal has `target_status=no_candidate`,
not a successful final candidate. Evidence without case reports remains
`not_evaluated` rather than certified trap-free. Compact output includes this
admission column; raw target/branch counters remain available for diagnosis.

| Axis | Important fields / interpretation |
|---|---|
| Target outcomes | `candidate_known`, `candidate_unknown`, `candidate_target_crashes`; `candidate_other_crashes` is informational only. |
| Target transitions | `target_baselines = target_fixed + target_remaining + target_unobserved`. System cases use the applicable original; function cases use the neutral when the original is inapplicable. Unknown originals never borrow neutral outcomes. Target→normal **or other crash** counts as `target_fixed`, even with a known original/neutral mismatch; this is an observed transition, not proof that the predicate caused it. |
| Regression | `branch_regressions / branch_comparable` counts authenticated complete-vector differences from normal controls to normal or other-crash candidates. `new_target_failures` compares compatible neutral-normal→candidate-target, not an instrumentation-induced original/neutral change. No unconditional other-crash penalty or automatic cross-run ranking is added. |
| Comparison limits | `branch_comparison_unavailable` is all cases outside that denominator, including inapplicable transitions. `candidate_capture_incomplete` can coexist with a known normal/crash outcome. `same_branch_other_crashes` and `other_crash_branch_unavailable` separate equal-vector normal→other crashes from uncomparable ones. |
| Ignored observations | `candidate_ignored` counts unknown outcomes with reason `unsupported-external-state` or `timeout`; they remain visible in `candidate_unknown`, never known outcomes, penalties or successful repairs. |
| Baseline diagnostics | `baseline_gaps` records unavailable/incompatible source/control/oracle evidence; known original/neutral disagreements are separately `original_neutral_mismatches`. Neither vetoes observed target transitions or an independently valid neutral branch comparison. These are recomputed diagnostics, not copies of the legacy quality facets. |
| Execution / storage | `lifecycle`, `exit_code`, `run_error` describe the producer. `collection_status`/`collection_error` describe reading its results. `legacy_quality`, publication and verification fields remain separately visible. |

Every metric is also emitted with `system_` and `function_` prefixes. Concrete
(`system`) and BinRadar mutation (`function`) target oracles can identify different
fault addresses. Compact output separates their target-crash counts; it does not
reinterpret either oracle or change synthesis selection. Full output retains
both per-domain counters and the combined `candidate_target_crashes`. Missing
evaluations have null/blank counters, not invented zeros. An existing empty
case inventory has zero counters but never `target_absent`. Regression counts
must be read with their comparable denominator: losing evidence is not progress.

### Discovery, output and recovery

- Defaults follow the BinRadar collector's experiment-list convention:
  `--exp exp.list`, `--workdir workdir`, `--run-prefix taosc-llm-out`, `--format log`.
  List entries resolve relative to the list file, including paths with spaces.
- `--runs latest` is the CLI default; `--runs all` includes every run.
  Only exact `PREFIX-NUMERIC` directories are read,
  in numeric order. `--runs latest` means the highest run number, **including
  failed/interrupted runs**, not the latest successful run. `--mode` filters the
  collected rows afterward; unknown/error rows remain visible.
- `--jobs 1` bounds memory to one selected evaluation. Explicit `--jobs N` uses
  ordered processes; `0` selects CPU/run count and may consume substantial memory.
  `--format log|csv|tsv|json` and `--output -` are supported.
  CSV/TSV have one row per run; JSON includes rows and separate summary counters.
- `--verbose full` is the default and preserves all fields. `--verbose compact`
  selects these row fields, in order, in every format: `subject`, `mode`,
  `predicate`, `candidate_known`, `candidate_normal`,
  `system_candidate_target_crashes`, `function_candidate_target_crashes`,
  `branch_comparable`, `branch_regressions`. JSON metadata/summary and the log
  summary remain unchanged; compact logs omit the extra subject/run headings.
  Selection, row order, metric values, nulls and exit codes do not change.
  Inspect `full` for unknown outcomes, baseline gaps and execution/storage errors.
  A zero domain crash count alone does not prove removal: check that domain's
  `system_candidate_known` or `function_candidate_known` in `full`. Other compact
  counters remain combined across domains; zero `branch_comparable` means no
  regression comparison, not a proven absence of regression.
- `subject` contains the experiment-list identifier, e.g. `binutils/CVE-2017-14745`.
  No numeric `subject_id` is generated. `-n/--no-subject-id` omits that textual
  `subject` column/key (and the subject in log headings), allowing subsequent
  experiments to be pasted to the right in a spreadsheet. Other columns, row
  order and recorded artifact paths are unchanged; use matching subject/run
  selections when comparing experiments side by side.
- Default output is `<exp-list-dir>/logs/taosc-llm-results-UTC-TIMESTAMP.<format>`.
  Explicit output never creates that default directory. Stdout output contains
  only the requested format; diagnostics go to stderr.
- Compact runner metadata selects the saved round, not the last attempted round.
  A failed LLM run can retain a usable partial candidate under `result/`;
  its metrics are collected without changing the failed lifecycle. Deliberate
  generation/dataset/warm stops have no candidate. Unsupported `Single` formats
  get explicit rows; missing workdirs/runs and corrupt/missing required result
  records get collection-error rows rather than silently disappearing.
- No-LLM result/evaluation payload references and result events are checksum
  checked read-only. Collection never opens a live `Journal`, resumes search,
  loads historical branches, or rereads native capture files. It reports saved
  observations, not a new capture/binary integrity or execution verification.
- Collector exit **0** means readable results were collected, even for failed
  producer runs, target misses, regression, unknown evidence or abstention.
  Exit **1** means collection/input/output errors (other rows are retained when
  possible); invalid CLI usage exits **2**.

All synthesis modes now publish the same cached artifact/descriptor that their
evaluations describe. `publication_status=published` is an authenticated binding,
not FINAL or fresh replay. Historical `matched`/`partial` publication records
retain their old meaning; collection does not relabel or reverify old results.

Validation: collector I/O tests pass (32 tests), including full/compact output,
subject omission, null-versus-zero observations and preserved collection failures.
The checkout CLI was exercised against four saved CVE journals in all four
formats: `compact` has nine ordered fields and `compact -n` has eight, with
values identical to the corresponding full fields. Concrete/mutation counts
remained separate, including concrete zero with nonzero mutation target crashes. Pass a real journal directory
to `--run-dir`: symlinked journal aliases
are rejected as `unsafe journal payload` by the existing containment check.
An isolated wheel-only installation was exercised from an external cwd, including the installed CLI,
checkout launcher, module entry and sequential/spawn-process equality on eight
saved provider/no-LLM scenarios. These included target→other crash, residual target,
baseline disagreement, failed-provider incumbent, abstention and legacy journals.
Use isolated `uv build --wheel`; the root development venv need not contain
setuptools. These checks do not rerun subjects, models or FINAL.

## Experiment runner

`taosc-llm-run` is the installed Python orchestrator; `python -m taosc_llm.runner`
is equivalent. It replaces the Bash example, not production `taosc-fix`.
Modes are `no-llm` (default), `manual`, and `llm`. ERM model calls require
`--mode llm` and explicit `--provider-env FILE`; provider configuration and
credentials keep their existing names. Runner `run.json.mode` and collector
`--mode`/output use `llm` too (the collector also accepts `all` and `single`).
The former `provider` mode and `post-patch-provider` recipe are removed, without
aliases. Existing result directories and metadata are not rewritten; use their
matching checkout for historical collection.

For the Single-first workflow, publish a fresh sibling workdir, then consume it:

```sh
uv run --project utils/taosc-llm taosc-llm-patch --subject SUBJECT --workdir X \
  --concrete-run X/out/br-gen-con-00000
uv run --project utils/taosc-llm taosc-llm-run --subject SUBJECT --workdir X-patch \
  --mode llm --provider-env /path/to/provider.env
```

The runner authenticates schema-4 `patch-selection.json` under the shared
[selector acceptance policy](../../agent-docs/taosc-llm/TOOLS_AND_TRUST.md#selector-acceptance-policy)
and automatically reuses its unchanged original-only concrete producer run.
Older selections require fresh selector outputs, not relabeling or rescoring.
A contradictory explicit `--concrete-run` is an error.
Selected ERM retains the normal dataset/cache/resident/synthesis path, but copies
its authenticated inputs into an attempt-local workdir before generation setup
can write cache artifacts or environments. The selection workdir remains immutable.
Selected Single instead retains its fixed publication and runs ordinary BinRadar setup
and verification in fresh attempt-local scratch, copying only authenticated
inputs, never source output/cache trees. It does not request model credentials,
REA, a dataset, a neutral cache or a resident generation server, in any mode.
Ordinary setup must preserve the selected `.brpatched` hash; a changed rebuilt
binary cannot inherit earlier observations. The source selection stays immutable.

A fixed publication and a completed verification are separate facts. Setup
rejection, FINAL rejection, partial/unavailable evidence, and operational failure
remain distinct. Timeout, SIGINT and SIGTERM end verification as `failed` with
`verified=false`, while runner lifecycle/exit distinguish timeout from interruption.
After child cleanup, an existing FINAL retains its path/hash, parsed verdicts and
coverage even if incomplete; unreadable FINAL records `verification.final_error`.
None of those failure records promotes verification success. `verified=true`
requires an actual completed FINAL, verified
concrete and mutation verdicts for candidate 1, and complete recorded mutation
coverage. Missing FINAL is an error, never a skipped success. Selected publication
survives later failure. Single requires a finite `--generation-timeout`; explicit
`--stop-after generation|dataset|warm` retains the selected artifact without
starting verification. Single cannot reuse ERM `--binradar-run`/`--replay-socket`.

### Extended observations after selection

Use an authenticated `X-patch` workdir, not the upstream init directory. Generate a
plan once and reuse it explicitly in either ERM synthesis mode:

```sh
taosc-llm-run --workdir X-patch --stop-after observations --output PLAN_RUN
plan=PLAN_RUN/observation-analysis/observation-plan.json
taosc-llm-run --workdir X-patch --observation-plan "$plan" --mode no-llm
taosc-llm-run --workdir X-patch --observation-plan "$plan" --mode llm --provider-env /path/to/provider.env
```

Alternatively `--plan-observations` runs the planner and builds the cached runtime
in one invocation. `--concrete-only` skips mutation generation, not the cached
build needed for synthesis. Fresh observation-enabled no-LLM runs use
`stratified-v2` unless `--search-policy` overrides it. Direct dataset-only search
keeps `balanced`: pass `--search-policy stratified-v2` to opt in. Resume reuses
the frozen dataset/journal, never the planner or the original plan argument.

In `benchmarks/loftix` (batch) or a subject directory, the tracked post-selection
recipe forwards `TAOSC_LLM_OBSERVATION_TIMEOUT` through the runner, for example
`TAOSC_LLM_OBSERVATION_TIMEOUT=1800 just post-patch plan`. Use a fresh plan-run path
when retrying; the existing output is never overwritten. From a subject,
`just binradar-plan-observations WORKDIR FRESH_PLAN_RUN 1800` is equivalent.
See [batch arguments and retained logs](../../agent-docs/info/EXPERIMENT_SCRIPTS.md#continue-from-taosc-llm-patch).

Generated planning accepts `--observation-timeout SECONDS`: positive finite
seconds, at most 3600, default **1800** for the **entire planner invocation**, not
per worker. It uses the native tracer, not QASAN; neither probe timeout overrides
this independent budget. The runner passes it explicitly as planner `--timeout`.
`--stage-timeout` defaults to 0 (disabled); an explicit value remains an independent
outer cap and can terminate planning sooner. GNU Parallel adds no batch job
timeout. Collection reserves `min(60, timeout/4)` seconds of the same budget for
analysis: normally collection stops by 1740 s, with 60 s reserved within 1800 s.
The planner bounds first-pass stragglers and retries timeouts only after fresh
cases; target workers are protected from slow normal replays. See the linked
contract for per-case limits, explicit overrides and retry admission.
Failed pairs provide no evidence; other complete pairs remain usable. Hard expiry
preserves certified analyzer checkpoints with partial diagnostics; without a
usable checkpoint it publishes empty `timeout`. Scoped unknown effects exclude
only affected origins. An unresolved-only result can be diagnostic K=0
(`no_additional_separating_slot`), not a completeness claim. Truncation/capacity/
process failures exclude the affected case; identity/storage/shared-tool errors
still fail planning. See the
[analysis/admission contract](../../agent-docs/memo/extended-observation/1_TRACER_ANALYSIS.md#22-partial-analysis-and-admission).
An actual operational planner error still fails the runner. A published diagnostic's status is retained in
`run.json.observation_plan` even when the planner exits nonzero.

The planner samples target and normal **original** inputs from the selected
producer. By default it tries `selection.target.fault_addr`, the selected
representative's concrete fault PC, as the native tracer reference. If the native
PC is independently known to differ, pass `--observation-fault-reference HEX_PC`
(a positive uint64 hexadecimal PC, optional `0x` prefix) when generating the plan:

```sh
taosc-llm-run --workdir X-patch --stop-after observations --output FRESH_PLAN_RUN \
  --observation-timeout 1800 --observation-fault-reference 0x401030
```

Neither option is accepted without `--plan-observations` or
`--stop-after observations`, including when importing `--observation-plan`.
They are unused for the selected-Single bypass. The native reference must
actually reproduce on replay; no automatic QASAN/native address relabeling occurs.
This override does not retarget the concrete or mutation oracle. The standalone
[`binradar-plan-observations --concrete-run ... --fault-reference ...`](../../agent-docs/memo/extended-observation/1_TRACER_ANALYSIS.md#implemented-command)
remains available with an explicit native reference.
Fresh planner output binds SHA-256 of `original-identity.json` and `minimizer.sbsv`;
the runner also checks original ELF, selected site, full runtime plan and status.
These digests detect mismatches; they are not a signature proving who wrote a plan.
Supply only a trusted local planner output. Older/unbound plans cannot claim this producer handoff. Separately trusted
manual plans remain a lower-level `binradar-setup --generate-binradar` input.

Plan-only requires no provider, REA, cache build or resident. Inspect
`run.json.observation_plan` and `analysis_status`: diagnostic-only completion is
not a runtime plan. Only `ok` or empty `no_additional_separating_slot` can activate;
the latter uses K=0. No silent downgrade of unsupported analysis. Builds use the
attempt-local copy; the selector's artifacts and producer are not rewritten.
An existing dataset/mutation run cannot adopt a different plan. Automatic
planning bypasses a selected Single; a supplied plan for Single is an error.

### Single-first selector

Per-observation QASAN deadlines default to six times the slowest
`[testcase] [try]`→`[original-result]` interval recorded by the authenticated
concrete producer, rounded up to a minute with a 180-second floor and one-hour
cap; `--observation-timeout SECONDS` overrides it. This covers selector
concurrency and observation overhead without adopting the producer's unrelated
census cap. Case timeouts remain `unavailable` and remaining cases continue;
upstream build/guard/setup timeouts remain operational failures. The shared
[selector acceptance policy](../../agent-docs/taosc-llm/TOOLS_AND_TRUST.md#selector-acceptance-policy)
owns scope, proof obligations and unavailable-trial handling.

`taosc-llm-patch` is the installed `python -m taosc_llm.patch` equivalent. It
consumes unmodified upstream `taosc-init` output plus an explicit completed
original-only `br-gen-con` run, and publishes a fresh sibling `<WORKDIR>-patch`.
Native inputs are `args`, `poc`, `input/poc/`, `<BINARY>.orig`, `weakness`,
`patch-format`, `patch-location`, `destinations` and `trace/`; BinRadar separately
supplies `generate-concrete.env` and the concrete producer identity. No synthetic
producer marker or extra source-identity file is required. `taosc-guard` must
resolve on PATH (or through `TAOSC_GUARD`) with matching installed
`libexec/taosc` helpers. The [local Loftix pin](../../agent-docs/TAOSC.md#entry-points-and-source-selection)
includes a CWE-823 BinRadar-initialization compatibility patch. The source workdir
and corpus are never modified:

```sh
uv run --project utils/taosc-llm taosc-llm-patch \
  --subject SUBJECT --workdir workdir-0.3.0-alpha.1-init \
  --concrete-run workdir-0.3.0-alpha.1-init/out/br-gen-con-00000
# Output selection is explicit instead of the default sibling.
uv run --project utils/taosc-llm taosc-llm-patch --workdir X --concrete-run RUN \
  --output X-patch --timeout 900 --setup-timeout 3600 --workers 4
```

The upstream `patch-format` decides whether Single applies; its selected site and
ordered `destinations` are authoritative. Other scout sites are not reconstructed:
upstream init does not retain them. Each Single trial calls unchanged
`taosc-guard TIMEOUT WORKDIR` with one destination in a private copy, then ordinary
`binradar-setup` and independent observations of every admitted concrete input.
Upstream emits `.patched`, `.brpatched` and `.brpatched.json`; it does not provide
`.patched.json`, so the selectable artifact supplies the observed repair proof.

When no Single applies or no trial is accepted (rejected or unavailable), weakness
`CWE-805` selects `ERM CWE-805`; other weaknesses select `ERM generic`. Upstream's
`ERM CWE-823` grammar is not implemented by taosc-llm; generic fallback is not a
claim of CWE-823 equivalence. ERM preparation calls installed upstream
`measure_stack_size` and, for CWE-805, `trace_alloc`; it never calls upstream ERM
guard/synthesis. The subsequent `taosc-llm-run` consumes the selection and performs
taosc-llm synthesis (default no-LLM; use `--mode llm` for an LLM).
Acceptance follows the shared
[`target-normal-v1` policy](../../agent-docs/taosc-llm/TOOLS_AND_TRUST.md#selector-acceptance-policy),
not all-row crash preservation. Required target/normal evidence, fired target
repair proof and at least one reproduced original target cannot be replaced by
unavailable evidence. Producer-scoped other crashes remain diagnostic only.
Rejected or unavailable trials advance destinations; ERM preparation after no
accepted Single is not repair proof. Guard exit 1 alone is not rejection:
complete outputs and independent rejection are required. Independent acceptance
with nonzero guard status remains operational failure.

Schema-4 `patch-selection.json` binds the policy, producer-derived target identity,
representative case IDs, every original case (including timeout diagnostics),
source/workdir/corpus identities, trial verdicts and published artifact SHA-256s.
Original-evidence and selected evaluation/trial records are schema 2; dataset and
synthesis publication stay schema 3. The concrete corpus must retain either the
completed `done` or graceful `wall-time-reached` marker plus producer-written
`original-identity.json`.
Its original binary, parsed invocation, PoC bytes and collection site must agree
with the common preparation and subject configuration before trials begin.
`args`, generation settings and subject config are compared using the runtime's
`shlex.split` argument semantics; equivalent quoting/spacing is accepted, changed
arguments or PoC bytes are not. The subject config checksum remains bound through
publication and later authentication. A missing producer identity requires a fresh
concrete run, not a consumer-created
hash or relabelled old evidence. Authentication rehashes the producer identity,
source preparation, original, source corpus, and selected artifacts. Both Single
and ERM authentication revalidate the target and policy-scoped original evidence.
Saved Single acceptance also revalidates required candidate proof, fired target
repair, all diagnostic rows and summary counts; a checksum over an empty
`accepted` record is insufficient. Older selection schemas require freshly
generated outputs for runtime use; no relabeling or rescoring. The read-only
collector may read historical schemas 2/3 and current 4 without authenticating old
runtime use. Local patched-Taosc workdirs and moved-site selections are not
compatibility inputs. Crashes without a proved nonzero fault are unavailable,
never preserved merely because two unknown addresses compare equal.

All selection paths attempt original observations on every source input,
including ERM when no Single applies; timed-out cases remain recorded unavailable.
Site and corpus identity stay unchanged throughout;
producer rows are never relabelled. Single CWE-805 also publishes and authenticates
its allocator `.calls`/`.returns` pair, required by downstream ordinary setup.
CWE-805 refreshes only the private PoC QASAN log via upstream helpers before
allocator tracing, checking the recorded signal/fault rather than rewriting the
external executable's logged path. The pin includes upstream's CWE-805 helper
initialization fix as well as the two-argument guard fix; no local workaround is
installed. Native cohort acceptance remains separate from adapter contract tests. The observer discards stdout;
selection uses acknowledged outcomes and repair branches, not output signatures.
Output containment resolves parent-directory aliases before any staging writes.
Stage/setup commands use the runner's descendant-owning supervisor: timeout,
interruption and command completion drain children even if they start new sessions,
before scratch cleanup. SIGINT/SIGTERM during those commands exit 130/143 without
publication; bounded log tails retain failure diagnostics without pipe backpressure.
CWE-823 receives a private owned `TAOSC_OUTPUT`. See the
[native observation boundary](../../agent-docs/taosc-llm/TOOLS_AND_TRUST.md#private-concrete-runner-and-native-isolation).

`taosc-llm-run` auto-detects the authenticated selection. Selected Single runs
ordinary BinRadar setup/FINAL verification on a private copy; selected ERM
continues the normal dataset/cache/synthesis path using the new selected-site
corpus. The selector itself never runs FINAL and records `verified=false`.

```sh
# Fresh concrete + resident producers, immutable dataset, warm, then search.
uv run --project utils/taosc-llm taosc-llm-run \
  --subject SUBJECT --workdir workdir-0.1.24 --generation-timeout 600

# Concrete-only experiment; no resident server or mutation import.
uv run --project utils/taosc-llm taosc-llm-run \
  --subject SUBJECT --workdir workdir-0.1.24 --concrete-only

# Completed producer reuse; mutations default to offline observations.
uv run --project utils/taosc-llm taosc-llm-run \
  --subject SUBJECT --workdir workdir-0.1.24 \
  --concrete-run OLD/concrete --binradar-run OLD/binradar
# Add --replay-socket OLD/binradar/replay.sock only for that same live generation.

# Prepared dataset: no native preparation, producers or REA invocation.
uv run --project utils/taosc-llm taosc-llm-run \
  --dataset DATASET --output NEW_RUN --search-timeout 900

# Explicit alternative modes; same generation/reuse options apply.
uv run --project utils/taosc-llm taosc-llm-run \
  --dataset DATASET --mode manual --predicate 'rax <= 0'
uv run --project utils/taosc-llm taosc-llm-run \
  --dataset DATASET --mode llm --provider-env /abs/provider.env
```

`--subject` defaults to cwd; `--workdir` defaults to `workdir-0.1.24` relative to
subject. Absolute workdirs are accepted; other supplied paths are relative to
invocation cwd. Lexical symlink parents are preserved. Workdir `patch-format`
wins, with subject fallback only when absent. Without an authenticated selection,
only `ERM generic`/`ERM CWE-805` proceed; unbound Single and unknown families are
errors, not skipped successes. Missing/invalid metadata is an error. Only
concrete-only generation without synthesis bypasses the family check. Before reserving output or starting
producers, the runner checks positive 64-bit patch addresses, subject/POC settings,
native timeout values, CWE allocator/stack metadata, and manual predicate grammar.
A supplied dataset is authenticated. LLM synthesis parses only the explicit
provider file and performs a credential-free Node/Pi import/ABI check (30-second
supervised cap); missing SDK, incompatible Node and malformed local configuration
fail here, not after generation. This is offline admission, not proof of remote
credentials/model availability. An explicit REA path must resolve before generation.
An explicit external replay endpoint must already answer as ready/evaluating;
dataset reuse also checks its frozen mutation binding before warming. Omit the
socket for offline reuse rather than naming a dead endpoint.

### Run directory selection

| Option | Meaning |
|---|---|
| omitted | `<workdir>/out/taosc-llm-no-llm-out-00000` for no-llm; `taosc-llm-out-00000` otherwise. Dataset-only runs allocate under invocation cwd. |
| `--run-prefix PREFIX` | Simple basename replacing the mode prefix; allocate above the largest numeric suffix without filling gaps. |
| `--run-id n` | New numbered root (default), atomic mode-0700 reservation; at least five digits. |
| `--run-id NUMBER` | Exact numbered root, created only if absent or selected with explicit `--resume`. |
| `--run-id l --resume` | Latest existing numbered directory; never implicit continuation. |
| `--output DIR` | Exact root; conflicts with explicitly supplied prefix/id. Unlike BinRadar's destructive output option, never replaces existing results. |

```text
<run>/
  run.json                       # atomic runner summary and attempt history
  logs/attempt-00000/             # stage stdout JSON and stderr/combined logs
  concrete/                      # only if generated by this runner
  binradar/                      # only if generated by this runner
  dataset/                       # only if prepared by this runner
  cache/                         # shared warm/synthesis evidence cache
  result/                        # existing manual/Pi or no-LLM result contract
```

The runner summary copies synthesis `quality` and `selected_round`, so batch
accounting can distinguish improved candidates, regressions and evidence gaps
without treating a built artifact or target-only non-rejection as success.

A supplied `--concrete-run` is read-only and suppresses concrete setup/generation.
A supplied `--binradar-run` suppresses cached/mutation setup and generation; its
snapshot is never restarted. Missing inputs generate under this run, never fixed
shared `br-gen-*` leaves. `--concrete-only` disables mutation import/generation,
but cached artifacts are still prepared for evaluation. Reusing concrete alone
can therefore update the workdir's cached artifacts, not the original-only
producer or its generation metadata. A workdir inode lock remains held through
cleanup; cooperating runners cannot mutate that workdir concurrently. External
tools must also respect its ownership.

After a native resident/audit fix, rebuild the tracer and start a fresh numbered
run. A completed `--concrete-run OLD/concrete` can be reused, but omit
`--binradar-run`, `--dataset`, `--replay-socket` and `--resume` to regenerate
mutations and create a new resident/dataset. Old capture files cannot recreate
the parent or change previously recorded replay eligibility. An already-running
resident keeps the old executable; a rebuild does not update it. Wait for its
owner to finish or stop it through that owner's normal cleanup before reusing
the workdir. Neither runner resume nor GNU Parallel `--resume-failed` refreshes
frozen evidence when the command still selects old mutation/dataset inputs.

`--stop-after generation|dataset|warm|synthesis` defaults to synthesis.
`--concrete-only --stop-after generation` collects concrete inputs without REA
or synthesis credentials. Dataset-only mode accepts warm/synthesis stages.
Preparation-only stages require no provider file or manual predicate.

### Lifetime and time budgets

Generated producers run concurrently after setup. Readiness uses the actual
replay status protocol, including startup/PROBE. Concrete generation must finish
and publish a nonempty manifest before freezing. Producer failure is monitored
during foreground work. Only the generated resident is automatically attached
and shut down. Reused mutations require explicit `--replay-socket` for live
execution; caller-owned runs/servers are never signalled, restarted or shut down.

| Option | Default | Scope |
|---|---:|---|
| `--generation-timeout` | 7200 s | Native per-phase integer budget; 0 explicitly unlimited. |
| `--forkserver-child-timeout` | subject/default | Optional native per-child cap, passed to owned producers; native phase/attempt clamping still applies. |
| `--binradar-representative-budget` | subject/default | Optional cap on actual mutation-generation representative replies; 0 unlimited. Requires owned mutation generation. |
| `--ready-timeout` | 0 | Optional external wall cap covering startup/PROBE/generation until ready. 0 adds no outer deadline. |
| `--concrete-timeout` | 0 | Optional external concrete wall cap **from launch**, including PROBE and MINIMIZER drain; monitored even while waiting for ready. |
| `--observation-timeout` | 1800 s | Whole generated planner budget, including preparation, model discovery, collection and analysis; positive finite ≤3600. |
| `--stage-timeout` | 0 | Optional external wall cap per planning/setup/dataset/warm/synthesis stage; does not bound producer completion. An explicit smaller cap also overrides the planner's internal allowance. |
| `--graceful-timeout` | 10 s | Grace before TERM/KILL escalation; positive. |
| `--search-timeout` | 10800 s | Persistent no-LLM search admission budget, not whole-program wall time. |

The default external watchdogs are disabled deliberately, not the native budgets:
PROBE precedes the generation clock, and concrete MINIMIZER has a shared native
`T + 600` drain budget plus an in-flight QASAN execution and cleanup. A second
7200-second whole-process timeout truncated both policies. LLM synthesis
likewise has per-operation budgets and optional review, not one 7200-second total.
Set explicit external caps when an overall wall bound is required; they are hard
supervisor limits and may intentionally stop before native completion. A stuck
stage outside its own native/tool deadlines otherwise has no runner wall cap.
Readiness has one watchdog owner (the supervisor), not racing client/parent timers.
Changing `--generation-timeout` does not change no-LLM search or provider budgets.

`--execution-workers` defaults to 4 (1–32). No-LLM atom/beam/clause/factor/depth
and evaluation/execution limits match its direct CLI. Explicit search options
are rejected in other modes. LLM-only options are `--pi-sdk-root`,
`--max-rounds` (1–16, default 4), and `--session-feedback`. Analysis defaults
remain 900 s import / 120 s query.

Every subprocess has an owned session. A per-job Linux subreaper guardian also
retains descendants that call `setsid` or outlive the launcher; pidfds prevent
PID-reuse mis-signalling. Ctrl-C marks cancellation and drains processes with
bounded INT→TERM→KILL escalation; a second signal requests immediate KILL.
Guardians also clean up on parent-channel loss. Handlers are restored and logs
retained. Unkillable survivors are reported as cleanup errors, never success.
Linux pidfds/subreapers are required; there is no unsafe group-number fallback.

Stdout is one runner JSON summary; stderr is progress. `run.json` references the
actual synthesis JSON and preserves its scoped result, including score/quality,
residual targets/regressions and publication status. Exit 0 means a completed
requested stage or explicit skip. Warm and synthesis children must return the
current zero-exit completed-result contract; old quality-derived 2/3 codes are
not silently accepted. In particular, a manual `reject_predicate_trap` or LLM
`no_candidate` is a completed synthesis: the runner retains `synthesis_result`
without implying publication. Zero without a valid terminal result is still an error.
Operational warm/producer/build errors still stop the pipeline: a required
resident that cannot establish its baseline is not a completed search outcome.
Exit 124 means the runner killed an over-limit stage, not a cooperative search stop;
130/143 mean SIGINT/SIGTERM; 1 means operational failure. Argparse errors use 2.
Inspect status and saved evidence, not exit 0 alone. Only the authenticated
selected-Single path runs ordinary FINAL; ERM synthesis remains scoped evaluation.
Existing no-LLM live-mutation artifact-publication limits are unchanged.

### Resume and CLI cutover

```sh
# Repeat the original search limits and worker policy.
uv run --project utils/taosc-llm taosc-llm-run \
  --output EXISTING_RUN --resume --search-timeout 900
```

For selected Single, resume reauthenticates the recorded workdir, selection,
artifacts and evaluation, preserves the publication, and starts a fresh ordinary
verification attempt. It does not trust an old success flag or reuse old scratch.
Repeat `--mode` for a nondefault-mode Single session. A changed selection fails
before rewriting the saved run.

Otherwise resume requires an initialized no-LLM search. It uses the recorded dataset,
cache and result, adds a fresh attempt log directory, and never repeats setup,
generation or warm. The engine checks code/runtime, budget and snapshot identity.
The 10800-second/512-evaluation defaults apply to new no-LLM runs, not retroactive
budget extensions. Older journals require matching limits and implementation;
start a fresh output after this defaults/code change rather than resuming them.
A lost resident remains unavailable; a replacement generation cannot restore its
identity. Interruption before search initialization requires a fresh run, optionally
reusing completed producers/dataset. Manual/Pi session resume is not introduced.

Removed options have no aliases: `--no-llm --predicate` becomes
`--mode manual --predicate`; `--skip-concrete` becomes `--concrete-run DIR`;
`--only-concrete` becomes `--concrete-only --stop-after generation`; `--outdir`
becomes non-destructive run selection; ambiguous `--timeout` becomes separate
budgets. No implicit `.env` file is loaded.

REA selection is `--rea`, then `TAOSC_LLM_REA`, then the checkout's pinned
`static-runtime.scm` installed into `.guix-rea`. Custom executables must supply
Java/Ghidra. Guix supplies the pinned runtime; a wheel without a checkout recipe
needs an explicit runtime. Resolution failure retains diagnostics without
starting or replacing producers.

## Native isolation and harmless fixture

Native builds, fixture runs, concrete QASAN execution and Single-selector
observations launch directly under the caller's permissions, including the
caller's inherited resource limits. taosc-llm does not use a sandbox launcher,
install Landlock/seccomp rules, restrict filesystem/network
access or inject CPU, file-size, open-file or core-dump limits. The outer Docker
deployment owns filesystem, network and resource isolation; the code neither
detects nor enforces container use. BinRadar
[observation planning](../../agent-docs/BINRADAR.md#native-tool-and-resource-paths)
also launches native tools directly.

Private working copies/cwd, copied artifact/input hashes and provenance,
allowlisted environments, exact QASAN preload checks, host wall deadlines and
process cleanup remain required. These are execution/evidence controls, not a
security sandbox: native code can access files and networks allowed to its caller.
Private input paths still differ from producer paths. Concrete execution cache
identity includes `execution.py` bytes, so this cutover changes those cache keys;
it does not repair or relabel historical outcomes.

Credentials still use a separate inherited pipe to Node, not prompts, protocol
journals, argv or native-worker environments. The bridge's known-key protocol
checks remain enabled. Private native Pi captures and raw error artifacts may
nevertheless retain provider/SDK-echoed keys unredacted; diagnostic retention and
provider/Pi tool isolation are unchanged.

For checkout development install the pinned SDK once (Node >=22.19):

```sh
npm --prefix utils/taosc-llm/thirdparty/pi ci --ignore-scripts --no-audit --no-fund
uv run --project utils/taosc-llm taosc-llm-fixture \
  --directory /tmp/taosc-llm-example --rea /path/to/rea
```

Pass the installed REA executable, not a mise shim: resolve it with
`(cd utils/taosc-llm && mise which rea)`. Analysis launches from private scratch
with a restricted environment; the shim can exit before the MCP handshake
(`REA exited with 1; native cleanup was not confirmed`). An explicit installed
path completed setup in the harmless shared-policy smoke. If preparation stopped
there, reuse the already generated workdir/concrete run and rerun only setup.

The directory must not exist. Add `--provider-env /absolute/path/to/provider.env`
and `--pi-sdk-root utils/taosc-llm/thirdparty/pi` to opt into a real model request
and finite fixture replay. Add `--pie` for the PIE fixture, subject to the cached
execution limitation above. The fixed source has an **intentional abort**, not a
vulnerability: original signed inputs <=0 abort, positives return 17; the fixture
repair route returns 23. It produces real original observations and a schema-3
dataset. Development values are -7 (the representative, retained once), 0 and 5; six
signed boundary inputs remain held out from the model. Replay checks original,
cached-neutral and explicitly activated cached-candidate behavior; any fixture `passed` verdict is finite fixture
scope only, not final BinRadar verification. Historical fixture results are not
acceptance evidence for this cutover. Exercised package/build/smoke results and
remaining gates are recorded in the
[integration reference](../../agent-docs/taosc-llm/IMPLEMENTATION_PLAN.md#packaging-and-acceptance-evidence).

## Packaging and Guix

REA alone, including Java/Ghidra, can be built from the repository root:

```sh
guix build -f utils/taosc-llm/static-runtime.scm

# Optional manual equivalent of taosc-llm-run's checkout runtime selection:
guix package --profile=utils/taosc-llm/.guix-rea \
  --install-from-file=utils/taosc-llm/static-runtime.scm
utils/taosc-llm/.guix-rea/bin/rea --version
```

`taosc-llm-rea` is the package's name; `rea-runtime` is its file-local Scheme
binding. Neither becomes a searchable package merely by loading `guix.scm` with
`-f`. Do not append `taosc-llm-rea` to a `guix build -f ...` command: that requests
an additional registry lookup, which reports `unknown package` here. The
standalone `static-runtime.scm` returns the REA package directly. The local
profile supplies GC roots and repeatable updates; unlike `guix build --root`, it
does not fail when the link already exists. It does not modify the user's global
Guix profile.

Full application:

```sh
guix build -L utils/loftix -f utils/taosc-llm/guix.scm
guix shell -L utils/loftix -f utils/taosc-llm/guix.scm -- \
  taosc-llm-fixture --directory /tmp/taosc-llm-guix-example
```

The local recipe uses checkout BinRadar Python/resources and Loftix native tools,
with Node 26.12.1, REA 6.8.0 (149 nonoptional locked archives), Ghidra 12.1,
OpenJDK 21's full JDK, and the Pi SDK/AI 1.4.0 locktree. Runtime never runs npm;
SDK extraction does not run lifecycle hooks. Official binary license notices
are preserved. This is not a published Loftix release. The integration reference
records actual package-build and installed-smoke results separately from live
provider acceptance and final BinRadar verification.

Eight installed wrappers are `taosc-llm`, `taosc-llm-run`, `taosc-llm-patch`,
`taosc-llm-no-llm`, `taosc-llm-setup`, `taosc-llm-evaluate`, `taosc-llm-fixture`, and
`taosc-llm-collect-results`. The Guix selector wrapper resolves native
`taosc-init`/`taosc-guard` through the checkout's unpatched, exact-upstream Loftix
Taosc package, rather than an older ambient profile. Wrapped PATH includes `grep` and
`sed`, required by allocator tracing and stack measurement. The local BinRadar
closure supplies the pinned QEMU and its sibling QASAN library; it does not carry
a stdout-specific native patch. Source allowlists and the wheel
exclude real `.env` files, credentials, workdirs, node_modules and caches. The
wheel ships Python, `runtime.c`, prompts and adapter, not the SDK/native closure.
Python 3.10+ is required; setup/evaluation/synthesis also require BinRadar native
resources. The read-only collector uses only the standard library. The local uv
project uses the checkout BinRadar package. E9 overrides are `E9TOOL`/`E9COMPILE`; otherwise
BinRadar resolves `e9patch@1.0.1`. Help does not require credentials/native discovery.
See the [maintained reference](../../agent-docs/taosc-llm/README.md) for contracts
and validation limits.
