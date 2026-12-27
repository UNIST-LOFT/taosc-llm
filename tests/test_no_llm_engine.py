"""Finite transition-system checks for search, independent of native execution.

The native/CLI smoke separately proves artifact execution. This oracle models
one patch visit with two disjoint crash intervals and a shared repair handler.
"""
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from binradar.binradar_taosc_predicates import CachedSnapshot, evaluate_cached_predicate
from taosc_llm.family import parse_candidate
from taosc_llm.no_llm.engine import SearchEngine
from taosc_llm.no_llm.journal import Journal
from taosc_llm.no_llm.model import SearchLimits, SearchStopped
from taosc_llm.collection_metrics import compare_selection, selection_case_sets, selection_objective


def observed_report(original, outcome, branch):
    return {
        "original_baseline": {"outcome": original, "applicable": True},
        "neutral_baseline": {"outcome": original, "compatible_control": True,
                             "artifact_sha256": "fixture", "capture": {"status": "complete", "total_hits": 1}},
        "candidate": {"outcome": outcome, "artifact_sha256": "fixture", "capture": {"status": "complete"}},
        "oracle": {"evaluation_artifact_sha256": "fixture"},
        "branch_comparison": {"basis": "actual_complete_vectors",
                              "status": "unavailable" if branch == 2 else "different" if branch else "equal"},
        "activation": {"status": "trapped" if branch == 2 else "fired" if branch else "not_fired"}}


class FiniteExecution:
    values = (-2, -1, 0, 1, 2)

    def __init__(self, journal, limits, *, interrupt_at=None):
        self.journal, self.limits = journal, limits
        self.dataset = SimpleNamespace(patch_format="ERM generic", dataset_id="finite-intervals")
        self.baseline_ref = journal.store(self._result("0"))
        self.evaluations = 0
        self.elapsed = 0
        self.interrupt_at = interrupt_at
        self.requests = []
        self.results = {}
        self.result_refs = {}
        self.restoring = False

    @contextmanager
    def operation(self):
        yield

    @contextmanager
    def restoration(self):
        previous, self.restoring = self.restoring, True
        try:
            yield
        finally:
            self.restoring = previous

    def _result(self, source):
        candidate = parse_candidate("ERM generic", source)
        rows = []
        for index, value in enumerate(self.values):
            original = "target_crash" if abs(value) == 2 else "normal"
            state = CachedSnapshot(0, 0, (value & ((1 << 64) - 1),) + (0,) * 15)
            branch = evaluate_cached_predicate(candidate.parsed, [state])[0]
            outcome = "normal" if branch == 1 else original
            rows.append({"case_id": f"system:{index}", "domain": "system", "value": value, "branch": branch,
                         "report": observed_report(original, outcome, branch)})
        return {"cases": rows, "predicate": source, "descriptor": candidate.descriptor}

    def baseline(self):
        return self.load(self.baseline_ref)

    def load(self, ref):
        return self.journal.load(ref)

    def evaluate(self, source):
        self.requests.append(source)
        descriptor = parse_candidate("ERM generic", source).descriptor
        if descriptor not in self.results:
            self.check()
            self.evaluations += 1
            if self.evaluations == self.interrupt_at:
                raise KeyboardInterrupt
            self.results[descriptor] = self._result(source)
            self.result_refs[descriptor] = self.journal.store(self.results[descriptor])
        return self.results[descriptor], self.result_refs[descriptor]

    def load_snapshots(self, reference):
        self.check_operation()
        return self.snapshots(self.load(reference))

    def snapshots(self, result):
        return {row["case_id"]: [CachedSnapshot(0, row["branch"],
                (row["value"] & ((1 << 64) - 1),) + (0,) * 15)] for row in result["cases"]}

    def checkpoint_budget(self):
        pass

    def check_operation(self):
        pass

    def check(self):
        if self.evaluations >= self.limits.max_evaluations:
            raise SearchStopped("evaluation-budget-reached")


@pytest.fixture
def finite_grammar(monkeypatch):
    def install(*atoms):
        # Supply a closed vocabulary, including the new boundary proposal
        # source. Parsing, scheduling and whole-expression evaluation stay real;
        # boundary generation has separate case-based tests in test_no_llm_space.
        monkeypatch.setattr("taosc_llm.no_llm.space.atoms", lambda *args, **kwargs: atoms)
        monkeypatch.setattr("taosc_llm.no_llm.space._case_boundaries", lambda *args, **kwargs: ())
    return install


class PartitionExecution(FiniteExecution):
    # rax separates the first partition, rbx the complementary equal-size one.
    # rcx completes the latter with one regression; rdx completes the former
    # with two. The always-repair seed has three regressions.
    cases = (
        ((1, 1, 0, 0), "target_crash", True),
        ((1, 0, 1, 0), "target_crash", True),
        ((0, 1, 0, 1), "target_crash", True),
        ((0, 0, 1, 1), "target_crash", True),
        ((0, 0, 1, 0), "normal", True),
        ((0, 0, 0, 1), "normal", True),
        ((0, 0, 0, 1), "normal", True),
    )

    def __init__(self, journal, limits, *, interrupt_at=None):
        super().__init__(journal, limits, interrupt_at=interrupt_at)
        for event in journal.events:
            if event["kind"] == "finite_budget":
                self.evaluations = event["data"]["evaluations"]
            elif event["kind"] == "finite_evaluation":
                reference = event["data"]["result"]
                result = journal.load(reference)
                self.results[result["descriptor"]] = result
                self.result_refs[result["descriptor"]] = reference
        self.elapsed = self.evaluations

    def _result(self, source):
        candidate = parse_candidate("ERM generic", source)
        rows = []
        for index, (values, original, repairable) in enumerate(self.cases):
            registers = tuple(value & ((1 << 64) - 1) for value in values) + (0,) * (16 - len(values))
            branch = evaluate_cached_predicate(candidate.parsed, [CachedSnapshot(0, 0, registers)])[0]
            rows.append({"case_id": f"system:{index}", "domain": "system",
                         "registers": list(registers), "branch": branch,
                         "report": observed_report(original, "normal" if branch == 1 and repairable else original, branch)})
        return {"cases": rows, "predicate": source, "descriptor": candidate.descriptor}

    def snapshots(self, result):
        return {row["case_id"]: [CachedSnapshot(0, row["branch"], tuple(row["registers"]))]
                for row in result["cases"]}

    def check_operation(self):
        if not self.restoring and self.interrupt_at is not None and self.evaluations >= self.interrupt_at:
            self.interrupt_at = None
            raise KeyboardInterrupt

    def check(self):
        self.check_operation()
        super().check()

    def evaluate(self, source):
        self.requests.append(source)
        descriptor = parse_candidate("ERM generic", source).descriptor
        if descriptor not in self.results:
            self.check()
            self.evaluations += 1
            self.elapsed = self.evaluations
            self.journal.append("finite_budget", {"evaluations": self.evaluations})
            self.results[descriptor] = self._result(source)
            reference = self.result_refs[descriptor] = self.journal.store(self.results[descriptor])
            self.journal.append("finite_evaluation", {"result": reference})
        return self.results[descriptor], self.result_refs[descriptor]


class SearchPlanDataset:
    patch_format = "ERM generic"
    dataset_id = "finite-observations"

    def __init__(self, slots=()):
        self.slots = slots

    @contextmanager
    def validation(self, *, check=None):
        if check is not None:
            check()
        yield self

    def observation_plan(self):
        return {"slots": deepcopy(self.slots), "cooccurrence_groups": []}


class ObservationExecution(PartitionExecution):
    # Every GPR collides. Only a captured nullable value can avoid the normal
    # regressions of the always-repair seed; canonical evaluation stays real.
    cases = ((-2, 0, "target_crash"), (2, 0, "target_crash"),
             (0, 0, "normal"), (0, 1, "normal"))

    def __init__(self, journal, limits, *, interrupt_at=None):
        super().__init__(journal, limits, interrupt_at=interrupt_at)
        self.dataset = SearchPlanDataset([{"id": 0, "kind": "global", "width": 8,
                                          "signed": True, "semantic_kind": "scalar", "rva": "0x1000"}])

    def _result(self, source):
        candidate = parse_candidate("ERM generic", source, observation_count=1)
        rows = []
        for index, (value, status, original) in enumerate(self.cases):
            state = CachedSnapshot(0, 0, (0,) * 16, observation_values=(value,),
                                   observation_status=(status,), observation_plan_crc32=123)
            branch = evaluate_cached_predicate(candidate.parsed, [state])[0]
            outcome = "normal" if branch == 1 else original
            rows.append({"case_id": f"system:{index}", "domain": "system", "branch": branch,
                         "value": value, "observation_status": status,
                         "report": observed_report(original, outcome, branch)})
        return {"cases": rows, "predicate": source, "descriptor": candidate.descriptor}

    def snapshots(self, result):
        return {row["case_id"]: [CachedSnapshot(0, row["branch"], (0,) * 16,
                observation_values=(row["value"],), observation_status=(row["observation_status"],),
                observation_plan_crc32=123)] for row in result["cases"]}


def test_stratified_search_selects_actual_guarded_observation_separator(tmp_path):
    limits = SearchLimits(search_policy="stratified-v2", max_atoms=16, max_factors=1,
                          operand_depth=1, beam_width=4, max_evaluations=24)
    with Journal(tmp_path / "search", {"case": "observation-separator"}) as journal:
        backend = ObservationExecution(journal, limits)
        engine = SearchEngine(backend)
        result = engine.run()
        assert "o0" in result["predicate"] and "valid(o0)" in result["predicate"]
        assert result["score"]["covered"] == ["system:0", "system:1"]
        assert result["score"]["branch_regressions"] == []
        actual = backend.load(result["evaluation"])
        assert [row["branch"] for row in actual["cases"]] == [1, 1, 0, 0]
        assert result["clauses"][0]["owners"] == ["system:0", "system:1"]
        assert result["admission"]["status"] == "eligible"


@pytest.mark.parametrize("max_evaluations", [2, 24])
def test_stratified_interrupt_resume_retains_exact_atom_and_admission_order(tmp_path, max_evaluations):
    limits = SearchLimits(search_policy="stratified-v2", max_atoms=16, max_factors=1,
                          operand_depth=1, beam_width=4, max_evaluations=max_evaluations)
    with Journal(tmp_path / "continuous", {"case": "continuous-observations"}) as journal:
        engine = SearchEngine(ObservationExecution(journal, limits))
        expected = engine.run()
        order = list(engine.space.atoms)
        admitted = [journal.load(event["data"]["result"])["descriptor"] for event in journal.events
                    if event["kind"] == "finite_evaluation"]
    output = tmp_path / "resumed"
    identity = {"case": "resumed-observations"}
    with Journal(output, identity) as journal:
        engine = SearchEngine(ObservationExecution(journal, limits, interrupt_at=2))
        assert engine.run()["termination"] == "interrupted"
    previous = {path: path.read_bytes() for path in (output / "segments").iterdir()}
    with Journal(output, identity, resume=True) as journal:
        engine = SearchEngine(ObservationExecution(journal, limits))
        assert list(engine.space.atoms) == order
        result = engine.run()
        assert result["predicate"] == expected["predicate"]
        assert result["clauses"] == expected["clauses"]
        assert result["score"] == expected["score"]
        assert result["budgets"] == expected["budgets"]
        assert result["search_diagnostics"] == expected["search_diagnostics"]
        assert result["termination"] == expected["termination"] == "observed-goals-met"
        assert [journal.load(event["data"]["result"])["descriptor"] for event in journal.events
                if event["kind"] == "finite_evaluation"] == admitted
    assert all(path.read_bytes() == data for path, data in previous.items())


def test_stratified_residual_pool_composes_complementary_observation_clauses(tmp_path):
    class DisjointObservationExecution(ObservationExecution):
        cases = ((-5, 0, "target_crash"), (5, 0, "target_crash"),
                 (-2, 0, "normal"), (0, 0, "normal"), (2, 0, "normal"), (0, 1, "normal"))

    limits = SearchLimits(search_policy="stratified-v2", max_atoms=1, max_factors=1,
                          max_clauses=2, operand_depth=1, beam_width=2, max_evaluations=16)
    with Journal(tmp_path / "search", {"case": "residual-observation-composition"}) as journal:
        backend = DisjointObservationExecution(journal, limits)
        engine = SearchEngine(backend)
        global_atoms = set(engine.space.atoms)
        result = engine.run()
        assert result["score"]["covered"] == ["system:0", "system:1"]
        assert result["score"]["branch_regressions"] == []
        assert len(result["clauses"]) == 2
        assert {tuple(clause["owners"]) for clause in result["clauses"]} == {("system:0",), ("system:1",)}
        assert any(factor not in global_atoms for clause in result["clauses"] for factor in clause["factors"])
        assert all("o0" in factor for clause in result["clauses"] for factor in clause["factors"])


def test_observation_refinement_predictions_cannot_commit_or_drop_an_owner(tmp_path):
    limits = SearchLimits(search_policy="stratified-v2", max_atoms=1, max_factors=2,
                          operand_depth=1, beam_width=4, max_evaluations=24)
    with Journal(tmp_path / "search", {"case": "observation-owner-gate"}) as journal:
        backend = ObservationExecution(journal, limits)
        engine = SearchEngine(backend)
        engine._start_draft("introduce", "system:0")
        engine.state["draft"]["queue"] = [["valid(o0)"]]
        engine._step_draft()
        engine._accept_introduction(engine.state["draft"]["best"])
        owners = engine._required()
        assert owners == frozenset({"system:0", "system:1"})
        engine._start_draft("refine", "system:0", index=0)
        draft = engine.state["draft"]
        requests = list(backend.requests)
        clauses = deepcopy(engine.state["clauses"])
        first = engine._queue(draft)
        assert engine._queue(draft) == first
        assert backend.requests == requests and engine.state["clauses"] == clauses
        # The negative-only cut repairs one immutable owner but loses the other.
        assert not engine._try_refinement(draft, tuple(tuple(row["factors"]) for row in clauses),
                                          ("valid(o0) && o0 < 0",), "not-consumed")
        assert engine._required() == owners and engine.state["clauses"] == clauses


def test_stratified_zero_slot_search_matches_balanced_exactly(tmp_path):
    class ZeroSlotExecution(PartitionExecution):
        def __init__(self, journal, limits):
            super().__init__(journal, limits)
            self.dataset = SearchPlanDataset()

    results, requests = [], []
    for policy in ("balanced", "stratified-v2"):
        limits = SearchLimits(search_policy=policy, max_atoms=16, max_factors=1,
                              operand_depth=1, beam_width=3, max_evaluations=8)
        with Journal(tmp_path / policy, {"case": policy}) as journal:
            backend = ZeroSlotExecution(journal, limits)
            results.append(SearchEngine(backend).run())
            requests.append(backend.requests)
    assert requests[0] == requests[1]
    for key in ("predicate", "clauses", "score", "termination", "evaluation"):
        assert results[0][key] == results[1][key]


class PermanentlyUnrepairedExecution(PartitionExecution):
    cases = (
        ((-2,), "target_crash", True),
        ((-1,), "normal", True),
        ((0,), "normal", True),
        ((1,), "normal", True),
        ((2,), "target_crash", True),
        ((3,), "target_crash", False),
    )


def test_disjoint_crashes_get_separate_immutable_clause_owners(tmp_path):
    limits = SearchLimits(operand_depth=1, max_factors=1, max_atoms=512, beam_width=12)
    with Journal(tmp_path / "search", {"case": "intervals"}) as journal:
        result = SearchEngine(FiniteExecution(journal, limits)).run()
    assert result["termination"] == "observed-goals-met"
    assert result["score"]["branch_regressions"] == []
    assert result["score"]["covered"] == ["system:0", "system:4"]
    assert len(result["clauses"]) == 2
    assert sorted(clause["owners"] for clause in result["clauses"]) == [["system:0"], ["system:4"]]
    assert result["clauses"][1]["prefix"] == [result["clauses"][0]["factors"]]


@pytest.mark.parametrize("max_evaluations", [2, 64])
def test_full_repair_survives_lower_regression_partial_search(tmp_path, max_evaluations):
    # This bounded grammar can isolate the negative target, but cannot express
    # both disjoint intervals without the always-repair seed. The zero-regression
    # partial clause must not replace that proved full repair in the result.
    limits = SearchLimits(max_evaluations=max_evaluations, max_atoms=1,
                          max_factors=1, max_clauses=1, operand_depth=1)
    output = tmp_path / "search"
    identity = {"case": "crash-first", "limit": max_evaluations}
    with Journal(output, identity) as journal:
        backend = FiniteExecution(journal, limits)
        result = SearchEngine(backend).run()
        introductions = [journal.load(event["data"]["state"]) for event in journal.events
                         if event["kind"] == "commit" and event["data"]["operation"] == "introduce"]
        assert any(state["clauses"][0]["owners"] in (["system:0"], ["system:4"])
                   for state in introductions)
        assert result["clauses"][0]["owners"] == ["system:0", "system:4"]
    assert result["score"]["covered"] == ["system:0", "system:4"]
    assert result["score"]["target_failures"] == []
    assert result["score"]["branch_regressions"] == ["system:1", "system:2", "system:3"]
    before = {path: path.read_bytes() for path in (output / "segments").iterdir()}
    with Journal(output, identity, resume=True) as journal:
        backend = FiniteExecution(journal, limits)
        backend.evaluations = limits.max_evaluations
        resumed = SearchEngine(backend).run()
        assert backend.requests == []
        assert resumed["clauses"] == result["clauses"]
        assert resumed["score"] == result["score"]
    assert all(path.read_bytes() == contents for path, contents in before.items())


@pytest.mark.parametrize("max_evaluations", [2, 64])
def test_partial_archive_keeps_higher_coverage_with_permanent_residual(
        tmp_path, finite_grammar, max_evaluations):
    finite_grammar("rax < -1")
    limits = SearchLimits(max_evaluations=max_evaluations, max_clauses=1,
                          max_factors=1, operand_depth=1, beam_width=4)
    output = tmp_path / "search"
    identity = {"case": "partial-crash-first", "budget": max_evaluations}
    with Journal(output, identity) as journal:
        backend = PermanentlyUnrepairedExecution(journal, limits)
        engine = SearchEngine(backend)
        result = engine.run()
        assert result["score"]["covered"] == ["system:0", "system:4"]
        assert result["score"]["branch_regressions"] == ["system:1", "system:2", "system:3"]
        assert result["score"]["unresolved_targets"] == ["system:5"]
        assert result["score"]["target_failures"] == ["system:5"]
        assert result["clauses"][0]["owners"] == ["system:0", "system:4"]
        assert any(state["clauses"] and state["clauses"][0]["owners"] == ["system:0"]
                   for state in (journal.load(event["data"]["state"]) for event in journal.events
                                 if event["kind"] == "commit"))
        requests, spent = list(backend.requests), backend.evaluations
        assert engine.result()["score"] == result["score"]
        assert backend.requests == requests
    prior = {path: path.read_bytes() for path in (output / "segments").iterdir()}
    with Journal(output, identity, resume=True) as journal:
        backend = PermanentlyUnrepairedExecution(journal, limits)
        resumed = SearchEngine(backend).run()
        assert backend.requests == []
        assert backend.evaluations == spent
        assert resumed["clauses"] == result["clauses"]
        assert resumed["score"] == result["score"]
        assert resumed["termination"] == result["termination"]
    assert all(path.read_bytes() == contents for path, contents in prior.items())


@pytest.mark.parametrize("first_branch_can_finish", [False, True])
def test_equal_count_partitions_escape_stuck_or_full_first_decomposition(
        tmp_path, finite_grammar, first_branch_can_finish):
    atoms = ("rax == 1", "rbx == 1", "rcx == 1")
    if first_branch_can_finish:
        atoms += ("rdx == 1",)
    finite_grammar(*atoms)
    limits = SearchLimits(max_evaluations=128, max_clauses=2, max_factors=1,
                          operand_depth=1, beam_width=12)
    with Journal(tmp_path / "search", {"case": "partitions", "full": first_branch_can_finish}) as journal:
        backend = PartitionExecution(journal, limits)
        result = SearchEngine(backend).run()
        states = [journal.load(event["data"]["state"]) for event in journal.events
                  if event["kind"] == "commit"]
        assert any(state["clauses"] and state["clauses"][0]["owners"] == ["system:0", "system:1"]
                   for state in states)
        if first_branch_can_finish:
            assert any(all(row["report"]["candidate"]["outcome"] == "normal"
                           for row in evaluated["cases"][:4])
                       and [row["case_id"] for row in evaluated["cases"][4:] if row["branch"] == 1]
                       == ["system:5", "system:6"]
                       for evaluated in backend.results.values())
        # Actual execution of the initial always-repair expression is a valid
        # but worse answer, not a permanent all-target owner assignment.
        seed = next(value for value in backend.results.values()
                    if all(row["branch"] == 1 for row in value["cases"]))
        assert all(row["report"]["candidate"]["outcome"] == "normal" for row in seed["cases"])
        assert result["score"]["covered"] == ["system:0", "system:1", "system:2", "system:3"]
        assert result["score"]["branch_regressions"] == ["system:4"]
        assert result["score"]["unresolved_targets"] == []
        assert sorted(clause["owners"] for clause in result["clauses"]) == [
            ["system:0", "system:2"], ["system:1", "system:3"]]
        assert result["clauses"][1]["prefix"] == [result["clauses"][0]["factors"]]
        evaluated = backend.load(result["evaluation"])
        assert evaluated["predicate"] == result["predicate"]
        assert result["termination"] in {"bounded-search-exhausted", "evaluation-budget-reached"}


def test_scheduled_partitions_resume_without_rewriting_or_resetting_budget(tmp_path, finite_grammar):
    finite_grammar("rax == 1", "rbx == 1", "rcx == 1", "rdx == 1")
    limits = SearchLimits(max_evaluations=128, max_clauses=2, max_factors=1,
                          operand_depth=1, beam_width=12)
    with Journal(tmp_path / "continuous", {"case": "continuous-partitions"}) as journal:
        uninterrupted = SearchEngine(PartitionExecution(journal, limits)).run()
    output = tmp_path / "interrupted"
    identity = {"case": "resumed-partitions"}
    with Journal(output, identity) as journal:
        backend = PartitionExecution(journal, limits, interrupt_at=3)
        engine = SearchEngine(backend)
        interrupted = engine.run()
        assert interrupted["termination"] == "interrupted"
        assert engine.state["pending"]
        spent = backend.evaluations
        visited = {key: dict(engine.state[key]) for key in ("visited_branches", "visited_work")}
        for saved in visited.values():
            assert saved
            assert all(len(bytes.fromhex(key)) == 32 for key in saved)
    prior = {path: path.read_bytes() for path in (output / "segments").iterdir()}
    with Journal(output, identity, resume=True) as journal:
        backend = PartitionExecution(journal, limits)
        assert backend.evaluations == spent
        restored = SearchEngine(backend)
        assert restored.state["pending"]
        assert all(restored.state[key] == saved for key, saved in visited.items())
        result = restored.run()
        assert result["score"] == uninterrupted["score"]
        assert result["predicate"] == uninterrupted["predicate"]
        assert result["clauses"] == uninterrupted["clauses"]
        assert result["termination"] == uninterrupted["termination"]
        assert result["budgets"]["evaluations"] == uninterrupted["budgets"]["evaluations"]
        assert backend.evaluations >= spent
    assert all(path.read_bytes() == contents for path, contents in prior.items())


def test_branch_retention_keeps_lexical_owner_tie_order(tmp_path):
    with Journal(tmp_path / "search", {"case": "lexical-branch-tie"}) as journal:
        engine = SearchEngine(FiniteExecution(journal, SearchLimits(beam_width=2)))
        # Equal scores and costs, but distinct proof partitions. This fixture's
        # digest order deliberately reverses the canonical owner order.
        def branch(owner):
            return {**engine._branch(), "clauses": [{"factors": ["rax != 0"], "owners": [owner],
                                                     "prefix": [], "introduced_factors": ["rax != 0"]}]}

        first, second = branch("system:0"), branch("system:4")
        assert engine._branch_key(second) < engine._branch_key(first)
        engine._retain(second)
        engine._retain(first)
        assert engine.state["pending"] == [first]


def test_archived_result_checkpoint_requires_introduction_proof(tmp_path):
    limits = SearchLimits(max_evaluations=1, operand_depth=1)
    output = tmp_path / "search"
    identity = {"case": "full-repair-proof"}
    with Journal(output, identity) as journal:
        engine = SearchEngine(FiniteExecution(journal, limits))
        engine._start_draft("introduce", "system:0")
        engine._step_draft()
        engine.state["best_result"]["clauses"][0]["owners"] = ["system:0"]
        engine._save()
    with Journal(output, identity, resume=True) as journal:
        with pytest.raises(ValueError, match="introduction does not establish owners"):
            SearchEngine(FiniteExecution(journal, limits))


@pytest.mark.parametrize("location", ["archive", "pending"])
@pytest.mark.parametrize("corruption", ["none", "owners", "witnesses", "evaluation", "predicate", "program"])
def test_resume_authenticates_archive_and_scheduled_branch_proofs(tmp_path, location, corruption):
    limits = SearchLimits(max_evaluations=1, operand_depth=1)
    output = tmp_path / "search"
    identity = {"case": "forged-proof", "location": location, "corruption": corruption}
    with Journal(output, identity) as journal:
        backend = FiniteExecution(journal, limits)
        engine = SearchEngine(backend)
        engine._start_draft("introduce", "system:0")
        engine._step_draft()
        if location == "archive":
            saved = engine.state["best_result"]
        else:
            # This is a genuinely executed introduction with valid immutable
            # proofs, independent of whichever branch is currently scheduled.
            saved = engine._branch()
            saved.update(clauses=deepcopy(engine.state["best_result"]["clauses"]),
                         evaluation=engine.state["best_result"]["evaluation"], draft=None)
            engine.state["pending"].append(saved)
        if corruption == "owners":
            saved["clauses"][0]["owners"] = ["system:1"]
        elif corruption == "witnesses":
            saved["clauses"][0]["witnesses"] = {}
        elif corruption == "evaluation":
            saved["evaluation"] = backend.baseline_ref
        elif corruption == "predicate":
            if location == "archive":
                saved["predicate"] = "rax == 0"
            else:
                saved["clauses"][0]["factors"] = ["rax == 0"]
        elif corruption == "program":
            if location == "archive":
                saved["program"] = [["rax == 0"]]
            else:
                saved["clauses"] = []
        engine._save()
    with Journal(output, identity, resume=True) as journal:
        if corruption == "none":
            restored = SearchEngine(FiniteExecution(journal, limits))
            assert restored.state["best_result"]["clauses"][0]["owners"] == ["system:0", "system:4"]
            if location == "pending":
                assert restored.state["pending"][0]["clauses"][0]["owners"] == ["system:0", "system:4"]
        else:
            with pytest.raises(ValueError):
                SearchEngine(FiniteExecution(journal, limits))


@pytest.mark.parametrize("reason", ["unsupported-external-state", "timeout"])
@pytest.mark.parametrize("target_outcome", ["normal", "other_crash", "unknown"])
def test_ignored_normals_do_not_veto_evaluated_archive_or_resume(tmp_path, reason, target_outcome):
    class IgnoredExecution(FiniteExecution):
        def _result(self, source):
            result = super()._result(source)
            if source != "0":
                for row in result["cases"]:
                    report = row["report"]
                    if report["original_baseline"]["outcome"] == "normal":
                        report["candidate"].update(outcome="unknown", reason=reason, capture={"status": "unavailable"})
                        report["activation"]["status"] = "unknown"
                        report["branch_comparison"]["status"] = "unavailable"
                    else:
                        report["candidate"]["outcome"] = target_outcome
            return result

    limits = SearchLimits(max_evaluations=1, operand_depth=1)
    output = tmp_path / "search"
    identity = {"case": "ignored-archive", "reason": reason, "target": target_outcome}
    with Journal(output, identity) as journal:
        engine = SearchEngine(IgnoredExecution(journal, limits))
        result = engine.run()
        evidence = journal.load(result["evaluation"])
        assert result["predicate"] == evidence["predicate"]
        assert parse_candidate("ERM generic", result["predicate"]).expression == "(1)"
        assert result["objective"] == selection_objective(evidence)
        if target_outcome == "normal":
            assert result["clauses"][0]["owners"] == ["system:0", "system:4"]
        else:
            assert engine.state["clauses"] == []
            assert result["clauses"] == []
            assert result["score"]["covered"] == []
    prior = {path: path.read_bytes() for folder in ("segments", "payloads")
             for path in (output / folder).iterdir()}
    with Journal(output, identity, resume=True) as journal:
        backend = IgnoredExecution(journal, limits)
        backend.evaluations = 1
        restored = SearchEngine(backend)
        resumed = restored.run()
        assert backend.requests == []
        assert resumed["predicate"] == result["predicate"]
        assert resumed["evaluation"] == result["evaluation"]
        assert resumed["clauses"] == result["clauses"]
        assert resumed["objective"] == result["objective"]
    assert all(path.read_bytes() == data for path, data in prior.items())


def test_refinement_retains_real_owners_without_all_normal_evidence(tmp_path):
    atom = "rax * rax >= 4"

    class RefinementExecution(FiniteExecution):
        def _result(self, source):
            result = super()._result(source)
            if atom in source:
                report = result["cases"][1]["report"]
                report["candidate"].update(outcome="unknown", reason="timeout", capture={"status": "unavailable"})
                report["activation"]["status"] = "unknown"
                report["branch_comparison"]["status"] = "unavailable"
            return result

    limits = SearchLimits(operand_depth=1)
    output = tmp_path / "search"
    identity = {"case": "refinement-ignored-normal"}
    with Journal(output, identity) as journal:
        engine = SearchEngine(RefinementExecution(journal, limits))
        engine._start_draft("introduce", "system:0")
        engine._step_draft()
        engine._accept_introduction(engine.state["draft"]["best"])
        engine._start_draft("refine", "system:0", index=0)
        engine.state["draft"]["queue"] = [[atom]]
        engine._step_draft()
        assert sum(atom in source for source in engine.backend.requests) == 1
        assert engine.state["clauses"][0]["factors"] == [atom]
        assert engine._required() == {"system:0", "system:4"}
        assert engine.state["best_result"]["clauses"][0]["refinement"]
        engine._authenticate_best()
    with Journal(output, identity, resume=True) as journal:
        restored = SearchEngine(RefinementExecution(journal, limits))
        assert restored._required() == {"system:0", "system:4"}
        assert restored.best_score.regressions == set()
        assert restored.best_score.ignored == {"system:1": "timeout"}


def test_unknown_disappearance_does_not_improve_archive(tmp_path):
    limits = SearchLimits(operand_depth=1)
    with Journal(tmp_path / "search", {"case": "unknown-tie"}) as journal:
        backend = FiniteExecution(journal, limits)
        engine = SearchEngine(backend)
        engine._run(((),))
        first = deepcopy(engine.state["best_result"])
        candidate = backend._result("rax != 0")
        candidate["cases"][2]["report"]["candidate"].update(outcome="unknown", capture={"status": "unavailable"})
        candidate["cases"][2]["report"]["activation"]["status"] = "unknown"
        candidate["cases"][2]["report"]["branch_comparison"]["status"] = "unavailable"
        previous = selection_case_sets(engine.best_evaluation)
        after = selection_case_sets(candidate)
        assert compare_selection(previous, after)[0] is False
        score = type(engine.best_score).from_evaluation(engine.population, candidate)
        engine._archive((("rax != 0",),), candidate, score, journal.store(candidate))
        assert engine.state["best_result"] == first


def test_interrupted_search_resumes_without_rewriting_prior_evidence(tmp_path):
    limits = SearchLimits(operand_depth=1, max_factors=1, max_atoms=512)
    output = tmp_path / "search"
    identity = {"case": "resume-intervals"}
    with Journal(output, identity) as journal:
        interrupted = SearchEngine(FiniteExecution(journal, limits, interrupt_at=2)).run()
    assert interrupted["termination"] == "interrupted"
    prior = {path: path.read_bytes() for path in (output / "segments").iterdir()}
    with Journal(output, identity, resume=True) as journal:
        completed = SearchEngine(FiniteExecution(journal, limits)).run()
    assert completed["termination"] == "observed-goals-met"
    assert completed["score"]["branch_regressions"] == []
    assert all(path.read_bytes() == contents for path, contents in prior.items())


def test_resume_retains_uncommitted_capture_revision_and_atom_order(tmp_path, monkeypatch):
    limits = SearchLimits(operand_depth=1, max_factors=1, max_atoms=512)
    output = tmp_path / "search"
    identity = {"case": "new-visit-state"}
    probe = (("rax == 23",),)
    with Journal(output, identity) as journal:
        backend = FiniteExecution(journal, limits)
        engine = SearchEngine(backend)
        engine._save()
        older = next(e["data"]["state"] for e in reversed(journal.events) if e["kind"] == "checkpoint")
        # A divergent real representative may expose a different later state.
        # It must survive restart even when that proposal never became incumbent.
        backend.values = (-19, -1, 0, 1, 23)
        reference = engine._run((("rax < 0",),)).reference
        engine._save()
        latest = next(e["data"]["state"] for e in reversed(journal.events) if e["kind"] == "checkpoint")
        expected = engine.space.predict(probe)
        membership = engine.space.branch_membership(probe)
        ordered_atoms = engine.space.atoms
        assert engine.state["clauses"] == []
    with Journal(output, identity, resume=True) as journal:
        backend = FiniteExecution(journal, limits)
        load = journal.load
        loaded = []

        def track_load(ref):
            loaded.append(ref)
            return load(ref)

        monkeypatch.setattr(journal, "load", track_load)
        restored = SearchEngine(backend)
        assert older not in loaded
        assert loaded.count(latest) == 1
        assert reference in loaded
        assert restored.space.predict(probe) == expected
        assert restored.space.branch_membership(probe) == membership
        assert restored.space.atoms == ordered_atoms
        assert restored.state["clauses"] == []


class NoRepairExecution(FiniteExecution):
    def _result(self, source):
        result = super()._result(source)
        for row in result["cases"]:
            row["report"]["candidate"]["outcome"] = row["report"]["original_baseline"]["outcome"]
        return result


def test_budget_stop_has_no_fabricated_incumbent(tmp_path):
    limits = SearchLimits(max_evaluations=1, operand_depth=1)
    with Journal(tmp_path / "search", {"case": "budget"}) as journal:
        result = SearchEngine(NoRepairExecution(journal, limits)).run()
    assert result["termination"] == "evaluation-budget-reached"
    assert result["predicate"] is not None
    assert result["clauses"] == []
    assert result["score"]["target_failures"] == ["system:0", "system:4"]


class DeadlineExecution(FiniteExecution):
    cancelled = False

    def check_operation(self):
        if self.cancelled:
            raise SearchStopped("interrupted")
        if not self.restoring and self.elapsed >= self.limits.timeout:
            raise SearchStopped("wall-time-reached")

    def check(self):
        self.check_operation()
        super().check()


@pytest.mark.parametrize("boundary", ["wall", "evaluations"])
def test_budget_finalizes_only_proved_best_without_new_execution(tmp_path, boundary):
    limits = SearchLimits(max_evaluations=1, operand_depth=1)
    output = tmp_path / "search"
    identity = {"case": "proved-budget", "boundary": boundary}
    with Journal(output, identity) as journal:
        backend = DeadlineExecution(journal, limits)
        engine = SearchEngine(backend)
        engine._start_draft("introduce", "system:0")
        engine._step_draft()  # actual always-jump repairs, but three regressions
        assert engine.state["draft"]["best"] is not None
        assert engine.state["clauses"] == []
        if boundary == "wall":
            backend.elapsed = limits.timeout
        requests = list(backend.requests)
        result = engine.run()
        assert backend.requests == requests
        assert backend.evaluations == 1
    assert result["termination"] == ("wall-time-reached" if boundary == "wall" else "evaluation-budget-reached")
    assert result["score"]["covered"] == ["system:0", "system:4"]
    assert result["score"]["branch_regressions"] == ["system:1", "system:2", "system:3"]
    assert result["clauses"][0]["owners"] == ["system:0", "system:4"]
    assert result["verified"] is False
    with Journal(output, identity, resume=True) as journal:
        backend = DeadlineExecution(journal, limits)
        with backend.restoration():
            restored = SearchEngine(backend)
        assert restored.result()["clauses"] == result["clauses"]
        assert restored.result()["evaluation"] == result["evaluation"]


def test_cancellation_never_promotes_a_proved_draft(tmp_path):
    limits = SearchLimits(max_evaluations=1, operand_depth=1)
    with Journal(tmp_path / "search", {"case": "cancel-proved"}) as journal:
        backend = DeadlineExecution(journal, limits)
        engine = SearchEngine(backend)
        engine._start_draft("introduce", "system:0")
        engine._step_draft()
        assert engine.state["draft"]["best"] is not None
        backend.cancelled = True
        result = engine.run()
        assert result["termination"] == "interrupted"
        assert result["predicate"] is None
        assert engine.state["draft"]["best"] is not None
        assert not any(event["kind"] == "commit" for event in journal.events)


@pytest.mark.parametrize("corruption", ["owners", "witnesses", "evaluation"])
def test_budget_finalization_reauthenticates_archived_proof(tmp_path, corruption):
    limits = SearchLimits(max_evaluations=1, operand_depth=1)
    with Journal(tmp_path / "search", {"case": "invalid-best", "field": corruption}) as journal:
        backend = DeadlineExecution(journal, limits)
        engine = SearchEngine(backend)
        engine._start_draft("introduce", "system:0")
        engine._step_draft()
        saved = engine.state["best_result"]
        if corruption == "owners":
            saved["clauses"][0]["owners"] = ["system:1"]
        elif corruption == "witnesses":
            saved["clauses"][0]["witnesses"] = {}
        else:
            saved["evaluation"] = backend.baseline_ref
        requests = list(backend.requests)
        with pytest.raises(ValueError):
            engine.run()
        assert backend.requests == requests
        assert engine.state["clauses"] == []
        assert not any(event["kind"] == "commit" for event in journal.events)


def test_resume_finalizes_durable_best_without_execution(tmp_path):
    limits = SearchLimits(max_evaluations=1, operand_depth=1)
    output = tmp_path / "search"
    identity = {"case": "resume-proved-draft"}
    with Journal(output, identity) as journal:
        engine = SearchEngine(DeadlineExecution(journal, limits))
        engine._start_draft("introduce", "system:0")
        engine._step_draft()
        reference = engine.state["draft"]["best"]["evaluation"]
    with Journal(output, identity, resume=True) as journal:
        backend = DeadlineExecution(journal, limits)
        backend.evaluations = 1  # restored reserved evaluation in the host adapter
        engine = SearchEngine(backend)
        result = engine.run()
        assert result["termination"] == "evaluation-budget-reached"
        assert result["evaluation"] == reference
        assert result["clauses"][0]["owners"] == ["system:0", "system:4"]
        assert backend.requests == []


def test_cancellation_during_budget_revalidation_never_commits(tmp_path, monkeypatch):
    limits = SearchLimits(max_evaluations=1, operand_depth=1)
    with Journal(tmp_path / "search", {"case": "cancel-revalidation"}) as journal:
        backend = DeadlineExecution(journal, limits)
        engine = SearchEngine(backend)
        engine._start_draft("introduce", "system:0")
        engine._step_draft()
        load = backend.load

        def cancel_on_restore(reference):
            result = load(reference)
            if backend.restoring:
                backend.cancelled = True
            return result

        monkeypatch.setattr(backend, "load", cancel_on_restore)
        result = engine.run()
        assert result["termination"] == "interrupted"
        assert result["clauses"] == []
        assert not any(event["kind"] == "commit" for event in journal.events)


class UnavailableAnchorExecution(FiniteExecution):
    anchor_outcome = "unknown"

    def _result(self, source):
        result = super()._result(source)
        row = result["cases"][0]
        row.update(case_id="function:0", domain="function")
        if source != "0":
            row["report"]["candidate"] = {"outcome": self.anchor_outcome, "reason": "offline-divergence"}
        return result


@pytest.mark.parametrize("anchor_outcome", ["unknown", "target_crash"])
def test_unrepairable_first_anchor_does_not_veto_other_validated_repairs(tmp_path, anchor_outcome):
    limits = SearchLimits(max_evaluations=1, operand_depth=1)
    with Journal(tmp_path / "search", {"case": "unrepairable-anchor", "outcome": anchor_outcome}) as journal:
        backend = UnavailableAnchorExecution(journal, limits)
        backend.anchor_outcome = anchor_outcome
        engine = SearchEngine(backend)
        engine._start_draft("introduce", "function:0")
        draft = engine.state["draft"]
        assert engine._rank(("rax > 1",), draft) is not None
        result = engine.run()
    assert result["termination"] == "evaluation-budget-reached"
    assert result["clauses"][0]["owners"] == ["system:4"]
    assert result["score"]["covered"] == ["system:4"]
    assert result["score"]["unresolved_targets"] == ["function:0"]
    if anchor_outcome == "unknown":
        assert result["score"]["ignored"] == {"function:0": "offline-divergence"}
        assert result["score"]["coverage"] == "partial"
    else:
        assert result["score"]["target_failures"] == ["function:0"]
        assert result["score"]["ignored"] == {}
    assert result["score"]["domains"]["function"]["target_cases"] == 1


def test_budget_promotion_keeps_baseline_gaps_visible(tmp_path):
    limits = SearchLimits(max_evaluations=1, operand_depth=1)
    with Journal(tmp_path / "search", {"case": "gap-promotion"}) as journal:
        backend = FiniteExecution(journal, limits)
        baseline = backend.load(backend.baseline_ref)
        baseline["cases"][1]["report"]["original_baseline"]["outcome"] = "unknown"
        backend.baseline_ref = journal.store(baseline)
        result = SearchEngine(backend).run()
    assert result["clauses"]
    assert result["termination"] == "evaluation-budget-reached"
    assert result["population"]["system:1"]["label"] == "unknown"
    assert result["score"]["domains"]["system"]["baseline_gaps"] == 1
    assert result["score"]["coverage"] == "partial"


@pytest.mark.parametrize("width", [3, 8, 12])
def test_shortlist_matches_ordered_full_vector_ranking(tmp_path, finite_grammar, monkeypatch, width):
    atoms = ("rax >= 2", "rax <= -2", "rax > 0", "rax == 2", "rax == -2", "rax < 0",
             "rax <= 0", "rax >= 0", "rax / rax", "rax != 0", "1 / (rax + 2)")
    finite_grammar(*atoms)
    limits = SearchLimits(beam_width=width, search_policy="baseline")
    with Journal(tmp_path / "search", {"case": "ranking-equivalence"}) as journal:
        backend = FiniteExecution(journal, limits)
        engine = SearchEngine(backend)
        observed = backend.snapshots(engine.baseline)
        engine.space.update({"system:3": observed["system:3"] + observed["system:2"], "empty": []})
        draft = {"kind": "introduce", "beam": [[]], "seen": [["rax > 0"]]}
        ranks, signatures = {}, {}
        for atom in atoms:
            vectors = engine.space.predict(((atom,),))
            fired = {case for case, trace in vectors.items() if 1 in trace and 2 not in trace}
            trapped = {case for case, trace in vectors.items() if 2 in trace}
            covered = fired & engine.population.crashes
            rank = (len(fired & engine.population.normals), -len(covered), len(trapped),
                    len(atom.encode("utf-8")) + 5, (atom,))
            assert engine._rank((atom,), draft) == (rank if covered else None)
            if covered and [atom] not in draft["seen"]:
                ranks[atom] = rank
                signatures[atom] = {(case, branch) for case, trace in vectors.items() for branch in trace}

        expected, represented = [], []
        for turn in range(min(width, len(ranks))):
            remaining = [atom for atom in ranks if atom not in expected]
            choices = [atom for atom in remaining if signatures[atom] not in represented] or remaining
            if turn % 3 == 0:
                chosen = min(choices, key=lambda atom: (ranks[atom][1], ranks[atom][0], ranks[atom][2:]))
            elif turn % 3 == 1:
                chosen = min(choices, key=ranks.__getitem__)
            else:
                chosen = min(choices, key=lambda atom: (
                    -min(len(signatures[atom] ^ other) for other in represented), ranks[atom]))
            expected.append(chosen)
            represented.append(signatures[chosen])

        def unexpected(*args, **kwargs):
            raise AssertionError("ranking must not reconstruct full vectors")

        monkeypatch.setattr(engine.space, "predict", unexpected)
        assert engine._queue(draft) == [[atom] for atom in expected]
        assert engine._queue(draft) == [[atom] for atom in expected]


def test_exhausted_population_does_not_cycle_cached_evaluations(tmp_path):
    limits = SearchLimits(operand_depth=1, max_atoms=32, max_factors=2, beam_width=3)
    with Journal(tmp_path / "search", {"case": "exhaustion"}) as journal:
        backend = NoRepairExecution(journal, limits)
        result = SearchEngine(backend).run()
        assert result["termination"] == "bounded-search-exhausted"
        assert result["score"]["unresolved_targets"] == ["system:0", "system:4"]
        assert len(backend.requests) == backend.evaluations


def test_new_capture_revision_reopens_frontier_and_cached_capture_cannot_rewind_it(tmp_path):
    limits = SearchLimits(operand_depth=1, max_atoms=32, max_factors=1)
    output = tmp_path / "search"
    identity = {"case": "frontier-revision"}
    with Journal(output, identity) as journal:
        backend = NoRepairExecution(journal, limits)
        engine = SearchEngine(backend)
        engine._start_draft("introduce", "system:0")
        engine._run((("rax < 0",),))
        backend.values = (-19, -1, 0, 1, 23)
        engine._run((("rax > 0",),))
        assert engine.state["prediction_revision"] == 1
        engine._end_draft()
        assert engine.state["draft"] is not None
        assert engine.state["draft"]["prediction_revision"] == 1
        assert engine.state["blocked"] == []
        engine._run((("rax < 0",),))  # cached older descriptor
        assert engine.space.predict((("rax == 23",),))["system:4"] == (1,)
        assert engine.state["prediction_revision"] == 1
        engine._save()
    with Journal(output, identity, resume=True) as journal:
        restored = SearchEngine(NoRepairExecution(journal, limits))
        assert restored.state["prediction_revision"] == 1
        assert restored.space.predict((("rax == 23",),))["system:4"] == (1,)
        restored._end_draft()
        assert restored.state["draft"] is None
        assert restored.state["blocked"] == ["system:0", "system:4"]


class OutsideTrapExecution(FiniteExecution):
    trap_domain = "system"

    def _result(self, source):
        result = super()._result(source)
        branch = 0 if source == "0" else 2
        report = observed_report("other_crash", "other_crash", branch)
        if branch == 2:
            # The repair hit does not cancel a trap at a later visit.
            report["activation"].update(repair_hits=1, trap_hits=1)
        result["cases"].append({
            "case_id": self.trap_domain + ":99", "domain": self.trap_domain,
            "value": 9, "branch": branch, "branches": [0] if branch == 0 else [1, 2],
            "report": report})
        return result


@pytest.mark.parametrize("domain", ["system", "function"])
def test_all_unsafe_results_have_no_final_candidate_even_with_valid_working_owners(tmp_path, domain):
    limits = SearchLimits(max_evaluations=4, max_factors=1, operand_depth=1, beam_width=2)
    with Journal(tmp_path / "search", {"case": "all-trapped", "domain": domain}) as journal:
        class TrapExecution(OutsideTrapExecution):
            trap_domain = domain

        engine = SearchEngine(TrapExecution(journal, limits))
        engine._start_draft("introduce", "system:0")
        engine.state["draft"]["queue"] = [["rax < -1"]]
        engine._step_draft()
        result = engine.run()
        assert engine.population.cases[domain + ":99"]["label"] == "excluded"
        assert any(journal.load(event["data"]["state"])["clauses"]
                   for event in journal.events if event["kind"] == "commit")
        assert engine.state["best_result"] is None
        assert result["predicate"] is None
        assert result["program"] == result["clauses"] == []
        assert result["publication_status"] == "no_candidate"
        assert result["admission"]["status"] == "not_evaluated"


def test_unsafe_better_target_objective_preserves_eligible_incumbent(tmp_path):
    from taosc_llm.no_llm.score import Score

    with Journal(tmp_path / "search", {"case": "unsafe-better"}) as journal:
        engine = SearchEngine(FiniteExecution(journal, SearchLimits(operand_depth=1)))
        engine._run((("rax < -1",),))
        saved = deepcopy(engine.state["best_result"])
        unsafe = engine.backend._result("(1)")
        unsafe["cases"][1]["report"]["activation"]["status"] = "trapped"
        score = Score.from_evaluation(engine.population, unsafe)
        assert len(score.target_failures) < len(engine.best_score.target_failures)
        engine._archive(((),), unsafe, score, journal.store(unsafe))
        assert engine.state["best_result"] == saved
        assert engine.result()["evaluation"] == saved["evaluation"]


def test_new_incumbent_trap_evidence_revokes_final_selection(tmp_path):
    from taosc_llm.no_llm.score import Score

    with Journal(tmp_path / "search", {"case": "new-incumbent-trap"}) as journal:
        engine = SearchEngine(FiniteExecution(journal, SearchLimits(operand_depth=1)))
        evaluated = engine._run((("rax < -1",),)).result
        unsafe = deepcopy(evaluated)
        unsafe["cases"][1]["report"]["activation"]["status"] = "trapped"
        engine._archive((("rax < -1",),), unsafe,
                        Score.from_evaluation(engine.population, unsafe), journal.store(unsafe))
        assert engine.state["best_result"] is None
        assert engine.best_sets is None
        assert engine.result()["predicate"] is None
        assert engine.result()["publication_status"] == "no_candidate"


@pytest.mark.parametrize("search_policy", ["balanced", "composed", "adaptive"])
def test_guard_first_search_retains_dangerous_atom_and_selects_eligible_composition(
        tmp_path, finite_grammar, search_policy):
    guard, dangerous = "rax != 0", "1 / rax != 0"
    finite_grammar(guard, dangerous)

    class DivisionExecution(PartitionExecution):
        cases = (((1,), "target_crash", True), ((0,), "normal", True), ((2,), "normal", True))

    limits = SearchLimits(max_evaluations=24, max_clauses=1, max_factors=2,
                          operand_depth=1, beam_width=4, search_policy=search_policy)
    with Journal(tmp_path / "search", {"case": "guarded-division"}) as journal:
        backend = DivisionExecution(journal, limits)
        engine = SearchEngine(backend)
        # Standalone danger and guard-after-danger are genuinely evaluated and
        # rejected, not removed from the atom pool or rewritten into safety.
        engine._run(((dangerous,),))
        engine._run(((dangerous, guard),))
        assert engine.state["best_result"] is None
        assert dangerous in engine.space.atoms
        result = engine.run()
        assert result["program"] == [[guard, dangerous]]
        assert result["score"]["covered"] == ["system:0"]
        assert result["score"]["branch_regressions"] == []
        assert result["score"]["selection"]["predicate_traps"] == []
        assert result["admission"]["status"] == "eligible"
        assert backend.evaluations <= limits.max_evaluations
        assert dangerous in engine.space.atoms


@pytest.mark.parametrize("stored_claim", ["eligible", "published"])
def test_resume_rechecks_saved_archive_evaluation_despite_eligible_scalars(tmp_path, stored_claim):
    output = tmp_path / "search"
    identity = {"case": "forged-final-admission", "claim": stored_claim}
    limits = SearchLimits(operand_depth=1)
    with Journal(output, identity) as journal:
        engine = SearchEngine(FiniteExecution(journal, limits))
        evaluated = engine._run((("rax < -1",),)).result
        unsafe = deepcopy(evaluated)
        unsafe["cases"][1]["report"]["activation"]["status"] = "trapped"
        saved = engine.state["best_result"]
        saved.update(evaluation=journal.store(unsafe),
                     admission={"status": "eligible", "predicate_traps": 0, "trap_cases": []},
                     score={"selection": {"predicate_traps": []}}, publication_status=stored_claim)
        engine._save()
        journal.append("publication", {"predicate": saved["predicate"],
                                       "record": journal.store({"candidate": {"status": "published"}})})
    with Journal(output, identity, resume=True) as journal:
        with pytest.raises(ValueError, match="checkpoint archive rejected predicate trap"):
            SearchEngine(FiniteExecution(journal, limits))


def test_budget_promotion_cannot_replace_an_existing_owner(tmp_path):
    limits = SearchLimits(operand_depth=1)
    with Journal(tmp_path / "search", {"case": "owner-preservation"}) as journal:
        engine = SearchEngine(FiniteExecution(journal, limits))
        engine._start_draft("introduce", "system:0")
        draft = engine.state["draft"]
        draft["queue"] = [["rax < -1"]]
        engine._step_draft()
        assert engine._required() == frozenset({"system:0"})
        engine.space.update({"system:0": []})
        assert engine._required() == frozenset({"system:0"})
        # Losing the latest capture cannot erase stable prediction evidence or
        # discharge an actual immutable owner obligation.
        # This is a real repair of system:4, but not an owner-preserving global
        # introduction. Reusing its evidence cannot discharge system:0.
        reference = engine._run((("rax > 1",),)).reference
        best = {"factors": ["rax > 1"], "evaluation": reference,
                "owners": ["system:4"], "witnesses": {"system:4": {"hit": 0, "prefix_branch": 0, "branch": 1}}}
        with pytest.raises(ValueError, match="does not establish owners"):
            with engine.backend.restoration():
                engine._accept_introduction(best)
        assert engine._required() == frozenset({"system:0"})


class EarlyNarrowingExecution(PartitionExecution):
    cases = (
        ((1, 1, 1), "target_crash", True),
        ((2, 2, 2), "target_crash", False),
        ((1, 0, 1), "normal", True),
        ((1, 1, 0), "normal", True),
    )
    residual_outcome = "target_crash"

    def _result(self, source):
        result = super()._result(source)
        if source != "0" and self.residual_outcome == "unknown":
            report = result["cases"][1]["report"]
            report["candidate"].update(outcome="unknown", reason="offline-divergence")
            report["activation"]["status"] = "unknown"
        return result


def seed_broad_owner(engine):
    # A proved branch with an immutable partial owner, rather than an offline
    # claim that union coverage or an unknown remaining target was repaired.
    engine._start_draft("introduce", "system:0")
    engine._step_draft()
    engine._accept_introduction(engine.state["draft"]["best"])
    assert engine._required() == {"system:0"}
    assert engine.score.regressions == {"system:2", "system:3"}


@pytest.mark.parametrize("search_policy", ["refine", "balanced", "composed", "adaptive"])
@pytest.mark.parametrize("residual_outcome", ["target_crash", "unknown"])
def test_early_narrowing_gets_budget_before_unresolvable_cover(
        tmp_path, finite_grammar, search_policy, residual_outcome):
    finite_grammar("rax == 1", "rbx == 1", "rcx == 1")
    limits = SearchLimits(search_policy=search_policy, max_evaluations=4,
                          max_factors=3, max_clauses=2, beam_width=1)
    with Journal(tmp_path / "early", {"case": "early-narrowing"}) as journal:
        backend = EarlyNarrowingExecution(journal, limits)
        backend.residual_outcome = residual_outcome
        engine = SearchEngine(backend)
        seed_broad_owner(engine)
        result = engine.run()
        refinements = [journal.load(event["data"]["state"]) for event in journal.events
                       if event["kind"] == "commit" and event["data"]["operation"] == "refine"]
        assert refinements
        assert result["score"]["covered"] == ["system:0"]
        assert result["score"]["unresolved_targets"] == ["system:1"]
        assert len(result["score"]["branch_regressions"]) < 2
        assert result["search_diagnostics"]["refine"] > 0
        # A literal-true prefix does not spend executions on absorbed cover
        # clauses; actual owner-preserving refinement remains available.
        assert not any("||" in source for source in backend.requests)
        assert engine._required() == {"system:0"}
        assert engine.state["cover_draft"] is None
        assert engine.state["early_draft"] is None
        assert engine.state["clauses"][0]["introduced_factors"] == []
        assert engine.state["clauses"][0]["prefix"] == []


@pytest.mark.parametrize("search_policy", ["refine", "balanced", "composed", "adaptive"])
def test_guided_interruption_restores_suspended_cover_and_exact_work_counts(
        tmp_path, finite_grammar, search_policy):
    finite_grammar("rax == 1", "rbx == 1", "rcx == 1")
    limits = SearchLimits(search_policy=search_policy, max_evaluations=8,
                          max_factors=3, max_clauses=2, beam_width=1)
    with Journal(tmp_path / "continuous", {"case": "continuous-guided"}) as journal:
        continuous_engine = SearchEngine(EarlyNarrowingExecution(journal, limits))
        seed_broad_owner(continuous_engine)
        continuous = continuous_engine.run()
    directory = tmp_path / "resumed"
    identity = {"case": "interrupted-guided"}
    with Journal(directory, identity) as journal:
        engine = SearchEngine(EarlyNarrowingExecution(journal, limits, interrupt_at=4))
        seed_broad_owner(engine)
        interrupted = engine.run()
        assert interrupted["termination"] == "interrupted"
        assert engine.state["draft"] is not None
        assert engine.state["work_counts"]["refine"] > 0
    prior = {path: path.read_bytes() for path in (directory / "segments").iterdir()}
    with Journal(directory, identity, resume=True) as journal:
        restored = SearchEngine(EarlyNarrowingExecution(journal, limits))
        result = restored.run()
        for key in ("predicate", "clauses", "score", "budgets", "search_diagnostics", "termination"):
            assert result[key] == continuous[key]
        assert restored.state["draft"] == continuous_engine.state["draft"]
        assert restored.state["early_draft"] == continuous_engine.state["early_draft"]
    assert all(path.read_bytes() == data for path, data in prior.items())


@pytest.mark.parametrize("search_policy", ["composed", "adaptive"])
def test_three_factor_preview_improves_before_broad_intermediates_use_budget(
        tmp_path, finite_grammar, search_policy):
    finite_grammar("rax == 1", "rbx == 1", "rcx == 1")

    class ThreeFactorExecution(PartitionExecution):
        cases = (
            ((1, 1, 1), "target_crash", True),
            ((0, 1, 1), "normal", True),
            ((1, 0, 1), "normal", True),
            ((1, 1, 0), "normal", True),
        )

    limits = SearchLimits(search_policy=search_policy, max_evaluations=2,
                          max_factors=3, max_clauses=1, beam_width=3)
    with Journal(tmp_path / "combination", {"case": "three-factor-preview"}) as journal:
        backend = ThreeFactorExecution(journal, limits)
        result = SearchEngine(backend).run()
        assert result["score"]["covered"] == ["system:0"]
        assert result["score"]["branch_regressions"] == []
        assert len(result["program"]) == 1
        assert len(result["program"][0]) == 3
        assert set(result["program"][0]) == {"rax == 1", "rbx == 1", "rcx == 1"}
        assert backend.evaluations == 2
        assert all(source.count("&&") == 2 for source in backend.requests[1:])
        assert 0 < result["search_diagnostics"]["lookahead_predictions"] <= 4 * limits.beam_width ** 2


def test_exhausted_early_refinement_is_not_reopened_by_cached_evidence(tmp_path, finite_grammar):
    finite_grammar("rax == 1")
    limits = SearchLimits(search_policy="balanced", max_factors=1,
                          max_clauses=2, beam_width=1)
    with Journal(tmp_path / "exhausted-early", {"case": "exhausted-early"}) as journal:
        backend = EarlyNarrowingExecution(journal, limits)
        engine = SearchEngine(backend)
        seed_broad_owner(engine)
        result = engine.run()
        assert result["termination"] == "bounded-search-exhausted"
        assert result["search_diagnostics"]["refine"] > 0
        assert engine.state["early_index"] == 1
        assert engine.state["draft"] is None
        assert engine.state["early_draft"] is None
        assert engine.state["cover_draft"] is None
        counts = deepcopy(engine.state["work_counts"])
        spent = backend.evaluations
        engine._run((("rax == 1",),))
        assert engine.state["prediction_revision"] == 0
        assert engine.state["early_index"] == 1
        assert engine.run()["search_diagnostics"] == result["search_diagnostics"]
        assert engine.state["work_counts"] == counts
        assert backend.evaluations == spent


@pytest.mark.parametrize("corruption", ["kind", "index", "attempt", "offset"])
def test_resume_rejects_forged_suspended_cover_work(tmp_path, finite_grammar, corruption):
    finite_grammar("rax == 1", "rbx == 1", "rcx == 1")
    limits = SearchLimits(search_policy="balanced", max_factors=3,
                          max_clauses=2, beam_width=1)
    directory = tmp_path / "forged-suspended"
    identity = {"case": "forged-suspended", "corruption": corruption}
    with Journal(directory, identity) as journal:
        engine = SearchEngine(EarlyNarrowingExecution(journal, limits))
        seed_broad_owner(engine)
        engine._start_draft("introduce", "system:1")
        engine.state["cover_draft"] = engine.state["draft"]
        engine._start_draft("refine", "system:0", index=0)
        if corruption == "kind":
            engine.state["cover_draft"]["kind"] = "refine"
        elif corruption == "index":
            engine.state["draft"]["index"] = 1
        elif corruption == "attempt":
            engine.state["draft"]["attempt"] = "forged"
        else:
            engine.state["cover_draft"]["offset"] = 100
        engine._save()
    with Journal(directory, identity, resume=True) as journal:
        with pytest.raises(ValueError, match="checkpoint"):
            SearchEngine(EarlyNarrowingExecution(journal, limits))


class AdaptiveExecution(PartitionExecution):
    cases = tuple(((value,), "target_crash" if abs(value) == 2 else "normal", True)
                  for value in (-2, -1, 0, 1, 2))


@pytest.mark.parametrize("hide_normal", [False, True])
def test_adaptive_learns_only_unique_eligible_evidence_preserving_improvements(
        tmp_path, finite_grammar, hide_normal):
    atom = "rax * rax >= 4"
    finite_grammar(atom, "rax == 2", "rax == -2", "rax != 0", "rax >= 0")

    class LearningExecution(AdaptiveExecution):
        def _result(self, source):
            result = super()._result(source)
            if hide_normal and atom in source:
                report = result["cases"][1]["report"]
                report["candidate"].update(outcome="unknown", reason="timeout")
                report["activation"]["status"] = "unknown"
                report["branch_comparison"]["status"] = "unavailable"
            return result

    limits = SearchLimits(search_policy="adaptive", beam_width=4)
    directory = tmp_path / "learning"
    identity = {"case": "operator-learning", "hide-normal": hide_normal}
    ranks = {(factor,): (index, 0, 0, 0, (factor,)) for index, factor in enumerate(
        ("rax == 2", "rax == -2", "rax != 0", "rax >= 0", atom))}
    signatures = {factor: 1 << index for index, factor in enumerate(ranks)}
    with Journal(directory, identity) as journal:
        backend = LearningExecution(journal, limits)
        engine = SearchEngine(backend)
        engine._run(((atom,),))
        engine._run(((atom,),))  # Real backend cache, not another learning trial.
        engine._run((("rax / rax != 0",),))  # Complete-predicate trap: never rewarded.
        stats = deepcopy(engine.state["operator_stats"])
        assert stats["arithmetic"] == {"trials": 1, "improvements": int(not hide_normal)}
        assert stats["division"] == {"trials": 1, "improvements": 0}
        assert len(engine.state["operator_evaluations"]) == 2
        chosen = engine._shortlist(ranks, signatures, 4)
        assert chosen[:3] == list(ranks)[:3]  # Exploration floor survives learning.
        assert ((atom,) in chosen) is (not hide_normal)
        engine._save()
        spent = backend.evaluations
    prior = {path: path.read_bytes() for path in (directory / "segments").iterdir()}
    with Journal(directory, identity, resume=True) as journal:
        backend = LearningExecution(journal, limits)
        restored = SearchEngine(backend)
        assert restored.state["operator_stats"] == stats
        assert restored._shortlist(ranks, signatures, 4) == chosen
        restored._run(((atom,),))
        assert backend.evaluations == spent
        assert restored.state["operator_stats"] == stats
        assert len(restored.state["operator_evaluations"]) == 2
    assert all(path.read_bytes() == data for path, data in prior.items())


@pytest.mark.parametrize("corruption", ["reward", "stats", "program", "before", "duplicate", "counter"])
def test_resume_authenticates_adaptive_rewards_and_counters(tmp_path, finite_grammar, corruption):
    atom = "rax * rax >= 4"
    finite_grammar(atom)
    limits = SearchLimits(search_policy="adaptive")
    directory = tmp_path / "forged-learning"
    identity = {"case": "forged-operator-learning", "corruption": corruption}
    with Journal(directory, identity) as journal:
        engine = SearchEngine(AdaptiveExecution(journal, limits))
        engine._run(((atom,),))
        row = engine.state["operator_evaluations"][0]
        if corruption == "reward":
            row["reward"] = False
        elif corruption == "stats":
            engine.state["operator_stats"]["arithmetic"]["improvements"] += 1
        elif corruption == "program":
            row["program"] = [["rax == 2"]]
        elif corruption == "before":
            row["before"] = row["evaluation"]
        elif corruption == "duplicate":
            engine.state["operator_evaluations"].append(deepcopy(row))
        else:
            engine.state["work_counts"]["refine"] = -1
        engine._save()
    with Journal(directory, identity, resume=True) as journal:
        with pytest.raises(ValueError, match="checkpoint.*(learning|counters)"):
            SearchEngine(AdaptiveExecution(journal, limits))


def test_complete_minimum_stops_with_pending_frontier_and_reauthenticates(tmp_path, finite_grammar, monkeypatch):
    atom = "rax * rax >= 4"
    finite_grammar(atom)
    limits = SearchLimits(max_evaluations=2, max_factors=1, beam_width=3)
    output, identity = tmp_path / "minimum", {"case": "pending-minimum"}
    with Journal(output, identity) as journal:
        backend = AdaptiveExecution(journal, limits)
        engine = SearchEngine(backend)
        engine._start_draft("introduce", "system:0")
        engine._step_draft()
        engine._retain(engine._fork_branch(), continuation=True)
        draft = engine.state["draft"]
        draft.update(queue=[[atom]], offset=0, attempt=None)
        loads, load = [], backend.load

        def track_load(reference):
            loads.append(reference)
            return load(reference)

        monkeypatch.setattr(backend, "load", track_load)
        result = engine.run()
        assert result["termination"] == "observed-goals-met"
        assert result["score"]["coverage"] == "complete"
        assert result["score"]["covered"] == ["system:0", "system:4"]
        assert result["score"]["branch_regressions"] == []
        assert engine.state["pending"]
        assert backend.evaluations == 2
        assert result["evaluation"] in loads
        descriptors = [parse_candidate("ERM generic", source).descriptor for source in backend.requests]
        spent = result["budgets"]["evaluations"]
    prior = {path: path.read_bytes() for path in (output / "segments").iterdir()}
    with Journal(output, identity, resume=True) as journal:
        backend = AdaptiveExecution(journal, limits)
        restored = SearchEngine(backend).run()
        assert backend.requests == []
        assert restored["evaluation"] == result["evaluation"]
        assert restored["budgets"]["evaluations"] == spent
        assert restored["termination"] == "observed-goals-met"
        assert [journal.load(event["data"]["result"])["descriptor"] for event in journal.events
                if event["kind"] == "finite_evaluation"] == descriptors
    assert all(path.read_bytes() == content for path, content in prior.items())


@pytest.mark.parametrize("reason", ["timeout", "unsupported-external-state", "incomplete-observation"])
def test_incomplete_coverage_never_becomes_minimum_or_permanent_exclusion(tmp_path, finite_grammar, reason):
    atom = "rax * rax >= 4"
    finite_grammar(atom)

    class IncompleteExecution(AdaptiveExecution):
        def _result(self, source):
            result = super()._result(source)
            if source != "0":
                report = result["cases"][0]["report"]
                report["candidate"].update(outcome="unknown", reason=reason, capture={"status": "unavailable"})
                report["activation"]["status"] = "unknown"
                report["branch_comparison"]["status"] = "unavailable"
            return result

    limits = SearchLimits(max_evaluations=2, max_factors=1, beam_width=2)
    with Journal(tmp_path / "incomplete", {"case": reason}) as journal:
        engine = SearchEngine(IncompleteExecution(journal, limits))
        result = engine.run()
        assert result["termination"] != "observed-goals-met"
        assert result["population"]["system:0"]["label"] == "target_crash"
        assert "system:0" in result["score"]["unresolved_targets"]
        assert result["score"]["ignored"]["system:0"] == reason
        assert result["score"]["coverage"] == "partial"
        assert not engine._observed_goals_met()


@pytest.mark.parametrize("patience,budget,termination,spent", [
    (32, 3, "partial-evidence-stalled", 2),
    (0, 3, "evaluation-budget-reached", 3),
    (32, 2, "evaluation-budget-reached", 2),
])
def test_only_baseline_gaps_remain_after_clean_repair(tmp_path, finite_grammar, patience, budget, termination, spent):
    finite_grammar("rax * rax >= 4", "rax < 0", "rax > 0")
    limits = SearchLimits(max_evaluations=budget, partial_stall_evaluations=patience, max_factors=1)
    with Journal(tmp_path / "gap", limits.to_dict()) as journal:
        backend = FiniteExecution(journal, limits)
        baseline = backend.baseline()
        baseline["cases"][2]["report"]["neutral_baseline"].update(outcome="unknown", reason="oracle-unavailable")
        backend.baseline_ref = journal.store(baseline)
        result = SearchEngine(backend).run()
        assert result["termination"] == termination
        assert backend.evaluations == spent
        score = result["score"]
        assert score["coverage"] == "partial"
        assert score["domains"]["system"]["baseline_gaps"] == 1
        assert score["covered"] == ["system:0", "system:4"]
        assert score["known_normals"] == ["system:1", "system:3"]
        assert not score["target_failures"] and not score["branch_regressions"] and not score["ignored"]


class PartialExecution(PartitionExecution):
    cases = (((2,), "target_crash", True), ((0,), "normal", True), ((100,), "target_crash", True))

    def _result(self, source):
        result = super()._result(source)
        row = result["cases"][2]
        row.update(case_id="function:2", domain="function")
        if source != "0":
            report = row["report"]
            report["candidate"].update(outcome="unknown", reason="unsupported-external-state",
                                       capture={"status": "unavailable"})
            report["activation"]["status"] = "unknown"
            report["branch_comparison"]["status"] = "unavailable"
        return result


class OtherCrashExecution(PartitionExecution):
    cases = PartialExecution.cases

    def _result(self, source):
        result = super()._result(source)
        row = result["cases"][2]
        row.update(case_id="function:2", domain="function")
        if source != "0":
            row["report"]["candidate"]["outcome"] = "other_crash"
        return result


@pytest.mark.parametrize("execution,limit,reason", [
    (PartialExecution, "partial_stall_evaluations", "partial-evidence-stalled"),
    (OtherCrashExecution, "objective_stall_evaluations", "objective-stalled"),
])
@pytest.mark.parametrize("disabled", [False, True])
def test_stall_skips_cached_descriptors_and_zero_disables_it(tmp_path, disabled, execution, limit, reason):
    options = {limit: 0 if disabled else 5}
    limits = SearchLimits(max_factors=1, beam_width=80, max_evaluations=78, **options)
    with Journal(tmp_path / "cached", limits.to_dict()) as journal:
        backend = execution(journal, limits)
        engine = SearchEngine(backend)
        # Forty already evaluated programs reappear on a different draft.
        # They fire only on the unavailable function target, not system:0.
        queue = [[f"rax >= {value}"] for value in range(10, 90)]
        for factors in queue[:40]:
            engine._run((tuple(factors),))
        engine._run((("rax == 2",),))
        engine._start_draft("introduce", "function:2")
        engine.state["draft"].update(queue=queue, depth=1)
        result = engine.run()
        stats = result["search_diagnostics"]
        assert stats["archive_selected_at"] == 41
        assert stats[limit] == options[limit]
        fresh = 37 if disabled else options[limit]
        assert stats["introduce"] == 40 + fresh
        assert stats["evaluated_programs"] == backend.evaluations == 41 + fresh
        assert result["termination"] == ("evaluation-budget-reached" if disabled else reason)
        assert result["score"]["covered"] == ["system:0"]
        assert result["score"]["unresolved_targets"] == ["function:2"]


@pytest.mark.parametrize("execution", [PartialExecution, OtherCrashExecution])
@pytest.mark.parametrize("obligation", ["second-clause", "regressions"])
def test_stall_cannot_cut_off_late_known_improvement(tmp_path, obligation, execution):
    class WithObligation(execution):
        cases = execution.cases + ((((-2,), "target_crash", True),) if obligation == "second-clause"
                                          else tuple(((value,), "normal", True) for value in range(3, 9)))

    limits = SearchLimits(max_factors=1, beam_width=48, max_evaluations=42)
    with Journal(tmp_path / obligation, limits.to_dict()) as journal:
        engine = SearchEngine(WithObligation(journal, limits))
        if obligation == "second-clause":
            engine._start_draft("introduce", "system:0")
            engine.state["draft"].update(queue=[["rax == 2"]], depth=1)
            engine._step_draft()
            assert engine._required() == {"system:0"}
            assert engine.best_score.target_failures == {"system:3"}
            final = "rax == -2"
        else:
            engine._run(((),))
            assert len(engine.best_score.regressions) == 7
            assert not engine.best_score.target_failures
            final = "rax == 2"
        # The first forty distinct proposals predict a hit on function:2 but
        # cannot prove it. The last alternative discharges the known obligation.
        engine._start_draft("introduce", "function:2")
        queue = [[f"rax >= {value}"] for value in range(10, 50)] + [[final]]
        engine.state["draft"].update(queue=queue, depth=1)
        result = engine.run()
        assert result["termination"] == "evaluation-budget-reached"
        assert result["search_diagnostics"]["archive_selected_at"] == 42
        assert result["score"]["target_failures"] == result["score"]["branch_regressions"] == []
        assert result["score"]["unresolved_targets"] == ["function:2"]
        owners = [["system:0"], ["system:3"]] if obligation == "second-clause" else [["system:0"]]
        assert [clause["owners"] for clause in result["clauses"]] == owners


@pytest.mark.parametrize("outcome,patience,expected", [
    ("normal", 1, "evaluation-budget-reached"),
    ("other_crash", 0, "evaluation-budget-reached"),
    ("other_crash", 2, "objective-stalled"),
])
def test_known_uncovered_target_is_not_an_evidence_gap(tmp_path, outcome, patience, expected):
    class KnownUncovered(PartialExecution):
        cases = PartialExecution.cases + (((-2,), "target_crash", False),)

        def _result(self, source):
            result = super()._result(source)
            if source != "0":
                result["cases"][3]["report"]["candidate"]["outcome"] = outcome
            return result

    limits = SearchLimits(partial_stall_evaluations=1, objective_stall_evaluations=patience, max_evaluations=4)
    with Journal(tmp_path / outcome, limits.to_dict()) as journal:
        engine = SearchEngine(KnownUncovered(journal, limits))
        engine._run((("rax == 2",),))
        engine._start_draft("introduce", "function:2")
        engine.state["draft"].update(queue=[["rax >= 10"], ["rax >= 11"], ["rax >= 12"]], depth=1)
        result = engine.run()
        assert result["termination"] == expected
        assert result["budgets"]["evaluations"] == (3 if expected == "objective-stalled" else 4)
        assert "system:3" in result["score"]["selection"]["known"]
        assert "function:2" not in result["score"]["selection"]["known"]
        assert result["score"]["unresolved_targets"] == ["function:2", "system:3"]
        assert result["score"]["ignored"]["system:3"] == (
            "normal-without-repair" if outcome == "normal" else "other-crash")


@pytest.mark.parametrize("other,expected,spent", [
    (False, "partial-evidence-stalled", 4), (True, "objective-stalled", 3),
])
def test_known_normal_with_unknown_activation_keeps_partial_evidence(tmp_path, other, expected, spent):
    class Truncated(OtherCrashExecution if other else PartialExecution):
        cases = PartialExecution.cases + (((-2,), "target_crash", False),)

        def _result(self, source):
            result = super()._result(source)
            if source != "0":
                report = result["cases"][3]["report"]
                report["candidate"].update(outcome="normal", capture={"status": "incomplete"})
                report["activation"]["status"] = "unknown"
                report["branch_comparison"]["status"] = "unavailable"
            return result

    limits = SearchLimits(partial_stall_evaluations=3, objective_stall_evaluations=2, max_evaluations=6)
    with Journal(tmp_path / "truncated", limits.to_dict()) as journal:
        engine = SearchEngine(Truncated(journal, limits))
        engine._run((("rax == 2",),))
        engine._start_draft("introduce", "function:2")
        engine.state["draft"].update(queue=[[f"rax >= {i}"] for i in range(10, 15)], depth=1)
        result = engine.run()
        assert result["termination"] == expected and result["budgets"]["evaluations"] == spent
        assert "system:3" in result["score"]["selection"]["known"]
        assert result["score"]["ignored"]["system:3"] == "candidate-unknown"
        assert result["score"]["coverage"] == "partial"
        assert result["score"]["covered"] == ["system:0"]


@pytest.mark.parametrize("obligation", ["no-repair", "missing-hit"])
def test_other_crash_alone_cannot_authorize_early_stop(tmp_path, obligation):
    class IneligiblePlateau(OtherCrashExecution):
        cases = OtherCrashExecution.cases + (((-2,), "target_crash", False),)

        def _result(self, source):
            result = super()._result(source)
            if source != "0":
                if obligation == "no-repair":
                    result["cases"][0]["report"]["candidate"]["outcome"] = "other_crash"
                result["cases"][3]["report"]["candidate"]["outcome"] = (
                    "normal" if obligation == "missing-hit" else "other_crash")
            return result

    limits = SearchLimits(objective_stall_evaluations=1, max_evaluations=4)
    with Journal(tmp_path / obligation, limits.to_dict()) as journal:
        engine = SearchEngine(IneligiblePlateau(journal, limits))
        engine._run((("rax == 2",),))
        engine._start_draft("introduce", "function:2")
        engine.state["draft"].update(queue=[["rax >= 10"], ["rax >= 11"], ["rax >= 12"]], depth=1)
        result = engine.run()
        assert result["termination"] == "evaluation-budget-reached"
        assert result["score"]["covered"] == ([] if obligation == "no-repair" else ["system:0"])
        assert result["score"]["ignored"]["function:2"] == "other-crash"
        if obligation == "missing-hit":
            assert result["score"]["ignored"]["system:3"] == "normal-without-repair"


@pytest.mark.parametrize("forged", [True, -1, 1, 4])
def test_partial_stall_rejects_invalid_selection_watermark(tmp_path, forged):
    limits = SearchLimits(partial_stall_evaluations=1)
    output = tmp_path / "watermark"
    with Journal(output, limits.to_dict()) as journal:
        engine = SearchEngine(PartialExecution(journal, limits))
        engine._run(((),))
        engine._run((("rax == 2",),))
        engine._run((("rax >= 10",),))
        engine.state["best_result"]["selected_at"] = forged
        engine._save()
    with Journal(output, limits.to_dict(), resume=True) as journal:
        with pytest.raises(ValueError, match="archive evaluation count"):
            SearchEngine(PartialExecution(journal, limits))


@pytest.mark.parametrize("execution,termination,residual", [
    (PartialExecution, "partial-evidence-stalled", "unsupported-external-state"),
    (OtherCrashExecution, "objective-stalled", "other-crash"),
])
@pytest.mark.parametrize("after_improvement", [0, 2])
def test_stall_restarts_on_improvement_and_resumes_without_losing_evidence(
        tmp_path, finite_grammar, monkeypatch, after_improvement, execution, termination, residual):
    # Keep this finite search small while exercising real compressed recovery.
    monkeypatch.setattr("taosc_llm.no_llm.journal._MIN_JSON_COMPRESSION", 1)
    finite_grammar("rax == 2", *(f"rax != {value}" for value in range(10, 20)))
    limits = SearchLimits(max_factors=1, max_clauses=1, beam_width=12, max_evaluations=64,
                          partial_stall_evaluations=4 if execution is PartialExecution else 0,
                          objective_stall_evaluations=4 if execution is OtherCrashExecution else 0)
    identity = limits.to_dict()
    with Journal(tmp_path / "continuous", identity) as journal:
        expected = SearchEngine(execution(journal, limits)).run()
        diagnostics = expected["search_diagnostics"]
        assert expected["termination"] == termination
        assert diagnostics["archive_selected_at"] > 1  # The narrower predicate beats the true seed.
        assert diagnostics["evaluated_programs"] == diagnostics["archive_selected_at"] + 4
        expected_order = [event["data"]["result"] for event in journal.events if event["kind"] == "finite_evaluation"]
        assert expected["score"]["coverage"] == "partial"
        assert expected["score"]["covered"] == ["system:0"]
        assert expected["score"]["branch_regressions"] == []
        assert expected["score"]["unresolved_targets"] == ["function:2"]
        assert expected["score"]["ignored"] == {"function:2": residual}
        assert ("function:2" in expected["score"]["selection"]["known"]) == (residual == "other-crash")
        assert expected["verified"] is False and expected["binradar_verification"] == "not_run"
    output = tmp_path / "interrupted"
    with Journal(output, identity) as journal:
        backend = execution(journal, limits, interrupt_at=diagnostics["archive_selected_at"] + after_improvement)
        assert SearchEngine(backend).run()["termination"] == "interrupted"
        checkpoint = next(e["data"]["state"] for e in reversed(journal.events) if e["kind"] == "checkpoint")
        assert checkpoint["path"].endswith(".json.zlib")
    with Journal(output, identity, resume=True) as journal:
        actual = SearchEngine(execution(journal, limits)).run()
        assert [event["data"]["result"] for event in journal.events if event["kind"] == "finite_evaluation"] == expected_order
        for key in ("termination", "program", "clauses", "score", "search_diagnostics", "budgets", "evaluation"):
            assert actual[key] == expected[key]
    with Journal(output, identity, resume=True) as journal:
        backend = execution(journal, limits)
        assert SearchEngine(backend).run()["termination"] == termination
        assert backend.requests == []


def test_partial_patience_does_not_cut_off_complete_evidence_search(tmp_path, finite_grammar):
    finite_grammar("rax < 0", "rax > 0", "rax == 2", "rax == -2")
    limits = SearchLimits(max_factors=1, partial_stall_evaluations=1)
    with Journal(tmp_path / "search", {"case": "complete-evidence"}) as journal:
        result = SearchEngine(AdaptiveExecution(journal, limits)).run()
        assert result["termination"] == "observed-goals-met"
        assert result["score"]["coverage"] == "complete"
        assert result["score"]["branch_regressions"] == []
        assert len(result["clauses"]) == 2


def test_no_normal_controls_searches_atoms_instead_of_constant_incumbent(tmp_path, finite_grammar):
    class TargetsOnly(PartitionExecution):
        cases = (((-2,), "target_crash", True), ((2,), "target_crash", True))

    finite_grammar("rax == -2", "rax == 2")
    with Journal(tmp_path / "search", {"case": "targets-only"}) as journal:
        backend = TargetsOnly(journal, SearchLimits(max_factors=1, max_evaluations=12))
        result = SearchEngine(backend).run()
        assert result["score"]["domains"]["system"]["normal_cases"] == 0
        assert result["score"]["covered"] == ["system:0", "system:1"]
        assert len(result["clauses"]) == 2
        assert all("rax" in source and "(1)" not in source for source in backend.requests)


def test_ordered_tautology_and_duplicate_pruning_preserves_prior_traps(tmp_path):
    with Journal(tmp_path / "tautologies", {"case": "ordered-tautologies"}) as journal:
        engine = SearchEngine(FiniteExecution(journal, SearchLimits(operand_depth=1)))
        dangerous = ("1 / rax",)
        engine._run(((),))
        assert engine._redundant_introduction(((),), dangerous)
        assert engine._redundant_introduction((dangerous, ()), ("rax > 0",))
        assert engine._redundant_introduction((("rax < 0",),), ("rax < 0",))
        # No predicted traps: this repeats the already evaluated true seed.
        assert engine._redundant_introduction((("rax < 0",),), ())
        # A trap before true is still visited; it cannot be equated with 1.
        assert not engine._redundant_introduction((dangerous,), ())
        trapped = engine._run((dangerous, ()))
        assert trapped.result["cases"][2]["branch"] == 2
        assert trapped.score.selection["predicate_traps"] == {"system:2"}
        assert engine.state["best_result"]["program"] == [[]]


def test_case_membership_equivalence_does_not_hide_different_full_vectors(tmp_path):
    class MultiHitExecution(FiniteExecution):
        values = (-2, -1)

    with Journal(tmp_path / "vectors", {"case": "ordered-vector-dedup"}) as journal:
        engine = SearchEngine(MultiHitExecution(journal, SearchLimits(operand_depth=1)))
        states = [CachedSnapshot(0, 0, (value & ((1 << 64) - 1),) + (0,) * 15)
                  for value in (-2, 2, 3)]
        engine.space.update({"system:0": states})
        prefix, factor = (("rax < 0",),), ("rax == 2",)
        proposal = prefix + (factor,)
        # Both programs have {0,1} on the same target, but [1,0,0] differs
        # from [1,1,0]. Case membership must never stand in for full vectors.
        assert engine.space.branch_membership(prefix) == engine.space.branch_membership(proposal)
        assert engine.space.prediction_signature(prefix) != engine.space.prediction_signature(proposal)
        assert not engine._redundant_introduction(prefix, factor)


def test_incomplete_prefix_does_not_suppress_predicted_semantic_alternative(tmp_path):
    with Journal(tmp_path / "prefix", {"case": "incomplete-prefix"}) as journal:
        engine = SearchEngine(FiniteExecution(journal, SearchLimits(operand_depth=1)))
        prefix, alternative = (("rax < 0",),), ("rax == -2",)
        assert engine._redundant_introduction(prefix, alternative)
        current = deepcopy(engine.current)
        current["cases"][0]["report"]["candidate"]["capture"]["status"] = "incomplete"
        engine.current = current
        assert not engine._redundant_introduction(prefix, alternative)


def test_revision_local_equivalence_reopens_after_new_states_and_survives_resume(tmp_path, finite_grammar):
    atom = "rax == 23"
    finite_grammar(atom)
    limits = SearchLimits(max_factors=1, beam_width=3)
    output, identity = tmp_path / "revision", {"case": "revision-local-equivalence"}
    with Journal(output, identity) as journal:
        backend = FiniteExecution(journal, limits)
        engine = SearchEngine(backend)
        engine._start_draft("introduce", "system:0")
        engine.state["draft"]["queue"] = [["rax < 0"]]
        engine._step_draft()
        engine._accept_introduction(engine.state["draft"]["best"])
        prefix = (("rax < 0",),)
        assert engine._redundant_introduction(prefix, (atom,))
        engine._start_draft("introduce", "system:4")
        assert [atom] not in engine._queue(engine.state["draft"])
        backend.values = (-19, -1, 0, 1, 23)
        engine._run((("rax > 0",),))
        assert engine.state["prediction_revision"] == 1
        assert not engine._redundant_introduction(prefix, (atom,))
        engine._end_draft()
        assert engine.state["draft"]["prediction_revision"] == 1
        assert [atom] in engine._queue(engine.state["draft"])
        signature = engine.space.prediction_signature(prefix + ((atom,),))
        engine._save()
    with Journal(output, identity, resume=True) as journal:
        engine = SearchEngine(FiniteExecution(journal, limits))
        assert engine.space.prediction_signature(prefix + ((atom,),)) == signature
        assert [atom] in engine._queue(engine.state["draft"])
        assert engine.state["prediction_revision"] == 1


def test_rotation_reuses_owned_observation_but_final_selection_loads_proof(tmp_path, monkeypatch):
    limits = SearchLimits(beam_width=3, max_factors=1)
    with Journal(tmp_path / "rotation", {"case": "owned-rotation"}) as journal:
        backend = FiniteExecution(journal, limits)
        engine = SearchEngine(backend)
        engine._start_draft("introduce", "system:0")
        engine.state["draft"]["queue"] = [["rax < 0"]]
        engine._step_draft()
        assert engine.state["pending"]
        loads, load = [], backend.load

        def track_load(reference):
            loads.append(reference)
            return load(reference)

        monkeypatch.setattr(backend, "load", track_load)
        assert engine._rotate()
        assert engine.score.covered == {"system:0"}
        assert loads == []
        engine._authenticate_best()
        assert engine.state["best_result"]["evaluation"] in loads


class PayloadExecution(FiniteExecution):
    """Small real journal dependencies expose checkpoint reference traversal."""

    def _result(self, source):
        result = super()._result(source)
        result["diagnostic"] = self.journal.store_bytes((source.encode() + b"\0") * 1024)
        return result


@pytest.mark.parametrize("evaluations", [8, 32])
def test_nonrevision_evaluations_do_not_grow_referenced_checkpoint_work(
        tmp_path, monkeypatch, evaluations):
    limits = SearchLimits(max_evaluations=64, max_atoms=4, operand_depth=1)
    output, identity = tmp_path / "sparse", {"case": "sparse-checkpoint-work"}
    with Journal(output, identity) as journal:
        backend = PayloadExecution(journal, limits)
        engine = SearchEngine(backend)
        reads, open_file = [], Path.open

        def counted_open(path, *args, **kwargs):
            mode = args[0] if args else kwargs.get('mode', 'r')
            if path.parent == output / 'payloads' and 'r' in mode:
                reads.append(path.name)
            return open_file(path, *args, **kwargs)

        monkeypatch.setattr(Path, 'open', counted_open)
        import weakref
        references = []
        for index in range(evaluations):
            evaluated = engine._run(((f"rax == {100 + index}",),))
            references.append(evaluated.reference)
            score = weakref.ref(evaluated.score)
            del evaluated
            reads.clear()
            engine._save()
            if index:  # Only the first equal-quality result owns the archive.
                assert score() is None
            # Nonselected evaluations must not enter the dependency closure;
            # the writer-owned baseline and archive need no further traversal.
            checkpoint = journal.events[-1]["data"]["state"]
            if index:
                assert not [name for name in reads if name != Path(checkpoint['path']).name]
        assert engine.state["prediction_history"] == []
        assert engine.state["prediction_revision"] == 0
        assert len(engine.state["processed_evaluations"]) == evaluations
        reads.clear()
        saved = journal.load(checkpoint)
        assert saved['best_result']['evaluation'] == references[0]
        assert Path(backend.baseline_ref['path']).name in reads
        assert len(reads) == len(set(reads))
        result_names = {reference["path"].split("/")[-1] for reference in references}
        assert result_names.intersection(reads) == {references[0]["path"].split("/")[-1]}
        expected = engine.space.predict((("rax < 0",),))
        engine._run((("rax == 100",),))
        assert engine.space.predict((("rax < 0",),)) == expected
    with Journal(output, identity, resume=True) as journal:
        engine = SearchEngine(PayloadExecution(journal, limits))
        assert engine.space.predict((("rax < 0",),)) == expected
        assert len(engine.state["processed_evaluations"]) == evaluations
        assert engine.state["prediction_history"] == []


@pytest.mark.parametrize("boundary", ["before-evaluation", "after-evaluation", "before-commit",
                                      "after-commit", "after-rotation"])
def test_coalesced_checkpoints_recover_exact_work_and_commit_order(
        tmp_path, finite_grammar, monkeypatch, boundary):
    finite_grammar("rax == 1", "rbx == 1", "rcx == 1")
    limits = SearchLimits(max_evaluations=12, max_atoms=3, max_factors=1, beam_width=3)
    with Journal(tmp_path / "continuous", {"case": "continuous-coalesced"}) as journal:
        backend = PartitionExecution(journal, limits)
        expected = SearchEngine(backend).run()
        expected_requests = list(backend.requests)
        checkpoints = [event for event in journal.events if event["kind"] in ("checkpoint", "commit")]
        # One counted-attempt checkpoint, at most one ownership commit per
        # evaluation, and a final stop. No queue/start/rotation-only fanout.
        assert len(checkpoints) <= 2 * backend.evaluations + 1

    class PowerLoss(BaseException):
        pass

    directory, identity = tmp_path / "crashed", {"case": "coalesced-crash"}
    with Journal(directory, identity) as journal:
        backend = PartitionExecution(journal, limits)
        engine = SearchEngine(backend)
        if boundary in ("before-evaluation", "after-evaluation"):
            original = backend.evaluate

            def crash(source):
                if boundary == "after-evaluation":
                    original(source)
                raise PowerLoss

            owner, name = backend, "evaluate"
        elif boundary == "before-commit":
            original = engine._commit_introduction

            def crash(*args):
                original(*args)
                raise PowerLoss

            owner, name = engine, "_commit_introduction"
        elif boundary == "after-rotation":
            original = engine._rotate

            def crash():
                result = original()
                if any(event["kind"] == "commit" for event in journal.events):
                    raise PowerLoss
                return result

            owner, name = engine, "_rotate"
        else:
            original = journal.append

            def crash(kind, data):
                record = original(kind, data)
                if kind == "commit":
                    raise PowerLoss
                return record

            owner, name = journal, "append"
        with monkeypatch.context() as patch:
            patch.setattr(owner, name, crash)
            with pytest.raises(PowerLoss):
                engine.run()
        previous_requests = list(backend.requests)
        state_event = next(event for event in reversed(journal.events)
                           if event["kind"] in ("checkpoint", "commit"))
        durable = journal.load(state_event["data"]["state"])
        if boundary not in ("after-commit", "after-rotation"):
            assert state_event["kind"] == "checkpoint"
            assert durable["draft"]["attempt"] is not None
            assert durable["work_counts"]["introduce"] >= 1
        else:
            assert state_event["kind"] == "commit"
            assert durable["rotation_pending"] is True
            assert durable["clauses"]
    prior = {path: path.read_bytes() for path in (directory / "segments").iterdir()}
    with Journal(directory, identity, resume=True) as journal:
        backend = PartitionExecution(journal, limits)
        result = SearchEngine(backend).run()
        for key in ("predicate", "program", "clauses", "score", "search_diagnostics", "budgets", "termination"):
            assert result[key] == expected[key]
        actual_requests = previous_requests + backend.requests
        if boundary in ("after-evaluation", "before-commit"):
            # The durable evaluation is replayed, not admitted/spent twice.
            actual_requests.pop(len(previous_requests) - 1)
        assert actual_requests == expected_requests
    assert all(path.read_bytes() == raw for path, raw in prior.items())


def sparse_membership_engine(journal, limits):
    backend = FiniteExecution(journal, limits)
    engine = SearchEngine(backend)
    # First add a state already known globally, but new to this particular case.
    backend.values = (2, -1, 0, 1, 2)
    first = engine._run((("rax == 100",),))
    backend.values = (23, -1, 0, 1, 2)
    second = engine._run((("rax == 101",),))
    backend.values = FiniteExecution.values
    last = engine._run((("rax == 102",),))
    engine._save()
    return engine, first, second, last


def test_sparse_resume_retains_authenticated_case_membership_and_distinct_states(tmp_path, monkeypatch):
    limits = SearchLimits(max_atoms=8, operand_depth=1)
    output, identity = tmp_path / "membership", {"case": "sparse-membership"}
    with Journal(output, identity) as journal:
        engine, first, second, last = sparse_membership_engine(journal, limits)
        assert engine.state["prediction_history"] == [
            {"evaluation": first.reference, "descriptor": first.result["descriptor"]},
            {"evaluation": second.reference, "descriptor": second.result["descriptor"]}]
        assert engine.state["processed_evaluations"] == [
            tested.result["descriptor"] for tested in (first, second, last)]
        probes = ((("rax == 2",),), (("rax == 23",),))
        expected = [(engine.space.predict(probe), engine.space.branch_membership(probe),
                     engine.space.prediction_signature(probe)) for probe in probes]
        assert expected[0][1].fired == engine.space.case_mask({"system:0", "system:4"})
        assert expected[1][1].fired == engine.space.case_mask({"system:0"})
        assert expected[1][0]["system:0"] == (0,)
    with Journal(output, identity, resume=True) as journal:
        backend = FiniteExecution(journal, limits)
        loaded, load = [], backend.load

        def track_load(reference):
            loaded.append(reference)
            return load(reference)

        monkeypatch.setattr(backend, "load", track_load)
        engine = SearchEngine(backend)
        assert first.reference in loaded and second.reference in loaded
        assert last.reference not in loaded
        for probe, expected_row in zip(probes, expected):
            assert (engine.space.predict(probe), engine.space.branch_membership(probe),
                    engine.space.prediction_signature(probe)) == expected_row
        assert engine.state["prediction_revision"] == 2


@pytest.mark.parametrize("corruption", [
    "descriptor", "unprocessed", "duplicate", "reordered", "no_revision", "revision_count",
    "old_layout", "boolean", "negative", "out_of_range", "foreign_case", "missing_case", "order_type",
    "boolean_ref", "negative_ref", "out_of_range_ref", "unused_trace", "duplicate_trace"])
def test_sparse_resume_rejects_invalid_history_and_compact_capture_state(tmp_path, corruption):
    limits = SearchLimits(max_atoms=8, operand_depth=1)
    output, identity = tmp_path / corruption, {"case": corruption}
    with Journal(output, identity) as journal:
        engine, first, second, last = sparse_membership_engine(journal, limits)
        state = deepcopy(engine.state)
        history = state["prediction_history"]
        order = state["prediction_captures"]
        if corruption == "descriptor":
            history[0]["evaluation"] = second.reference
        elif corruption == "unprocessed":
            state["processed_evaluations"].remove(first.result["descriptor"])
        elif corruption == "duplicate":
            state["processed_evaluations"].append(first.result["descriptor"])
        elif corruption == "reordered":
            history.reverse()
        elif corruption == "no_revision":
            history.append({"evaluation": last.reference, "descriptor": last.result["descriptor"]})
            state["prediction_revision"] += 1
        elif corruption == "revision_count":
            state["prediction_revision"] += 1
        elif corruption == "old_layout":
            state["prediction_history"] = [first.reference, second.reference, last.reference]
            del state["prediction_captures"]
        elif corruption == "missing_case":
            del order["cases"]["system:0"]
        elif corruption.endswith("_ref"):
            order["cases"]["system:0"] = {"boolean_ref": True, "negative_ref": -1,
                                         "out_of_range_ref": len(order["traces"])}[corruption]
        elif corruption == "foreign_case":
            order["cases"]["system:0"] = order["cases"]["system:1"]
        elif corruption == "unused_trace":
            order["cases"]["system:0"] = order["cases"]["system:4"]
        elif corruption == "duplicate_trace":
            order["traces"][order["cases"]["system:0"]] = order["traces"][order["cases"]["system:4"]]
        else:
            order["traces"][order["cases"]["system:0"]] = {
                "order_type": "0", "boolean": [True], "negative": [-1], "out_of_range": [999]}[corruption]
        journal.append("checkpoint", {"state": journal.store(state)})
    with Journal(output, identity, resume=True) as journal:
        with pytest.raises(ValueError, match="checkpoint prediction"):
            SearchEngine(FiniteExecution(journal, limits))


def test_sparse_history_payload_corruption_is_not_hidden_by_latest_captures(tmp_path):
    limits = SearchLimits(max_atoms=8, operand_depth=1)
    output, identity = tmp_path / "corrupt", {"case": "corrupt-sparse-evidence"}
    with Journal(output, identity) as journal:
        engine, first, second, last = sparse_membership_engine(journal, limits)
    payload = output / second.reference["path"]
    data = payload.read_bytes()
    payload.chmod(0o600)
    payload.write_bytes(data.replace(b"101", b"109"))
    payload.chmod(0o400)
    with pytest.raises(ValueError, match="checksum"):
        with Journal(output, identity, resume=True):
            pass


class OrderedCaptureExecution(ObservationExecution):
    trace_inputs = ((-2, 2, -2), (2, -2), (0, 2), (0,))

    def _result(self, source):
        candidate = parse_candidate("ERM generic", source, observation_count=1)
        rows = []
        for index, values in enumerate(self.trace_inputs):
            original = "target_crash" if index < 2 else "normal"
            states = [CachedSnapshot(0, 0, (0,) * 16, observation_values=(value,),
                                     observation_status=(0,), observation_plan_crc32=123) for value in values]
            branches = evaluate_cached_predicate(candidate.parsed, states)
            branch = 2 if 2 in branches else int(1 in branches)
            report = observed_report(original, "normal" if branch == 1 else original, branch)
            report["neutral_baseline"]["capture"]["total_hits"] = len(values)
            rows.append({"case_id": f"system:{index}", "domain": "system",
                         "trace": list(zip(values, branches)), "report": report})
        return {"cases": rows, "predicate": source, "descriptor": candidate.descriptor}

    def snapshots(self, result):
        return {row["case_id"]: [CachedSnapshot(0, branch, (0,) * 16,
                observation_values=(value,), observation_status=(0,), observation_plan_crc32=123)
                for value, branch in row["trace"]] for row in result["cases"]}


def test_nonrevision_ordered_captures_preserve_residual_and_full_vector_resume(tmp_path):
    limits = SearchLimits(search_policy="stratified-v2", max_atoms=1, max_factors=2,
                          operand_depth=1, beam_width=3, max_evaluations=24)
    output, identity = tmp_path / "ordered", {"case": "ordered-sparse-resume"}
    probe = (("valid(o0) && o0 < 0",),)
    with Journal(output, identity) as journal:
        engine = SearchEngine(OrderedCaptureExecution(journal, limits))
        engine._start_draft("introduce", "system:0")
        engine.state["draft"]["queue"] = [["valid(o0)"]]
        engine._step_draft()
        engine._accept_introduction(engine.state["draft"]["best"])
        engine._start_draft("refine", "system:0", index=0)
        initial_pool = engine._local_atoms(engine.state["draft"])
        assert initial_pool
        initial_vectors = engine.space.predict(probe)
        signature = engine.space.prediction_signature(probe)
        engine._save()
    sequences = (
        ((2,), (-2,), (2, 0), (0,)),
        ((-2, 2, -2, -2), (2, -2, 2), (0, 2, 0), (0,)),
        ((2, -2, -2), (-2, 2), (2, 0), (0,)),
        OrderedCaptureExecution.trace_inputs)
    for turn, traces in enumerate(sequences):
        with Journal(output, identity, resume=True) as journal:
            backend = OrderedCaptureExecution(journal, limits)
            engine = SearchEngine(backend)
            backend.trace_inputs = traces
            tested = engine._run(((f"valid(o0) && o0 == {17 + turn}",),))
            assert [row["trace"] for row in tested.result["cases"]] == [
                [(value, 0) for value in values] for values in traces]
            assert engine.state["prediction_revision"] == 0
            assert engine.state["prediction_history"] == []
            assert engine.space.prediction_signature(probe) == signature
            expected = {f"system:{index}": tuple(int(value < 0) for value in values)
                        for index, values in enumerate(traces)}
            assert engine.space.predict(probe) == expected
            assert (expected == initial_vectors) is (turn == len(sequences) - 1)
            # Owner hit positions belong to the original complete proof trace.
            # Shortened/repeated/reordered inputs must not borrow those hits.
            local = engine._local_atoms(engine.state["draft"])
            assert local == (initial_pool if turn == len(sequences) - 1 else ())
            queue = engine._queue(engine.state["draft"])
            work = deepcopy(engine.state["work_counts"])
            engine._save()
        with Journal(output, identity, resume=True) as journal:
            backend = OrderedCaptureExecution(journal, limits)
            engine = SearchEngine(backend)
            assert backend.requests == []
            assert engine.space.predict(probe) == expected
            assert engine.space.prediction_signature(probe) == signature
            assert engine._local_atoms(engine.state["draft"]) == local
            assert engine._queue(engine.state["draft"]) == queue
            assert engine.state["work_counts"] == work
            assert engine._required() == {"system:0", "system:1"}
            # A cached descriptor from an earlier ordered trace cannot rewind it.
            engine._run((("valid(o0)",),))
            assert engine.space.predict(probe) == expected


@pytest.mark.parametrize("boundary", ["captures", "witnesses"])
def test_nonrevision_interrupted_minimum_completes_proof_without_new_admission(tmp_path, monkeypatch, boundary):
    limits = SearchLimits(max_atoms=4, max_factors=1, max_evaluations=2)
    output, identity = tmp_path / boundary, {"case": "sparse-interrupted-minimum", "boundary": boundary}
    atom = "rax * rax >= 4"
    with Journal(output, identity) as journal:
        backend = AdaptiveExecution(journal, limits)
        engine = SearchEngine(backend)
        engine._start_draft("introduce", "system:0")
        engine.state["draft"]["queue"] = [[atom]]
        owner = backend if boundary == "captures" else engine
        name = "snapshots" if boundary == "captures" else "_witnesses"
        operation = getattr(owner, name)
        interrupted = False

        def interrupt_once(*args, **kwargs):
            nonlocal interrupted
            if not interrupted:
                interrupted = True
                raise KeyboardInterrupt
            return operation(*args, **kwargs)

        monkeypatch.setattr(owner, name, interrupt_once)
        result = engine.run()
        assert result["termination"] == "interrupted"
        assert backend.evaluations == 1
        assert engine.state["prediction_history"] == []
        assert bool(engine.state["processed_evaluations"]) is (boundary == "witnesses")
        assert engine.state["draft"]["attempt"] is not None
        assert engine.state["clauses"] == []
    with Journal(output, identity, resume=True) as journal:
        backend = AdaptiveExecution(journal, limits)
        engine = SearchEngine(backend)
        result = engine.run()
        assert result["termination"] == "observed-goals-met"
        assert backend.evaluations == 1
        assert backend.requests == [engine.best_evaluation["predicate"]]
        assert engine._required() == {"system:0", "system:4"}
        assert engine.state["work_counts"]["introduce"] == 1
        assert result["verified"] is False
        assert result["binradar_verification"] == "not_run"
        assert result["admission"]["status"] == "eligible"


def test_compact_prediction_state_never_substitutes_for_final_archive_authentication(tmp_path, monkeypatch):
    with Journal(tmp_path / "final-proof", {"case": "sparse-final-proof"}) as journal:
        backend = FiniteExecution(journal, SearchLimits(max_atoms=4))
        engine = SearchEngine(backend)
        tested = engine._run((("rax * rax >= 4",),))
        engine._save()
        assert engine.state["prediction_history"] == []
        saved_order = engine.space.capture_order()
        load = backend.load

        def corrupt_archive(reference):
            evaluated = load(reference)
            if reference == tested.reference:
                evaluated["descriptor"] = engine.baseline["descriptor"]
            return evaluated

        monkeypatch.setattr(backend, "load", corrupt_archive)
        with pytest.raises(ValueError, match="archive expression/evidence mismatch"):
            engine._authenticate_best()
        assert engine.space.capture_order() == saved_order
