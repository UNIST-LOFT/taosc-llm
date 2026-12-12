"""Candidate grammar and lowering shared by synthesis, evaluation and builds."""

from __future__ import annotations

from dataclasses import dataclass

from binradar import binradar_taosc_predicates as predicates


@dataclass(frozen=True)
class Candidate:
    expression: str
    source_predicate: str
    descriptor: str
    parsed: predicates.ParsedPredicate
    family: predicates.PredicateFamily
    required_stack_bytes: int


def _family(patch_format: str) -> predicates.PredicateFamily:
    if patch_format not in ("ERM generic", "ERM CWE-805"):
        raise ValueError(f"unsupported patch-format: {patch_format!r}; require ERM generic or ERM CWE-805")
    return predicates.PATCH_FORMAT_TO_FAMILY[patch_format]


def parse_candidate(patch_format: str, expression: str, *, observation_count: int | None = None) -> Candidate:
    """Lower a repair expression using BinRadar's existing family semantics."""
    family = _family(patch_format)
    if not isinstance(expression, str):
        raise ValueError("predicate must be a string")
    if len(expression.encode("utf-8")) > predicates.MAX_SOURCE_BYTES:
        raise ValueError(f"predicate exceeds {predicates.MAX_SOURCE_BYTES} UTF-8 bytes")
    normalized = " ".join(expression.split())
    if family == predicates.PredicateFamily.GENERIC_ERM:
        predicates.predicate_to_patch_str(normalized)
        source = f"({normalized}) == 0"
        parsed = predicates.predicate_to_branch_patch_str(source)
    else:
        source = normalized
        parsed = predicates.parse_CWE805_predicate(source)
    if observation_count is not None:
        predicates.validate_predicate_observations(parsed, observation_count)
    return Candidate(normalized, source, predicates.predicate_descriptor(parsed),
                     parsed, family, predicates.predicate_stack_bytes(parsed))


def grammar_contract(patch_format: str, *, observation_count: int = 0) -> dict:
    """Describe the closed model grammar, not arbitrary compilable C."""
    family = _family(patch_format)
    common = {"patch_format": patch_format, "family": family.value,
              "registers": list(predicates.REGISTER_TO_VAR),
              "observations": {"count": observation_count, "value": "oN", "validity": "valid(oN)",
                               "availability": "Only bound slots 0 <= N < count; unavailable evaluated values trap (branch 2); validity never traps; guard values with valid(oN) && ..."},
              "limits": {"source_utf8_bytes": predicates.MAX_SOURCE_BYTES,
                         "descriptor_bytes_excluding_nul": predicates.MAX_DESCRIPTOR_BYTES,
                         "expression_depth": predicates.MAX_EXPR_DEPTH,
                         "depth_counting": "root is 1; descriptor envelope excluded; safe lowering must also fit",
                         "register_index": "0..15", "stack_index": "0..65535"},
              "logical": "&& binds tighter than ||; left-to-right short circuit; visited traps are sticky branch 2; skipped operands are still fully validated"}
    if family == predicates.PredicateFamily.GENERIC_ERM:
        return {**common,
                "semantics": "Repair when expression is nonzero; signed i64 BinRadar/Taosc arithmetic; traps are unavailable, never a repair.",
                "constants": {key: str(value) for key, value in predicates.CONSTANTS.items()},
                "operands": "lowercase registers, bound oN observations, valid(oN), decimal integer literals, named constants only",
                "unary": ["+", "-", "~"],
                "precedence_low_to_high": ["||", "&&", "|", "^", "&", "== !=", "< <= > >=", "<< >>", "+ -", "* / %"],
                "boolean_result": "&& and || return exactly 0 or 1; bitwise & and | are unchanged",
                "grouping": "parentheses; binary chains associate left; unary + - ~ bind tightest; logical ! is unsupported"}
    return {**common,
            "semantics": "Evaluate the entire safe tree against the SAME tracked allocation clamp, in raw clamp index order 255..0. First true gives original flow (branch 0); all false repairs (branch 1); any visited size multiplication overflow immediately traps (branch 2), even if a later clamp could match.",
            "pointer": "CELL >= i->begin && CELL < i->end (identical CELL occurrences)",
            "pointer_cells": ["s->REGISTER", "((uint64_t *)s->rsp)[INDEX]", "oN"],
            "size": "SCALE * CELL < i->end - i->begin or SCALE * CELL <= i->end - i->begin; <= requires begin < end, even for size zero",
            "observation_comparison": "oN OP s->REGISTER, oN OP oM or oN OP UINT64_DECIMAL; OP is == != < <= > >=; unsigned 64-bit, independent of clamp contents, including empty slots. Decimal literals must be in 0..18446744073709551615. Guard both observations if needed.",
            "size_cells": ["s->REGISTER", "((uint8_t *)s->rsp)[INDEX]", "((uint16_t *)s->rsp)[INDEX]", "((uint32_t *)s->rsp)[INDEX]", "oN"],
            "scales": [1, 2, 4, 8],
            "index": "decimal integer 0..65535; captured stack must include every complete cell in the whole tree, including skipped leaves",
            "availability_guard": "!valid(oN) is true exactly for non-OK status. Use !valid(oN) || (oN >= s->rdx) to preserve flow when unavailable, valid(oN) && (oN >= s->rdx) to reject that safe alternative instead.",
            "syntax": "Canonical pointer, size, observation comparison, valid(oN) and !valid(oN) atoms as shown, combined with parentheses, && and || only; no general negation, arbitrary C or extra memory loads"}
