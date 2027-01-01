"""Compact, origin-independent GPE candidates and observed epoch assessments."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

from binradar.general_patch import compile_patch
from binradar.gpe_evaluation import Selection

from .evaluation import _digest

VERSION = 'gpe-synthesis-v1'


@dataclass(frozen=True, slots=True)
class Candidate:
    id: str
    statement: str
    descriptor: bytes
    origin: str

    @classmethod
    def create(cls, pool, statement: str, origin: str):
        if origin not in ('fixed', 'manual', 'no-llm', 'llm'):
            raise ValueError('unknown GPE candidate origin')
        descriptor = compile_patch(statement, pool.generation.plan)
        return cls(_digest([pool.context, descriptor.hex()]), statement, descriptor, origin)

    @property
    def selection(self):
        return Selection(self.descriptor, id=1, iteration=0, statement=self.statement)

    def to_dict(self):
        return {'id': self.id, 'statement': self.statement,
                'descriptor': self.descriptor.hex(), 'origin': self.origin}

    @classmethod
    def from_dict(cls, value):
        return cls(value['id'], value['statement'], bytes.fromhex(value['descriptor']), value['origin'])


@dataclass(frozen=True, slots=True)
class Row:
    id: str
    domain: str
    scope: str
    outcome: str | None
    hits: int | None
    fired: bool
    trapped: bool
    regression: bool | None
    reason: str | None
    case_identity: str = ''
    evidence_id: str | None = None
    predicted_fired: bool | None = None
    predicted_trapped: bool | None = None
    predicted_hits: int | None = None
    divergence_index: int | None = None
    prediction_reason: str | None = None

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        return cls(**value)


@dataclass(frozen=True, slots=True)
class Report:
    candidate: Candidate
    generation_id: str
    context: str
    epoch_id: str
    scope_digest: str
    evaluation_id: str
    mode: str
    rows: tuple[Row, ...]
    exclusions: tuple[dict, ...]
    rejected: bool
    trap_witness: dict | None
    qualification: dict
    oracle_basis: dict

    @property
    def statement(self):
        return self.candidate.statement

    @property
    def descriptor(self):
        return self.candidate.descriptor

    def with_veto(self, trap=None, fixed_reason=None):
        qualification = dict(self.qualification)
        rejected = self.rejected or trap is not None
        if trap is not None:
            qualification.update(accepted=False, reason='predicate-trap')
        elif fixed_reason is not None and not rejected:
            if fixed_reason == 'normal_repair_fired' or qualification.get('accepted'):
                qualification.update(accepted=False, reason=fixed_reason)
        if fixed_reason == 'normal_repair_fired':
            qualification['stop_guard'] = True
        return replace(self, rejected=rejected,
                       trap_witness=trap if trap is not None else self.trap_witness,
                       qualification=qualification)

    def summary(self):
        domains = {}
        for domain in ('system', 'function'):
            rows = tuple(row for row in self.rows if row.domain == domain)
            domains[domain] = {
                'total': len(rows), 'known_outcomes': sum(row.outcome is not None for row in rows),
                'unknown_outcomes': sum(row.outcome is None for row in rows),
                'target_crashes': sum(row.outcome == 'target' for row in rows),
                'other_crashes': sum(row.outcome == 'other-crash' for row in rows),
                'comparable': sum(row.regression is not None for row in rows),
                'regressions': sum(row.regression is True for row in rows),
                'normal_fires': sum(row.scope == 'normal' and row.fired for row in rows),
                'known_activity': sum(row.hits is not None or row.fired or row.trapped for row in rows),
                'unknown_activity': sum(row.hits is None and not row.fired and not row.trapped for row in rows),
                'predictions': {
                    'known_firing': sum(row.predicted_fired is not None for row in rows),
                    'unknown_firing': sum(row.predicted_fired is None for row in rows),
                    'target_fires': sum(row.scope == 'target' and row.predicted_fired is True for row in rows),
                    'normal_fires': sum(row.scope == 'normal' and row.predicted_fired is True for row in rows),
                    'target_not_fired': sum(row.scope == 'target' and row.predicted_fired is False for row in rows),
                    'normal_not_fired': sum(row.scope == 'normal' and row.predicted_fired is False for row in rows),
                    'traps': sum(row.predicted_trapped is True for row in rows),
                    'unknown_traps': sum(row.predicted_trapped is None for row in rows),
                    'divergent': sum(row.divergence_index is not None for row in rows),
                },
                'repairs': sum(row.scope == 'target' and row.outcome == 'normal'
                               and row.hits is not None and row.fired and not row.trapped for row in rows),
                'traps': sum(row.trapped for row in rows),
                'gaps': sum(row.outcome is None or row.hits is None for row in rows),
                'excluded': sum(item.get('domain', '').lower() == domain for item in self.exclusions),
            }
        return {'total': len(self.rows), 'domains': domains,
                'excluded': len(self.exclusions), 'known_trap_rejected': self.rejected,
                'fixed_qualification': dict(self.qualification),
                'oracle_basis': dict(self.oracle_basis), 'verified': False}

    def to_dict(self):
        return {'format': VERSION, 'candidate': self.candidate.to_dict(),
                'generation_id': self.generation_id, 'context': self.context,
                'epoch_id': self.epoch_id, 'scope_digest': self.scope_digest,
                'evaluation_id': self.evaluation_id, 'mode': self.mode,
                'rows': [row.to_dict() for row in self.rows],
                'exclusions': [dict(item) for item in self.exclusions],
                'rejected': self.rejected, 'trap_witness': self.trap_witness,
                'qualification': dict(self.qualification), 'oracle_basis': dict(self.oracle_basis),
                'verified': False}

    @classmethod
    def from_dict(cls, value):
        if value['format'] != VERSION or value['verified'] is not False:
            raise ValueError('incompatible GPE synthesis report')
        return cls(candidate=Candidate.from_dict(value['candidate']),
                   generation_id=value['generation_id'], context=value['context'],
                   epoch_id=value['epoch_id'], scope_digest=value['scope_digest'],
                   evaluation_id=value['evaluation_id'], mode=value['mode'],
                   rows=tuple(Row.from_dict(row) for row in value['rows']),
                   exclusions=tuple(dict(item) for item in value['exclusions']),
                   rejected=value['rejected'], trap_witness=value['trap_witness'],
                   qualification=dict(value['qualification']), oracle_basis=dict(value['oracle_basis']))
