"""Project saved GPE JSON only; never authenticate artifacts or load execution code."""
from __future__ import annotations

import math
import re


_SUBJECT = 'gpe-subject-result-v1'
_PUBLICATION = 'gpe-synthesis-publication-v1'
_VERIFICATION = 'gpe-verification-v1'
_PAIRED = 'gpe-paired-result-v1'
_ORIGINS = ('fixed', 'manual', 'no-llm', 'llm')


def _object(value, label):
    if not isinstance(value, dict):
        raise ValueError(f'{label} must be an object')
    return value


def _text(value, label, *, nullable=False):
    if nullable and value is None:
        return value
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{label} must be a nonempty string')
    return value


def _count(value, label):
    if type(value) is not int or value < 0:
        raise ValueError(f'{label} must be a nonnegative integer')
    return value


def _number(value, label):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f'{label} must be a finite nonnegative number')
    return value


def _unverified(value, label, *, verification=False):
    if value.get('verified') is not False:
        raise ValueError(f'{label} requires verified=false; GPE is never FINAL')
    for key in ('verification', 'binradar_verification', 'verification_status'):
        if ((verification and key != 'verification_status') or key in value) and value.get(key) != 'not_run':
            raise ValueError(f'{label}.{key} must be not_run')
    if value.get('final_observed', False) is not False:
        raise ValueError(f'{label} cannot claim FINAL observations')


def _coverage(value, label, *, publication=False):
    if value not in (('complete', 'partial') if publication else ('complete', 'partial', 'unavailable')):
        raise ValueError(f'{label} has missing or invalid coverage')
    return value


def _publication(record):
    _object(record, 'GPE publication')
    if (record.get('format') != _PUBLICATION or record.get('kind') != 'gpe-direct-candidate'
            or record.get('status') != 'published'):
        raise ValueError('invalid saved GPE publication format/kind/status')
    _unverified(record, 'GPE publication', verification=True)
    for key in ('generation_id', 'context', 'epoch_id', 'scope_digest', 'evaluation_id'):
        _text(record.get(key), f'GPE publication.{key}')
    candidate = _object(record.get('candidate'), 'GPE candidate')
    for key in ('id', 'statement', 'descriptor'):
        _text(candidate.get(key), f'GPE candidate.{key}')
    if candidate.get('origin') not in _ORIGINS:
        raise ValueError('invalid GPE candidate origin')
    descriptor = record.get('descriptor')
    if (descriptor != candidate['descriptor'] or not isinstance(descriptor, str)
            or not re.fullmatch(r'(?:[0-9a-f]{2})+', descriptor)):
        raise ValueError('GPE candidate descriptor mismatch or malformed descriptor')
    origins = record.get('origins')
    if (not isinstance(origins, list) or any(origin not in _ORIGINS for origin in origins)
            or origins != sorted(set(origins)) or candidate['origin'] not in origins):
        raise ValueError('invalid GPE publication origin provenance')
    artifact = _object(record.get('artifact'), 'GPE artifact')
    _text(artifact.get('path'), 'GPE artifact.path')
    if not isinstance(artifact.get('sha256'), str) or not re.fullmatch(r'[0-9a-f]{64}', artifact['sha256']):
        raise ValueError('invalid GPE artifact SHA-256 metadata')
    # A path/hash pair is saved identity, not permission to open an archived binary.
    report = _object(record.get('report'), 'GPE report')
    _unverified(report, 'GPE report')
    if report.get('format') != 'gpe-synthesis-v1' or report.get('mode') != 'host':
        raise ValueError('GPE publication requires a saved host synthesis report')
    for key in ('generation_id', 'context', 'epoch_id', 'scope_digest', 'evaluation_id', 'candidate'):
        if report.get(key) != record.get(key):
            raise ValueError(f'GPE report/publication {key} mismatch')
    if report.get('rejected') is not False or report.get('trap_witness') is not None:
        raise ValueError('published GPE report claims a rejected candidate')
    rows = report.get('rows')
    exclusions = report.get('exclusions')
    if not isinstance(rows, list) or not rows or not isinstance(exclusions, list):
        raise ValueError('GPE report requires nonempty rows and explicit exclusions')
    for exclusion in exclusions:
        _object(exclusion, 'GPE exclusion')
    qualification = _object(report.get('qualification'), 'GPE qualification')
    oracle = _object(report.get('oracle_basis'), 'GPE oracle basis')
    domains = {domain: dict.fromkeys(('total', 'known_outcomes', 'unknown_outcomes', 'target_crashes',
               'other_crashes', 'comparable', 'regressions', 'normal_fires', 'repairs', 'traps', 'gaps'), 0)
               for domain in ('system', 'function')}
    seen = set()
    for item in rows:
        item = _object(item, 'GPE report row')
        identity = _text(item.get('id'), 'GPE row.id')
        if identity in seen:
            raise ValueError('duplicate GPE report row identity')
        seen.add(identity)
        domain = item.get('domain')
        if domain not in domains:
            raise ValueError('invalid GPE report row domain')
        _text(item.get('scope'), 'GPE row.scope')
        if item.get('outcome') not in (None, 'normal', 'target', 'other-crash'):
            raise ValueError('invalid GPE report row outcome')
        for key in ('fired', 'trapped'):
            if type(item.get(key)) is not bool:
                raise ValueError(f'GPE row.{key} must be boolean')
        if item['trapped']:
            raise ValueError('published GPE report contains a predicate trap')
        if item.get('regression') is not None and type(item['regression']) is not bool:
            raise ValueError('GPE row.regression must be boolean or null')
        if item.get('hits') is not None:
            _count(item['hits'], 'GPE row.hits')
        # Required nullable fields must not turn omitted evidence into a known outcome.
        if not {'outcome', 'hits', 'regression'} <= item.keys():
            raise ValueError('GPE report row is missing outcome/hits/regression metadata')
        counts = domains[domain]
        counts['total'] += 1
        counts['known_outcomes'] += item['outcome'] is not None
        counts['unknown_outcomes'] += item['outcome'] is None
        counts['target_crashes'] += item['outcome'] == 'target'
        counts['other_crashes'] += item['outcome'] == 'other-crash'
        counts['comparable'] += item['regression'] is not None
        counts['regressions'] += item['regression'] is True
        counts['normal_fires'] += item['scope'] == 'normal' and item['fired']
        counts['repairs'] += (item['scope'] == 'target' and item['outcome'] == 'normal'
                              and item['hits'] is not None and item['fired'] and not item['trapped'])
        counts['traps'] += item['trapped']
        counts['gaps'] += item['outcome'] is None or item['hits'] is None
    for domain, counts in domains.items():
        counts['excluded'] = sum(str(item.get('domain', '')).lower() == domain for item in exclusions)
    summary = _object(record.get('summary'), 'GPE summary')
    _unverified(summary, 'GPE summary')
    _count(summary.get('total'), 'GPE summary.total')
    _count(summary.get('excluded'), 'GPE summary.excluded')
    saved_domains = _object(summary.get('domains'), 'GPE summary.domains')
    for domain, counts in domains.items():
        saved_counts = _object(saved_domains.get(domain), f'GPE summary.{domain}')
        for key in counts:
            _count(saved_counts.get(key), f'GPE summary.{domain}.{key}')
    if type(summary.get('known_trap_rejected')) is not bool:
        raise ValueError('GPE summary.known_trap_rejected must be boolean')
    expected = {'total': len(rows), 'domains': domains, 'excluded': len(exclusions),
                'known_trap_rejected': False, 'fixed_qualification': qualification,
                'oracle_basis': oracle, 'verified': False}
    if summary != expected:
        raise ValueError('GPE summary disagrees with its saved synthesis report')
    if not any(counts['known_outcomes'] for counts in domains.values()):
        raise ValueError('published GPE candidate has no known host observations')
    if candidate['origin'] == 'fixed' and (qualification.get('accepted') is not True
                                          or _count(qualification.get('repairs'), 'fixed repairs') <= 0):
        raise ValueError('fixed GPE candidate has no saved observed qualification')
    coverage = _coverage(record.get('coverage'), 'GPE publication', publication=True)
    if coverage == 'complete' and (exclusions or any(counts['gaps'] for counts in domains.values())):
        raise ValueError('complete GPE publication contradicts saved gaps/exclusions')
    if 'selector' in record:
        selector = _object(record['selector'], 'GPE selector')
        _unverified(selector, 'GPE selector')
        if selector.get('descriptor') != descriptor:
            raise ValueError('GPE selector descriptor mismatch')
    return candidate, summary


def _project_verification(record):
    _object(record, 'GPE verification')
    if record.get('format') != _VERIFICATION or record.get('schema_version') != 1:
        raise ValueError('invalid GPE verification format/schema')
    verdict = record.get('verdict')
    if verdict not in ('not_rejected', 'rejected', 'unavailable'):
        raise ValueError('invalid GPE verification verdict')
    verified = record.get('verified')
    expected_verified = verdict in ('not_rejected', 'rejected')
    if verified is not expected_verified:
        raise ValueError('GPE verification verified flag disagrees with verdict')
    if record.get('final_observed') is not True:
        raise ValueError('GPE verification requires final_observed=true')
    coverage = _coverage(record.get('coverage'), 'GPE verification')
    src = _object(record.get('source_publication'), 'GPE verification.source_publication')
    for key in ('generation_id', 'epoch_id', 'candidate_id', 'statement', 'descriptor', 'artifact_path'):
        _text(src.get(key), f'GPE verification.source_publication.{key}')
    if src.get('origin') not in _ORIGINS:
        raise ValueError('invalid GPE verification candidate origin')
    if not isinstance(src.get('artifact_sha256'), str) or not re.fullmatch(r'[0-9a-f]{64}', src['artifact_sha256']):
        raise ValueError('invalid GPE verification artifact SHA-256')
    concrete = _object(record.get('concrete'), 'GPE verification.concrete')
    if concrete.get('engine') not in ('qasan', 'native'):
        raise ValueError('invalid GPE verification concrete engine')
    if concrete.get('status') not in ('not_rejected', 'rejected', 'unavailable', 'not_run'):
        raise ValueError('invalid GPE verification concrete status')
    mutation = _object(record.get('mutation'), 'GPE verification.mutation')
    if mutation.get('status') not in ('not_rejected', 'rejected', 'unavailable', 'not_run'):
        raise ValueError('invalid GPE verification mutation status')
    return {
        'mode': 'gpe',
        'format': _VERIFICATION,
        'workflow': 'gpe-verification',
        'lifecycle': 'finished',
        'synthesis_status': verdict,
        'verified': verified,
        'verification_status': verdict,
        'binradar_verification': mutation['status'],
        'final_observed': True,
        'final_admission': 'verified' if verified else 'unavailable',
        'candidate_role': 'verified',
        'coverage': coverage,
        'generation_id': src['generation_id'],
        'context': src.get('context'),
        'epoch_id': src['epoch_id'],
        'scope_digest': src.get('scope_digest'),
        'candidate_id': src['candidate_id'],
        'candidate_statement': src['statement'],
        'candidate_origin': src['origin'],
        'candidate_origins': src.get('origins'),
        'descriptor': src['descriptor'],
        'artifact_path': src['artifact_path'],
        'artifact_sha256': src['artifact_sha256'],
        'concrete_engine': concrete['engine'],
        'concrete_status': concrete['status'],
        'concrete_coverage': concrete.get('coverage'),
        'concrete_counts': concrete.get('counts'),
        'mutation_coverage': mutation.get('coverage'),
        'mutation_counts': mutation.get('counts'),
        'held_out': concrete.get('held_out'),
        'elapsed_seconds': _number(record.get('elapsed_seconds', 0.0), 'GPE verification.elapsed_seconds'),
    }


def _project_paired(record):
    _object(record, 'GPE paired result')
    if record.get('format') != _PAIRED or record.get('schema_version') != 1:
        raise ValueError('invalid GPE paired result format/schema')
    _unverified(record, 'GPE paired result', verification=True)
    status = record.get('status')
    if status not in ('evaluated', 'no_candidate', 'partial', 'infrastructure_error'):
        raise ValueError('invalid GPE paired result status')
    matched = record.get('matched')
    if type(matched) is not bool:
        raise ValueError('GPE paired result matched must be boolean')
    arms_raw = _object(record.get('arms'), 'GPE paired result.arms')
    arms = {}
    for name in ('no-llm', 'llm'):
        if name not in arms_raw:
            raise ValueError(f'GPE paired result missing {name} arm')
        arms[name] = project_gpe(arms_raw[name])
    covs = [a.get('coverage') for a in arms.values()]
    coverage = ('unavailable' if all(c == 'unavailable' for c in covs)
                else 'complete' if all(c == 'complete' for c in covs) else 'partial')
    return {
        'mode': 'gpe',
        'format': _PAIRED,
        'workflow': 'gpe-paired',
        'lifecycle': 'failed' if status == 'infrastructure_error' else 'finished' if matched else 'partial',
        'synthesis_status': status,
        'matched': matched,
        'reconciled': matched,
        'coverage': coverage,
        'generation_id': _text(record.get('generation_id'), 'GPE paired.generation_id', nullable=True),
        'final_epoch': _text(record.get('final_epoch'), 'GPE paired.final_epoch', nullable=True),
        'epoch_id': _text(record.get('final_epoch'), 'GPE paired.final_epoch', nullable=True),
        'scope_digest': _text(record.get('scope_digest'), 'GPE paired.scope_digest', nullable=True),
        'resident_id': _text(record.get('resident_id'), 'GPE paired.resident_id', nullable=True),
        'paired_arms': arms,
        'llm_slot_wait_seconds': _number(record.get('llm_slot_wait_seconds', 0.0), 'GPE paired.llm_slot_wait_seconds'),
        'elapsed_seconds': _number(record.get('elapsed_seconds', 0.0), 'GPE paired.elapsed_seconds'),
        'resource_usage': record.get('resource_usage'),
        'verified': False,
        'verification_status': 'not_run',
        'binradar_verification': 'not_run',
        'final_observed': False,
        'final_admission': 'not_applicable',
        'candidate_role': (
            'selected' if any(a.get('candidate_role') == 'selected' for a in arms.values())
            else 'checkpoint' if any(a.get('candidate_role') == 'checkpoint' for a in arms.values())
            else 'none'
        ),
    }


def project_gpe(record):
    """Return reporting fields from current saved formats, not execution admission."""
    format_ = record.get('format')
    if format_ == _VERIFICATION:
        return _project_verification(record)
    if format_ == _PAIRED:
        return _project_paired(record)
    if format_ not in (_SUBJECT, _PUBLICATION):
        raise ValueError('unrecognized saved GPE format')
    result = {'mode': 'gpe', 'format': format_,
              'workflow': 'gpe-subject' if format_ == _SUBJECT else 'gpe-publication',
              'verified': False, 'verification_status': 'not_run',
              'binradar_verification': 'not_run', 'final_observed': False,
              'final_admission': 'not_applicable', 'candidate_role': 'none'}
    if format_ == _PUBLICATION:
        publication = record
        selected = True
        result.update(lifecycle='recorded', synthesis_status='published')
    else:
        _unverified(record, 'GPE subject result', verification=True)
        status = record.get('status')
        if status not in ('evaluated', 'no_candidate', 'partial', 'infrastructure_error'):
            raise ValueError('invalid GPE subject result status')
        reconciled = record.get('reconciled')
        if type(reconciled) is not bool:
            raise ValueError('GPE subject reconciled must be boolean')
        for key in ('generation_id', 'final_epoch', 'last_completed_epoch'):
            result[key] = _text(record.get(key), f'GPE subject.{key}', nullable=True)
        if 'epoch_id' in record:
            _text(record['epoch_id'], 'GPE subject.epoch_id', nullable=True)
        if 'candidate' not in record:
            raise ValueError('GPE subject result is missing candidate metadata')
        publication = record['candidate']
        if status == 'no_candidate' and publication is not None:
            raise ValueError('GPE no_candidate result contains a candidate')
        if status == 'evaluated' and publication is None:
            raise ValueError('GPE evaluated result has no candidate')
        if status in ('partial', 'infrastructure_error') and reconciled:
            raise ValueError('partial/error GPE result cannot claim reconciliation')
        closure = _object(record.get('closure'), 'GPE closure')
        for key in ('warm', 'gaps'):
            if key in closure:
                _object(closure[key], f'GPE closure.{key}')
        if 'exclusions' in closure:
            _count(closure['exclusions'], 'GPE closure.exclusions')
        budget = _object(record.get('budget'), 'GPE budget')
        for key in ('elapsed', 'search_seconds', 'reconcile_seconds'):
            if key in budget:
                _number(budget[key], f'GPE budget.{key}')
        for key in ('evaluations', 'max_evaluations'):
            if key in budget:
                _count(budget[key], f'GPE budget.{key}')
        cleanup = _object(record.get('cleanup_gaps'), 'GPE cleanup gaps')
        _object(record.get('archive'), 'GPE archive checkpoint')
        coverage = _coverage(record.get('coverage'), 'GPE subject')
        if coverage == 'complete' and (closure.get('gaps') or closure.get('exclusions')
                                       or status in ('partial', 'infrastructure_error')):
            raise ValueError('complete GPE subject coverage contradicts closure/status')
        result.update(synthesis_status=status, reconciled=reconciled, coverage=coverage,
                      lifecycle=('failed' if status == 'infrastructure_error' else
                                 'finished' if reconciled else 'partial'),
                      closure=closure, budget=budget, cleanup_gaps=cleanup,
                      elapsed_seconds=_number(record.get('elapsed_seconds'), 'GPE elapsed_seconds'),
                      termination=record.get('reason'),
                      run_error=record.get('reason') if status == 'infrastructure_error' else None,
                      epoch_id=record.get('epoch_id', record.get('final_epoch')))
        selected = status == 'evaluated' and reconciled
    if publication is None:
        if result['coverage'] == 'complete':
            raise ValueError('GPE subject without a candidate cannot claim complete coverage')
        return result
    candidate, summary = _publication(publication)
    if format_ == _SUBJECT:
        if publication['generation_id'] != result['generation_id']:
            raise ValueError('GPE subject/publication generation mismatch')
        if selected and (not result['final_epoch'] or publication['epoch_id'] != result['final_epoch']
                         or result['last_completed_epoch'] != result['final_epoch']
                         or result['epoch_id'] != result['final_epoch']):
            raise ValueError('reconciled GPE candidate does not match the completed final epoch')
        if result['coverage'] == 'complete' and publication['coverage'] != 'complete':
            raise ValueError('complete GPE subject coverage contradicts its publication')
    if selected:
        result.update(candidate_role='selected', publication_status='published',
                      candidate_id=candidate['id'], candidate_statement=candidate['statement'],
                      candidate_origin=candidate['origin'], candidate_origins=publication['origins'],
                      descriptor=publication['descriptor'], generation_id=publication['generation_id'],
                      context=publication['context'], epoch_id=publication['epoch_id'],
                      scope_digest=publication['scope_digest'], gpe_summary=summary,
                      artifact_kind=publication['kind'], artifact_path=publication['artifact']['path'],
                      artifact_sha256=publication['artifact']['sha256'])
        if format_ == _PUBLICATION:
            result['coverage'] = publication['coverage']
    else:
        result.update(candidate_role='checkpoint', checkpoint_candidate_id=candidate['id'],
                      checkpoint_statement=candidate['statement'], checkpoint_status='unreconciled',
                      checkpoint_epoch_id=publication['epoch_id'],
                      checkpoint_candidate_origin=candidate['origin'], gpe_checkpoint_summary=summary)
    return result
