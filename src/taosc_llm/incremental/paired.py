"""Matched paired GPE execution sharing sealed evidence and one resident parent.

Runs one concurrent concrete/warm/resident/no-LLM phase, then executes the
slot-gated LLM arm on the exact same frozen generation, neutral EvidencePool,
sealed final epoch, and live resident inventory with a private candidate cache.
"""
from __future__ import annotations

from contextlib import ExitStack
import math
import os
from pathlib import Path
import resource
import time

from binradar.gpe_generation import _output_lock

from ..llm_slots import LlmSlots, default_slot_dir
from .coordinator import Coordinator, EpochPolicy
from .journal import Limits
from .publication import _atomic, _json
from .session import Session

FORMAT = 'gpe-paired-result-v1'
SCHEMA_VERSION = 1


def _dir_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except OSError:
                pass
    return total


def _emit(progress_file: Path | None, phase: str, **extra) -> None:
    if progress_file is None:
        return
    try:
        progress_file.parent.mkdir(parents=True, exist_ok=True)
        _atomic(progress_file, _json({'phase': phase, 'mode': 'paired', 'updated': time.time(), **extra}))
    except OSError:
        pass


def run_paired(
    output: Path,
    *,
    source: Path | None = None,
    generation: Path | None = None,
    concrete_run: Path | None = None,
    resident_run: Path | None = None,
    system_only: bool = False,
    limits: Limits = Limits(),
    policy: EpochPolicy = EpochPolicy(),
    workers: int = 4,
    case_timeout: float = 60,
    memory_mb: int = 6144,
    normal_exit: int = 0,
    weakness: str | None = None,
    max_atoms: int = 1024,
    beam_width: int = 12,
    rounds: int = 4,
    provider_env: Path | None = None,
    llm_timeout: float = 3600.0,
    llm_mode: str = 'llm',
    llm_statement: str | None = None,
    slice_seconds: float = 30,
    shortlist_size: int = 8,
    destination: int | None = None,
    observation_plan: Path | None = None,
    planner_timeout: float = 1800,
    child_timeout: int = 60,
    attempts: int = 0,
    entrypoint: int | None = None,
    progress_file: Path | None = None,
    llm_slots: int | None = None,
    llm_slot_dir: Path | None = None,
    overwrite: bool = False,
) -> dict:
    """Execute matched no-LLM and LLM arms on one sealed final epoch and resident."""
    if not math.isfinite(llm_timeout) or llm_timeout <= 0:
        raise ValueError('llm_timeout must be finite positive seconds')
    if llm_mode not in ('llm', 'manual', 'no-llm'):
        raise ValueError('paired second arm mode must be llm, manual, or no-llm')
    if llm_slots is not None and (type(llm_slots) is not int or llm_slots < 1):
        raise ValueError('llm_slots must be a positive integer')

    out_dir = Path(output).resolve()
    progress = None if progress_file is None else Path(progress_file).resolve()
    slot_dir = None if llm_slot_dir is None else Path(llm_slot_dir).resolve()
    provider = None if provider_env is None else str(Path(provider_env).resolve())

    started = time.monotonic()
    ru_start = resource.getrusage(resource.RUSAGE_CHILDREN)
    no_llm_dir = out_dir / 'arms' / 'no-llm'
    llm_dir = out_dir / 'arms' / 'llm'

    paired_state: dict = {
        'llm_result': None,
        'scope_digest': None,
        'resident_id': None,
        'execution_sha256': None,
        'llm_slot_wait_seconds': 0.0,
    }

    def run_second_arm(coord: Coordinator, no_llm_raw: dict) -> None:
        final_epoch = coord.journal.get('final_epoch')
        if not final_epoch or coord.pool is None:
            return
        epoch = coord.pool.epoch(final_epoch)
        paired_state['scope_digest'] = epoch.scope_digest
        if coord.pinned_resident:
            paired_state['resident_id'] = coord.pinned_resident.get('resident_id')
            paired_state['execution_sha256'] = coord.pinned_resident.get('execution_sha256')
        elif coord.resident_client is not None and coord.resident_client._inventory is not None:
            inv = coord.resident_client._inventory
            paired_state['resident_id'] = inv.resident_id
            paired_state['execution_sha256'] = inv.execution_sha256

        # Acquire shared LLM slot ONLY around the second arm, never during
        # concrete collection, warming, resident generation, or no-LLM.
        slot_stack = ExitStack()
        arm_start = time.monotonic()
        try:
            if llm_slots is not None:
                _emit(progress, 'WAIT_LLM', epoch_id=final_epoch)
                wait_begin = time.monotonic()
                pool = LlmSlots(slot_dir or default_slot_dir(), llm_slots)
                slot_stack.enter_context(pool.acquire(lambda: None))
                paired_state['llm_slot_wait_seconds'] = max(0.0, time.monotonic() - wait_begin)
            _emit(progress, 'LLM', epoch_id=final_epoch)
            llm_dir.mkdir(parents=True, exist_ok=True)
            arm_search_start = time.monotonic()
            with Session(
                coord.pool,
                epoch_id=final_epoch,
                output=llm_dir / 'search',
                cache_dir=llm_dir / 'cache',
                shortlist_size=shortlist_size,
                overwrite=True,
            ) as session:
                search_res = session.search(
                    mode=llm_mode,
                    weakness=weakness,
                    statement=llm_statement,
                    max_evaluations=limits.max_evaluations,
                    timeout=llm_timeout,
                    max_atoms=max_atoms,
                    beam_width=beam_width,
                    rounds=rounds,
                    provider_env=provider,
                )
            arm_elapsed = max(0.0, time.monotonic() - arm_search_start)
            cand = search_res.get('candidate')
            status = search_res.get('status', 'no_candidate')
            reconciled = status in ('evaluated', 'no_candidate')
            closure = coord.journal.get('closure', {})
            excluded = bool(closure.get('exclusions'))
            coverage = (
                'partial'
                if coord.gaps or excluded or status in ('partial', 'infrastructure_error')
                or (cand is not None and cand.get('coverage') == 'partial')
                else 'complete' if cand is not None else 'unavailable'
            )
            llm_record = {
                'format': 'gpe-subject-result-v1',
                'status': status,
                'reason': search_res.get('reason'),
                'candidate': cand,
                'reconciled': reconciled,
                'generation_id': coord.generation.generation_id,
                'epoch_id': final_epoch,
                'final_epoch': final_epoch,
                'last_completed_epoch': final_epoch if reconciled else None,
                'closure': closure,
                'archive': {'evaluations': search_res.get('evaluations', 0)},
                'budget': {
                    'elapsed': arm_elapsed,
                    'search_seconds': arm_elapsed,
                    'reconcile_seconds': 0.0,
                    'evaluations': search_res.get('evaluations', 0),
                    'max_evaluations': limits.max_evaluations,
                },
                'cleanup_gaps': {},
                'elapsed_seconds': arm_elapsed,
                'coverage': coverage,
                'verified': False,
                'verification': 'not_run',
                'binradar_verification': 'not_run',
            }
        except (OSError, ValueError, RuntimeError) as exc:
            arm_elapsed = max(0.0, time.monotonic() - arm_start)
            llm_record = {
                'format': 'gpe-subject-result-v1',
                'status': 'infrastructure_error',
                'reason': str(exc),
                'error_type': type(exc).__name__,
                'candidate': None,
                'reconciled': False,
                'generation_id': coord.generation.generation_id if coord.generation else None,
                'epoch_id': final_epoch,
                'final_epoch': final_epoch,
                'last_completed_epoch': None,
                'closure': coord.journal.get('closure', {}),
                'archive': {},
                'budget': {
                    'elapsed': arm_elapsed,
                    'search_seconds': 0.0,
                    'reconcile_seconds': 0.0,
                    'evaluations': 0,
                    'max_evaluations': limits.max_evaluations,
                },
                'cleanup_gaps': {},
                'elapsed_seconds': arm_elapsed,
                'coverage': 'partial',
                'verified': False,
                'verification': 'not_run',
                'binradar_verification': 'not_run',
            }
        finally:
            slot_stack.close()
        llm_dir.mkdir(parents=True, exist_ok=True)
        _atomic(llm_dir / 'result.json', _json(llm_record))
        paired_state['llm_result'] = llm_record

    with _output_lock(out_dir):
        out_dir.mkdir(parents=True, exist_ok=True)
        no_llm_search = {
            'mode': 'no-llm',
            'statement': None,
            'weakness': weakness,
            'max_atoms': max_atoms,
            'beam_width': beam_width,
            'rounds': rounds,
            'provider_env': None,
        }
        coord = Coordinator(
            no_llm_dir,
            source=source,
            generation=generation,
            concrete_run=concrete_run,
            resident_run=resident_run,
            system_only=system_only,
            limits=limits,
            policy=policy,
            workers=workers,
            case_timeout=case_timeout,
            memory_mb=memory_mb,
            normal_exit=normal_exit,
            search=no_llm_search,
            slice_seconds=slice_seconds,
            shortlist_size=shortlist_size,
            destination=destination,
            observation_plan=observation_plan,
            planner_timeout=planner_timeout,
            child_timeout=child_timeout,
            attempts=attempts,
            entrypoint=entrypoint,
            overwrite=overwrite,
            progress_file=progress,
            post_reconcile_hook=run_second_arm,
        )
        no_llm_result = coord.run()

        llm_result = paired_state['llm_result']
        if llm_result is None:
            llm_result = {
                'format': 'gpe-subject-result-v1',
                'status': 'partial' if no_llm_result.get('status') == 'partial' else 'infrastructure_error',
                'reason': f"skipped-after-no-llm:{no_llm_result.get('status')}",
                'candidate': None,
                'reconciled': False,
                'generation_id': no_llm_result.get('generation_id'),
                'final_epoch': no_llm_result.get('final_epoch'),
                'last_completed_epoch': None,
                'closure': no_llm_result.get('closure', {}),
                'archive': {},
                'budget': {'elapsed': 0.0, 'search_seconds': 0.0, 'reconcile_seconds': 0.0,
                           'evaluations': 0, 'max_evaluations': limits.max_evaluations},
                'cleanup_gaps': {},
                'elapsed_seconds': 0.0,
                'coverage': 'unavailable',
                'verified': False,
                'verification': 'not_run',
                'binradar_verification': 'not_run',
            }
            llm_dir.mkdir(parents=True, exist_ok=True)
            _atomic(llm_dir / 'result.json', _json(llm_result))

        gen_id = no_llm_result.get('generation_id')
        final_epoch = no_llm_result.get('final_epoch')
        scope_digest = paired_state['scope_digest']
        if scope_digest is None:
            for arm in (no_llm_result, llm_result):
                cand = arm.get('candidate')
                if isinstance(cand, dict) and cand.get('scope_digest'):
                    scope_digest = cand['scope_digest']
                    break

        matched = bool(
            gen_id
            and final_epoch
            and no_llm_result.get('reconciled') is True
            and llm_result.get('reconciled') is True
            and llm_result.get('generation_id') == gen_id
            and llm_result.get('final_epoch') == final_epoch
        )
        ru_end = resource.getrusage(resource.RUSAGE_CHILDREN)
        elapsed = max(0.0, time.monotonic() - started)
        paired_record = {
            'format': FORMAT,
            'schema_version': SCHEMA_VERSION,
            'status': (
                'infrastructure_error'
                if 'infrastructure_error' in (no_llm_result.get('status'), llm_result.get('status'))
                else 'evaluated'
                if any(a.get('status') == 'evaluated' for a in (no_llm_result, llm_result))
                else 'no_candidate'
                if matched
                else 'partial'
            ),
            'matched': matched,
            'generation_id': gen_id,
            'final_epoch': final_epoch,
            'scope_digest': scope_digest,
            'resident_id': paired_state['resident_id'],
            'execution_sha256': paired_state['execution_sha256'],
            'arm_paths': {
                'no-llm': str(no_llm_dir),
                'llm': str(llm_dir),
            },
            'arms': {
                'no-llm': no_llm_result,
                'llm': llm_result,
            },
            'llm_slot_wait_seconds': paired_state['llm_slot_wait_seconds'],
            'elapsed_seconds': elapsed,
            'resource_usage': {
                'wall_seconds': elapsed,
                'child_user_seconds': max(0.0, ru_end.ru_utime - ru_start.ru_utime),
                'child_system_seconds': max(0.0, ru_end.ru_stime - ru_start.ru_stime),
                'child_max_rss_kb': ru_end.ru_maxrss,
                'output_disk_bytes': _dir_bytes(out_dir),
            },
            'verified': False,
            'verification': 'not_run',
            'binradar_verification': 'not_run',
        }
        _atomic(out_dir / 'paired-result.json', _json(paired_record))
        _emit(progress, 'DONE', status=paired_record['status'], matched=matched, run_directory=str(out_dir))
        return paired_record


def add_paired_arguments(commands) -> None:
    parser = commands.add_parser(
        'coordinate-paired',
        help='run matched no-LLM and slot-gated LLM GPE search on one sealed epoch and resident',
    )
    parser.add_argument('--source', type=Path, help='immutable taosc-init workdir for fresh producers')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--generation', type=Path, help='reuse this frozen generation with --concrete-run')
    parser.add_argument('--concrete-run', type=Path, help='reuse a committed original producer; never start a duplicate')
    parser.add_argument('--resident-run', type=Path, help='borrow the exact existing resident; never stop it')
    parser.add_argument('--system-only', action='store_true')
    parser.add_argument('--subject-timeout', type=float, default=7200)
    parser.add_argument('--collect-until', type=float)
    parser.add_argument('--search-until', type=float)
    parser.add_argument('--drain-timeout', type=float, default=60)
    parser.add_argument('--cleanup-reserve', type=float, default=60)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--case-timeout', type=float, default=60)
    parser.add_argument('--memory-mb', type=int, default=6144)
    parser.add_argument('--normal-exit', type=int, default=0)
    parser.add_argument('--first-cases', type=int, default=32)
    parser.add_argument('--first-wait', type=float, default=120)
    parser.add_argument('--drained-wait', type=float, default=30)
    parser.add_argument('--epoch-cases', type=int, default=64)
    parser.add_argument('--epoch-interval', type=float, default=300)
    parser.add_argument('--priority-cooldown', type=float, default=60)
    parser.add_argument('--search-slice', type=float, default=30)
    parser.add_argument('--llm-timeout', type=float, default=3600)
    parser.add_argument('--shortlist-size', type=int, default=8)
    parser.add_argument('--weakness')
    parser.add_argument('--max-evaluations', type=int, default=512)
    parser.add_argument('--max-atoms', type=int, default=1024)
    parser.add_argument('--beam-width', type=int, default=12)
    parser.add_argument('--rounds', type=int, default=4)
    parser.add_argument('--provider-env', type=Path)
    parser.add_argument('--destination', type=lambda value: int(value, 16))
    parser.add_argument('--observation-plan', type=Path)
    parser.add_argument('--planner-timeout', type=float, default=1800)
    parser.add_argument('--child-timeout', type=int, default=60)
    parser.add_argument('--attempts', type=int, default=0)
    parser.add_argument('--entrypoint', type=lambda value: int(value, 16))
    parser.add_argument('--progress-file', type=Path)
    parser.add_argument('--llm-slots', type=int)
    parser.add_argument('--llm-slot-dir', type=Path)
    parser.add_argument('--overwrite', action='store_true')


def run_paired_arguments(args) -> dict:
    end = args.subject_timeout
    limits = Limits(
        end=end,
        collect=end - 900 if args.collect_until is None else args.collect_until,
        search=end - 300 if args.search_until is None else args.search_until,
        drain=args.drain_timeout,
        cleanup=args.cleanup_reserve,
        max_evaluations=args.max_evaluations,
    )
    policy = EpochPolicy(
        first_cases=args.first_cases,
        first_wait=args.first_wait,
        drained_wait=args.drained_wait,
        growth_cases=args.epoch_cases,
        interval=args.epoch_interval,
        priority_cooldown=args.priority_cooldown,
    )
    return run_paired(
        args.output,
        source=args.source,
        generation=args.generation,
        concrete_run=args.concrete_run,
        resident_run=args.resident_run,
        system_only=args.system_only,
        limits=limits,
        policy=policy,
        workers=args.workers,
        case_timeout=args.case_timeout,
        memory_mb=args.memory_mb,
        normal_exit=args.normal_exit,
        weakness=args.weakness,
        max_atoms=args.max_atoms,
        beam_width=args.beam_width,
        rounds=args.rounds,
        provider_env=args.provider_env,
        llm_timeout=args.llm_timeout,
        slice_seconds=args.search_slice,
        shortlist_size=args.shortlist_size,
        destination=args.destination,
        observation_plan=args.observation_plan,
        planner_timeout=args.planner_timeout,
        child_timeout=args.child_timeout,
        attempts=args.attempts,
        entrypoint=args.entrypoint,
        progress_file=args.progress_file,
        llm_slots=args.llm_slots,
        llm_slot_dir=args.llm_slot_dir,
        overwrite=args.overwrite,
    )
