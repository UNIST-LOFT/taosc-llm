"""One Pi operation: bounded JSONL, separate credentials, explicit settlement."""

import asyncio
import json
import os
import re
import shutil
import sys
import time
import uuid
from collections.abc import Awaitable, Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from binradar.native_exec import native_environment

from .context import SynthesisContext, strict_json
from .evaluation import HostEvaluationBudgetExhausted
from .family import parse_candidate
from .native import kill_process
from .provider import ProviderConfig

MAX_FRAME = 4 * 1024 * 1024
SESSION_REVIEW_MAX_TOKENS = 32768
DEFAULT_SYNTHESIS_TIMEOUT = 10800.0
_SETTLEMENT_SECONDS = 20
# Reserve wrap-up headroom inside test_candidate so slow/looping candidates can
# drain in-flight children and return host_evaluation_budget_exhausted cleanly.
_HOST_EVAL_SOFT_RESERVE_SECONDS = 120.0
# Optional overall synthesis wall-clock deadline shared across refinement rounds.
_SYNTHESIS_DEADLINE: ContextVar[float | None] = ContextVar("taosc_llm_synthesis_deadline", default=None)
# Load the worker alongside the Python protocol, not after a potentially long
# preparation or between attempts from an editable, possibly updated checkout.
_ADAPTER = files("taosc_llm").joinpath("pi/adapter.mjs")
_ADAPTER_SOURCE = _ADAPTER.read_bytes()


def review_max_tokens(provider: ProviderConfig) -> int:
    """Keep optional review output separate from the synthesis token budget."""
    return min(provider.max_tokens, SESSION_REVIEW_MAX_TOKENS)


class AdapterError(RuntimeError):
    pass


def adapter_command(sdk_root: Path | None = None) -> list[str]:
    root = sdk_root or os.environ.get("TAOSC_LLM_PI_SDK_ROOT")
    if root is None:
        raise AdapterError("provide --pi-sdk-root or install the Guix package")
    root = Path(root).resolve(strict=True)
    for name in ("pi-coding-agent", "pi-ai"):
        path = root / "node_modules" / "@earendil-works" / name / "package.json"
        try:
            metadata = json.loads(path.read_text())
        except (OSError, ValueError):
            raise AdapterError("pinned Pi SDK installation is unavailable") from None
        if metadata.get("name") != "@earendil-works/" + name or metadata.get("version") != "1.4.0":
            raise AdapterError("Pi SDK 1.4.0 is required")
    node = shutil.which(os.environ.get("TAOSC_LLM_NODE", "node"))
    if node is None:
        raise AdapterError("Node >=22.19 is required")
    return [node, str(_ADAPTER), "--sdk-root", str(root)]


@contextmanager
def pinned_adapter(command: list[str]):
    """Keep one private ESM entry point for the run, retaining Node flags and SDK root."""
    if str(_ADAPTER) not in command:
        yield command
        return
    with TemporaryDirectory(prefix="taosc-llm-adapter-") as directory:
        entry = Path(directory) / "adapter.mjs"
        entry.write_bytes(_ADAPTER_SOURCE)
        entry.chmod(0o400)
        pinned = command.copy()
        pinned[pinned.index(str(_ADAPTER))] = str(entry)
        yield pinned


@dataclass(frozen=True)
class FinalReview:
    """The host verdict is frozen, even if review preparation yielded no prompt."""

    prompt: str | None
    deadline: float | None = None


def _synthesis_prompt(context: SynthesisContext, provider: ProviderConfig, *,
                      synthesis_remaining_ms: int, session_feedback: bool) -> str:
    budgets = {key: getattr(provider, key) for key in (
        "context_window", "max_tokens", "timeout_seconds", "max_turns", "max_tool_calls")}
    budgets["synthesis_remaining_seconds"] = synthesis_remaining_ms / 1000
    review = (" After the host outcome, a separate tool-free Markdown review may be requested in this session."
              if session_feedback else "")
    # Put the authoritative identity after all untrusted evidence and historical responses.
    identity = {"schema_version": 1, "context_id": context.context_id}
    return (context.initial_prompt() + "\nHost client budgets (not provider maxima): " + json.dumps(budgets)
            + ". All rounds, model calls, tools and final evaluation share the synthesis deadline."
            + " Only test_candidate pauses the provider clock, never the synthesis clock."
            + " Each reply reports used/remaining/limit for tool_calls, model_turns and this attempt's synthesis_seconds."
            + " Invalid requests and automatic host evaluations spend tool calls too. At 80% of any budget, stop broad"
            + " exploration and finish with the best tested candidate, or abstain if none is suitable."
            + " With zero tool calls remaining or on the final model turn, tools are removed: submit your final JSON."
            + " evaluate_predicate itself is offline. During synthesis, eligible results with no known traps and more"
            + " unknown than known outcomes may trigger automatic_host_evaluation: a separate test_candidate of the same"
            + " predicate, costing one more tool call and host time. It skips already host-tested predicates and pauses"
            + " at 80% tool usage (limits >=10) or low host headroom. If needed, explicitly call test_candidate."
            + " Explicit test_candidate may return host_evaluation_budget_low (when remaining synthesis time is shorter"
            + " than the previous host test) or host_evaluation_budget_exhausted (stopped early without publishing"
            + " a handle to preserve wrap-up headroom). Submitting an already host-tested predicate (from"
            + " test_candidate or automatic_host_evaluation) reuses its completed host evaluation immediately without"
            + " re-running host execution, whereas submitting a new predicate checked only offline triggers a fresh"
            + " post-proposal host evaluation under this same synthesis deadline. When host_evaluation_budget_low or"
            + " host_evaluation_budget_exhausted occurs, submit your best already host-tested candidate or abstain—"
            + "do not submit an untested offline predicate when remaining time is shorter than a host evaluation."
            + " For get_case/list_cases host candidate witnesses use automatic_host_evaluation.result.result_id,"
            + " not the outer offline result_id. Offline inference never becomes execution evidence."
            + " Automatic context summaries share max_turns and the synthesis time budget;"
            + " summaries are fallible memory, not new evidence. Retrieve exact host details when needed."
            + " Synthesis phase: inspect the supplied inline evidence; evaluate the exact final predicate."
            + review + "\nHost proposal contract for THIS round: use this context_id in every tool call. "
            "Copy both fixed fields into your final JSON: " + json.dumps(identity) + ". "
            "Seven keys TOTAL: schema_version, context_id, decision, predicate, evidence_ids, assumptions, reason. "
            "Put commentary in assumptions or reason only; stop at the closing brace. "
            "Cite only case_id, result_id or evidence_id values shown by the host; never guess handles "
            "or copy them from a rejected proposal. Use evidence_ids=[] if unsure. "
            "To keep the incumbent, abstain with predicate=null. Resubmitting any previously adjudicated "
            "predicate ends refinement without another post-proposal evaluation.")


async def run_adapter(context: SynthesisContext, provider: ProviderConfig,
                      command: list[str], run_id: str, journal: Path, *,
                      on_complete: Callable[[dict], Awaitable[FinalReview | None]] | None = None,
                      gpe_prompt: str | None = None) -> dict:
    """Own one SDK worker through synthesis and optional final-outcome review.

    on_complete receives the settled synthesis terminal while the original session
    stays live. Its awaited host work is outside the provider deadline. None
    requires a successful session release before the next round; FinalReview
    makes subsequent errors diagnostic. Only a prompt admits another model call.
    """
    process = None
    terminal = None
    seen = set()
    # The initial prompt already supplies the frozen model-safe projection.
    inspected = bool(context.projection)
    checked = set()
    tool_cancelled = Event()
    tool_deadline = None
    soft_eval_deadline = None
    synthesis_deadline = _SYNTHESIS_DEADLINE.get()

    def check_tool_operation():
        now = time.monotonic()
        if tool_cancelled.is_set() or (tool_deadline is not None and now >= tool_deadline):
            # Tool dispatch sanitizes this to a failed tool response. Interrupted
            # evaluations publish no result; an in-flight native child may drain.
            raise TimeoutError("host tool operation stopped")
        if soft_eval_deadline is not None and now >= soft_eval_deadline:
            raise HostEvaluationBudgetExhausted("host evaluation budget nearly exhausted")

    request_id = uuid.uuid4().hex
    read_fd, write_fd = os.pipe()
    key_bytes = json.dumps({"api_key": provider.api_key}).encode()
    if len(key_bytes) > 65536:
        os.close(read_fd)
        os.close(write_fd)
        raise AdapterError("provider credential exceeds transport bound")

    def encode(frame):
        payload = json.dumps(frame, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
        if provider.api_key in payload or len(payload.encode()) > MAX_FRAME:
            raise AdapterError("unsafe or oversized adapter payload")
        return (payload + "\n").encode()

    with TemporaryDirectory(prefix="taosc-llm-pi-") as private, journal.open("x", encoding="utf-8") as log:
        os.chmod(journal, 0o600)
        envelope = {"protocol_version": 1, "run_id": run_id}

        def record(direction, frame):
            log.write(json.dumps({"direction": direction, "frame": frame}, ensure_ascii=True) + "\n")
            log.flush()

        async def send(frame):
            assert process is not None and process.stdin is not None
            payload = encode(frame)
            process.stdin.write(payload)
            await process.stdin.drain()
            record("host", frame)

        def receive(line):
            if not line or len(line) > MAX_FRAME + 1 or not line.endswith(b"\n"):
                raise AdapterError("missing or oversized adapter frame")
            # Private diagnostics are persisted separately; stdout stays bounded and credential-free.
            if provider.api_key.encode() in line:
                raise AdapterError("credential detected in adapter output")
            try:
                frame = strict_json(line.decode("utf-8"))
            except (ValueError, UnicodeError, RecursionError):
                raise AdapterError("invalid adapter JSON") from None
            if (not isinstance(frame, dict) or frame.get("protocol_version") != 1
                    or frame.get("run_id") != run_id or not isinstance(frame.get("request_id"), str)):
                raise AdapterError("invalid adapter envelope")
            return frame

        def final(frame):
            common = {"protocol_version", "run_id", "request_id", "type", "remote_settled", "request_count"}
            fields = ({"final_text", "tool_calls", "model_turns", "usage", "active_tools", "provider_metadata"}
                      if frame["type"] == "turn_complete"
                      else {"error_code", "retry_after_seconds", "http_status"})
            if (set(frame) != common | fields or frame["request_id"] != request_id
                    or type(frame["remote_settled"]) is not bool
                    or type(frame["request_count"]) is not int or frame["request_count"] < 0):
                raise AdapterError("invalid adapter terminal frame")
            if frame["type"] == "turn_complete":
                if (not isinstance(frame["final_text"], str) or not frame["remote_settled"]
                        or set(frame["active_tools"]) != {item["name"] for item in context.tool_definitions()}):
                    raise AdapterError("unsettled or unisolated adapter completion")
            elif not isinstance(frame["error_code"], str) or not re.fullmatch(r"[a-z_]+", frame["error_code"]):
                raise AdapterError("invalid adapter failure code")
            return frame

        async def before_settlement(awaitable):
            # Recompute from the absolute deadline; no fresh budget per frame.
            return await asyncio.wait_for(awaitable, tool_deadline + _SETTLEMENT_SECONDS - time.monotonic())

        async def dispatch(frame):
            task = asyncio.create_task(asyncio.to_thread(
                context.call_tool, frame["tool"], frame["arguments"],
                operation_check=check_tool_operation))
            try:
                return await asyncio.shield(task)
            except asyncio.CancelledError:
                tool_cancelled.set()
                await task  # Drain admitted native work before disposing the worker.
                raise

        async def conversation():
            nonlocal inspected, tool_deadline, soft_eval_deadline
            assert process is not None and process.stdout is not None
            tool_transport_closed = False
            host_expired = False
            while True:
                frame = receive(await before_settlement(process.stdout.readline()))
                if frame["type"] in ("turn_complete", "turn_failed"):
                    result = final(frame)
                    if host_expired and frame["type"] != "turn_failed":
                        raise AdapterError("completion after host evaluation timeout")
                    record("adapter", frame)
                    result["host_inspected_context"] = inspected
                    result["host_checked_predicates"] = sorted(checked)
                    if on_complete is not None and frame["type"] == "turn_complete":
                        return result
                    await before_settlement(process.wait())
                    if process.returncode != (0 if frame["type"] == "turn_complete" else 1):
                        raise AdapterError("adapter exit disagrees with terminal frame")
                    return result
                if (tool_transport_closed or frame["type"] != "tool_request" or set(frame) != {
                        *envelope, "request_id", "type", "context_id", "tool", "arguments"}
                        or frame["request_id"] in seen or frame["context_id"] != context.context_id):
                    raise AdapterError("invalid or repeated adapter tool request")
                seen.add(frame["request_id"])
                if len(seen) > provider.max_tool_calls:
                    raise AdapterError("adapter tool limit exceeded")
                record("adapter", frame)
                if frame["tool"] == "test_candidate":
                    # Serial dispatch: only this worker observes the host deadline.
                    # Settlement slack cannot admit another evaluation.
                    started = time.monotonic()
                    provider_remaining = tool_deadline - started
                    if provider_remaining <= 0:
                        raise TimeoutError("provider operation expired")
                    # The provider clock pauses; the synthesis deadline never moves.
                    tool_deadline = synthesis_deadline
                    remaining = synthesis_deadline - started
                    soft_eval_deadline = synthesis_deadline - min(_HOST_EVAL_SOFT_RESERVE_SECONDS, remaining * 0.1)
                    try:
                        result = await asyncio.wait_for(dispatch(frame), remaining)
                    except asyncio.TimeoutError:
                        host_expired = True
                    finally:
                        soft_eval_deadline = None
                    finished = time.monotonic()
                    host_expired = host_expired or finished >= synthesis_deadline
                    tool_deadline = finished if host_expired else min(finished + provider_remaining, synthesis_deadline)
                    if host_expired:
                        # Never send a late result or accept a continuation. Node
                        # may already have timed out and queued its own terminal.
                        tool_transport_closed = True
                        try:
                            await before_settlement(send({**envelope, "type": "host_evaluation_timeout",
                                                          "request_id": frame["request_id"]}))
                        except (BrokenPipeError, ConnectionResetError):
                            pass
                        continue
                else:
                    result = await before_settlement(dispatch(frame))
                if result.get("ok"):
                    if frame["tool"] in ("evaluate_predicate", "test_candidate"):
                        requested = frame["arguments"]["predicate"]
                        try:
                            normalized = parse_candidate(context.dataset.patch_format, requested).expression
                        except ValueError:
                            pass
                        else:
                            if result.get("predicate") == normalized:
                                checked.add(requested)
                    elif frame["tool"] != "get_candidate_result":
                        inspected = True
                try:
                    await before_settlement(send({**envelope, "type": "tool_result",
                                                  "request_id": frame["request_id"], "result": result}))
                except (BrokenPipeError, ConnectionResetError):
                    # Node can time out and close stdin while host work drains.
                    # Its queued terminal is authoritative; do not replace timeout
                    # or cancellation with a late tool-result write failure. No
                    # retry or further tool work is allowed on this transport.
                    tool_transport_closed = True

        async def cancel_and_drain():
            assert process is not None and process.stdout is not None
            try:
                await send({**envelope, "type": "cancel", "request_id": uuid.uuid4().hex})
                # Do not service more model work after cancellation.
                while True:
                    frame = receive(await process.stdout.readline())
                    if frame["type"] in ("turn_complete", "turn_failed", "feedback_complete", "feedback_failed"):
                        if frame["type"].startswith("turn_"):
                            final(frame)
                        record("adapter", frame)
                        await process.wait()
                        return
            except (OSError, ValueError, AdapterError):
                return

        try:
            environment = native_environment()
            environment.pop("E9TOOL", None)
            environment.pop("E9COMPILE", None)
            environment.update(HOME=private, TMPDIR=private, LC_ALL="C.UTF-8")
            process = await asyncio.create_subprocess_exec(
                sys.executable, "-I", "-S", str(files("taosc_llm").joinpath("_exec.py")),
                *command, "--credential-fd", str(read_fd), cwd=private, env=environment,
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                # Never forward provider/SDK stderr into logs or terminal.
                stderr=asyncio.subprocess.DEVNULL, pass_fds=(read_fd,),
                start_new_session=True, limit=MAX_FRAME + 1)
            if gpe_prompt is not None and getattr(context, 'provider_started', None) is not None:
                context.provider_started(process.pid)
            os.close(read_fd)
            read_fd = -1
            with os.fdopen(write_fd, "wb") as pipe:
                write_fd = -1
                pipe.write(key_bytes)
            now = time.monotonic()
            if synthesis_deadline is None:
                # Direct adapter calls have no enclosing refinement loop.
                synthesis_deadline = now + DEFAULT_SYNTHESIS_TIMEOUT
            if now >= synthesis_deadline:
                raise TimeoutError("synthesis deadline reached before adapter start")
            remaining_ms = max(1, int((synthesis_deadline - now) * 1000))
            tool_deadline = min(now + provider.timeout_seconds, synthesis_deadline)
            await before_settlement(send({
                **envelope, "type": "start_turn", "request_id": request_id,
                "provider": provider.public_dict(), "context_id": context.context_id,
                "synthesis_remaining_ms": remaining_ms,
                "system_prompt": context.system_prompt(),
                "user_prompt": (gpe_prompt if gpe_prompt is not None else
                                _synthesis_prompt(context, provider, synthesis_remaining_ms=remaining_ms,
                                                  session_feedback=on_complete is not None)),
                **({"operation": "gpe/1"} if gpe_prompt is not None else {}),
                **({"session_feedback": True} if on_complete is not None else {}),
                "tools": context.tool_definitions(), "private_dir": private,
                "session_path": str(journal.with_suffix(".pi.jsonl").absolute()),
                "error_dir": str(journal.with_suffix(".errors").absolute())}))
            terminal = await conversation()
            if on_complete is not None and terminal["type"] == "turn_complete":
                # Native build/evaluation is host work, outside the provider deadline.
                review = await on_complete(terminal)
                prompt = review.prompt if review is not None else None
                feedback_id = uuid.uuid4().hex
                try:
                    # Never introduce a provider effort field if synthesis omitted it.
                    effort = provider.reasoning_effort if prompt is not None else None
                    if effort not in (None, 'minimal'):
                        effort = 'low'
                    review_remaining = (provider.timeout_seconds if review is None or review.deadline is None
                                        else min(provider.timeout_seconds, review.deadline - time.monotonic()))
                    if prompt is not None and review_remaining <= 0:
                        raise TimeoutError('review deadline reached before admission')
                    await send({**envelope, "type": "host_outcome", "request_id": feedback_id,
                                "review_prompt": prompt, "review_reasoning_effort": effort,
                                "review_max_tokens": review_max_tokens(provider) if prompt is not None else None})
                    assert process.stdout is not None
                    frame = receive(await asyncio.wait_for(process.stdout.readline(),
                        max(.001, review_remaining) if review is not None
                            and review.deadline is not None else provider.timeout_seconds + _SETTLEMENT_SECONDS))
                    record("adapter", frame)
                    common = {*envelope, "type", "request_id", "remote_settled", "request_count",
                              "model_turns", "tool_calls", "usage"}
                    kind = frame.get("type")
                    fields = {"final_text"} if kind == "feedback_complete" else {"error_code"}
                    if (frame["request_id"] != feedback_id or set(frame) != common | fields
                            or kind not in ("feedback_complete", "feedback_failed")
                            or type(frame["remote_settled"]) is not bool
                            or type(frame["request_count"]) is not int
                            or not 0 <= frame["request_count"] <= 3
                            or type(frame["model_turns"]) is not int or not 0 <= frame["model_turns"] <= 3
                            or type(frame["tool_calls"]) is not int or frame["tool_calls"] != 0
                            or (kind == "feedback_failed" and (
                                not isinstance(frame["error_code"], str)
                                or not re.fullmatch(r"[a-z_]+", frame["error_code"])))
                            or (kind == "feedback_complete" and (
                                not frame["remote_settled"] or not isinstance(frame["final_text"], str)))):
                        raise AdapterError("invalid feedback terminal frame")
                    if kind == "feedback_complete":
                        if prompt is None:
                            if (frame["final_text"] != "" or frame["request_count"] != 0
                                    or frame["model_turns"] != 0 or frame["usage"] is not None):
                                raise AdapterError("invalid session release terminal frame")
                        elif not frame["final_text"].strip():
                            raise AdapterError("invalid feedback terminal frame")
                    await asyncio.wait_for(process.wait(), 15)
                    if process.returncode != (0 if kind == "feedback_complete" else 1):
                        raise AdapterError("adapter exit disagrees with feedback frame")
                    if review is None and kind == "feedback_failed":
                        raise AdapterError("Pi session release failed: " + frame["error_code"])
                    if review is not None and (prompt is not None or kind == "feedback_failed"):
                        terminal["session_feedback"] = frame
                except (OSError, ValueError, TimeoutError, AdapterError, asyncio.CancelledError) as error:
                    if review is None:
                        raise
                    if process.returncode is None and prompt is not None:
                        try:
                            await asyncio.wait_for(cancel_and_drain(), 15)
                        except (OSError, ValueError, TimeoutError, AdapterError, asyncio.CancelledError):
                            pass
                    # Proposal/build/evaluation have settled. Review cannot replace their verdict.
                    terminal["session_feedback"] = {"type": "feedback_failed",
                        "error_code": "cancelled" if isinstance(error, asyncio.CancelledError)
                            else "timeout" if isinstance(error, TimeoutError) else "feedback_transport_error",
                        "remote_settled": False, "request_count": None,
                        "model_turns": None, "tool_calls": 0, "usage": None}
            return terminal
        except BaseException:
            if process is not None and process.returncode is None:
                try:
                    await asyncio.wait_for(cancel_and_drain(), timeout=15)
                except (TimeoutError, asyncio.CancelledError, OSError, ValueError):
                    pass
            raise
        finally:
            if read_fd >= 0:
                os.close(read_fd)
            if write_fd >= 0:
                os.close(write_fd)
            if process is not None:
                await kill_process(process)
