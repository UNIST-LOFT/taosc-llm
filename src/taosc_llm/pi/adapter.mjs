#!/usr/bin/env node
// One private, single-turn Pi worker. Stdout is exclusively the host JSONL protocol.
import { closeSync, createReadStream, mkdirSync, openSync, writeSync } from 'node:fs';
import { readFile, realpath, stat } from 'node:fs/promises';
import { join, isAbsolute } from 'node:path';
import { pathToFileURL } from 'node:url';
import { inspect } from 'node:util';

const VERSION = 1;
const MAX_FRAME = 4 * 1024 * 1024;
const TOOL_NAMES = ['get_patch_context', 'get_function_analysis', 'list_cases', 'get_case', 'evaluate_predicate', 'test_candidate', 'get_candidate_result'];
const GPE_TOOL_NAMES = ['get_gpe_context', 'get_gpe_analysis', 'list_gpe_cases', 'get_gpe_case', 'evaluate_gpe', 'get_gpe_result'];
const operationTools = frame => frame.operation === 'gpe/1' ? GPE_TOOL_NAMES : TOOL_NAMES;
const PROVIDER_ID = 'taosc-ollama-cloud';
const REASONING_EFFORTS = ['minimal', 'low', 'medium', 'high', 'xhigh', 'max'];
const nativeFetch = globalThis.fetch.bind(globalThis);
const output = process.stdout.write.bind(process.stdout);
// Some SDK dependencies log diagnostics with payload-bearing exception messages.
for (const method of ['log', 'info', 'warn', 'error', 'debug', 'trace']) console[method] = () => {};

class SafeError extends Error {
  constructor(code) { super(code); this.code = code; }
}
// Private captures intentionally retain the original SDK records, including errors.
class NativeSessionWriter {
  constructor(manager) {
    this.manager = manager;
    this.fd = undefined;
    this.entriesWritten = 0;
    this.headerWritten = false;
    this.queued = false;
    this.closed = false;
    this.error = undefined;
  }
  guard(action) {
    if (this.error) throw this.error;
    try { return action(); }
    catch {
      this.error = new SafeError('session_persistence_error');
      throw this.error;
    }
  }
  open(path) {
    this.guard(() => { this.fd = openSync(path, 'wx', 0o600); });
    this.checkpoint();
  }
  append(record) {
    const line = JSON.stringify(record);
    insist(typeof line === 'string', 'session_persistence_error');
    writeBytes(this.fd, Buffer.from(line + '\n'));
  }
  checkpoint() {
    if (this.closed) return;
    this.guard(() => {
      if (!this.headerWritten) {
        const header = this.manager.getHeader();
        insist(header?.type === 'session', 'session_persistence_error');
        this.append(header);
        this.headerWritten = true;
      }
      const entries = this.manager.getEntries();
      insist(entries.length >= this.entriesWritten, 'session_persistence_error');
      while (this.entriesWritten < entries.length) {
        this.append(entries[this.entriesWritten]);
        this.entriesWritten++;
      }
    });
  }
  schedule() {
    if (this.queued || this.closed || this.error) return;
    this.queued = true;
    // Public message_end listeners run before the SDK appends that message.
    queueMicrotask(() => {
      this.queued = false;
      if (this.closed) return;
      try { this.checkpoint(); } catch (error) { stop(error.code); }
    });
  }
  close() {
    this.closed = true;
    if (this.fd === undefined) return;
    const fd = this.fd;
    this.fd = undefined;
    try { closeSync(fd); } catch { throw new SafeError('session_persistence_error'); }
  }
}
function insist(value, code = 'protocol_error') { if (!value) throw new SafeError(code); }
function object(value) { return value !== null && typeof value === 'object' && !Array.isArray(value); }
function text(value) { return typeof value === 'string' && value.length > 0; }
function exactKeys(value, allowed, required = allowed) {
  insist(object(value) && Object.keys(value).every(k => allowed.includes(k)) && required.every(k => Object.hasOwn(value, k)));
}
function positive(value) { return Number.isSafeInteger(value) && value > 0; }
function emit(frame) {
  const line = JSON.stringify({ protocol_version: VERSION, run_id: start.run_id, ...frame });
  insist(Buffer.byteLength(line) <= MAX_FRAME, 'resource_limit');
  output(line + '\n');
}

let start;
let session;
let runtime;
let unsubscribe;
let finished = false;
let failure;
let settledEvent = false;
let finalAssistant;
let reviewPhase;
let compacting = false;
let reviewResponses = 0;
let outcomeWaiter;
let feedbackRequestId;
let synthesisRequestCount = 0;
let synthesisModelTurns = 0;
let toolCalls = 0;
let budgetNudged = false;
let modelTurns = 0;
let serial = 0;
let timer;
let providerDeadline;
let synthesisDeadline;
let lastHostEvalMs = 0;
const hostTestedPredicates = new Set();
let inputBuffer = Buffer.alloc(0);
const pending = new Map();
const usedIds = new Set();
const requests = [];
let httpStatus = null;
let retryAfter = null;
let chatEndpoint;
const aborter = new AbortController();
let diagnosticFd;
let diagnosticFailure;
const responseCaptures = new Set();

function writeBytes(fd, bytes) {
  let offset = 0;
  while (offset < bytes.length) {
    const written = writeSync(fd, bytes, offset, bytes.length - offset);
    if (written <= 0) throw new Error('Diagnostic write made no progress');
    offset += written;
  }
}
function diagnosticIO(action) {
  if (diagnosticFailure) throw diagnosticFailure;
  try { return action(); }
  catch {
    diagnosticFailure = new SafeError('diagnostic_persistence_error');
    stop(diagnosticFailure.code);
    failure = diagnosticFailure.code;
    throw diagnosticFailure;
  }
}
function diagnosticEvent(event) {
  diagnosticIO(() => {
    if (diagnosticFd === undefined) {
      mkdirSync(start.error_dir, { mode: 0o700 });
      diagnosticFd = openSync(join(start.error_dir, 'events.jsonl'), 'wx', 0o600);
    }
    writeBytes(diagnosticFd, Buffer.from(JSON.stringify(event) + '\n'));
  });
}
function diagnosticError(type, error, requestIndex) {
  diagnosticEvent({ type, ...(requestIndex === undefined ? {} : { request_index: requestIndex }),
    error: inspect(error, { depth: null, maxArrayLength: null, maxStringLength: null, customInspect: false, colors: false }) });
}
function beginResponseCapture(response, requestIndex, url) {
  const name = `request-${requestIndex}.body`;
  diagnosticEvent({ type: 'http_response', request_index: requestIndex, url,
    status: response.status, status_text: response.statusText,
    headers: [...response.headers], body_file: name });
  const capture = { requestIndex, bytes: 0,
    fd: diagnosticIO(() => openSync(join(start.error_dir, name), 'wx', 0o600)) };
  responseCaptures.add(capture);
  return capture;
}
function captureResponseBytes(capture, bytes) {
  if (!capture) return;
  diagnosticIO(() => { writeBytes(capture.fd, bytes); capture.bytes += bytes.byteLength; });
}
function endResponseCapture(capture, complete) {
  if (!capture || !responseCaptures.delete(capture)) return;
  // Always close owned body files, including after an earlier logging failure.
  try { closeSync(capture.fd); }
  catch (error) { diagnosticIO(() => { throw error; }); }
  diagnosticEvent({ type: 'http_body_end', request_index: capture.requestIndex,
    complete, body_bytes: capture.bytes });
}
function closeDiagnostics() {
  let error;
  for (const capture of responseCaptures) {
    try { endResponseCapture(capture, false); } catch (caught) { error = caught; }
  }
  if (diagnosticFd !== undefined) {
    try { closeSync(diagnosticFd); }
    catch { error = new SafeError('diagnostic_persistence_error'); }
    diagnosticFd = undefined;
  }
  if (error) throw error;
}

function remoteSettled() { return requests.every(r => r.complete) && requests.every(r => !r.active); }
function rejectTools() {
  for (const { reject, clean } of pending.values()) { clean(); reject(new SafeError('cancelled')); }
  pending.clear();
}
function stop(code) {
  if (finished || failure) return;
  failure = code;
  outcomeWaiter?.reject(new SafeError(code));
  aborter.abort();
  rejectTools();
  // Do not await from an event callback: prompt() owns cleanup and terminal output.
  if (session) void session.abort().catch(() => {});
}

function parseArgs(argv) {
  const options = {};
  insist(argv.length === 4, 'configuration_error');
  for (let i = 0; i < argv.length; i += 2) {
    insist(['--sdk-root', '--credential-fd'].includes(argv[i]) && !Object.hasOwn(options, argv[i]), 'configuration_error');
    options[argv[i]] = argv[i + 1];
  }
  insist(isAbsolute(options['--sdk-root'] ?? '') && /^\d+$/.test(options['--credential-fd'] ?? ''), 'configuration_error');
  const fd = Number(options['--credential-fd']);
  insist(Number.isSafeInteger(fd) && fd >= 3, 'configuration_error');
  return { sdkRoot: options['--sdk-root'], fd };
}
async function credentials(fd) {
  const chunks = [];
  let length = 0;
  for await (const chunk of createReadStream('', { fd, autoClose: true, signal: aborter.signal })) {
    length += chunk.length;
    insist(length <= 65536, 'credential_error');
    chunks.push(chunk);
  }
  const data = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(Buffer.concat(chunks)));
  exactKeys(data, ['api_key']);
  insist(text(data.api_key) && !/[\r\n\0]/.test(data.api_key), 'credential_error');
  return data.api_key;
}
async function loadSdk(root) {
  const imports = {};
  for (const name of ['@earendil-works/pi-coding-agent', '@earendil-works/pi-ai']) {
    const packagePath = join(root, 'node_modules', name, 'package.json');
    const metadata = JSON.parse(await readFile(packagePath, 'utf8'));
    insist(metadata.name === name && metadata.version === '1.4.0', 'sdk_version_mismatch');
    // These packages expose import-only ESM conditions; require.resolve rejects them.
    const packageRoot = await realpath(join(root, 'node_modules', name));
    const declaredEntry = metadata.exports?.['.']?.import;
    insist(typeof declaredEntry === 'string', 'sdk_configuration_error');
    const entry = await realpath(join(packageRoot, declaredEntry));
    insist(entry.startsWith(packageRoot + '/'), 'sdk_configuration_error');
    imports[name] = await import(pathToFileURL(entry).href);
  }
  const aiRoot = await realpath(join(root, 'node_modules/@earendil-works/pi-ai'));
  const streamEntry = await realpath(join(aiRoot, 'dist/api/openai-completions.js'));
  insist(streamEntry.startsWith(aiRoot + '/'), 'sdk_configuration_error');
  return { sdk: imports['@earendil-works/pi-coding-agent'], ai: imports['@earendil-works/pi-ai'], chat: await import(pathToFileURL(streamEntry).href) };
}

// The host supplies all tool properties, enums and bounds; do not duplicate them here.
// Unsupported schema vocabulary fails closed rather than silently weakening checks.
function schemaSupported(schema, depth = 0) {
  insist(object(schema) && depth < 16, 'invalid_tool_schema');
  const keys = ['type', 'properties', 'required', 'additionalProperties', 'enum', 'const', 'items', 'minLength', 'maxLength', 'minItems', 'maxItems', 'uniqueItems', 'description', 'title', 'minimum', 'maximum'];
  insist(Object.keys(schema).every(k => keys.includes(k)), 'invalid_tool_schema');
  insist(['object', 'string', 'array', 'integer', 'number', 'boolean', 'null'].includes(schema.type), 'invalid_tool_schema');
  if (schema.type === 'object') {
    insist(schema.additionalProperties === false && object(schema.properties), 'invalid_tool_schema');
    insist(schema.required === undefined || (Array.isArray(schema.required) && schema.required.every(k => Object.hasOwn(schema.properties, k))), 'invalid_tool_schema');
    for (const sub of Object.values(schema.properties)) schemaSupported(sub, depth + 1);
  }
  if (schema.type === 'array') schemaSupported(schema.items, depth + 1);
}
function conforms(value, schema) {
  if (schema.const !== undefined && value !== schema.const) return false;
  if (schema.enum && !schema.enum.includes(value)) return false;
  switch (schema.type) {
    case 'object': return object(value) && Object.keys(value).every(k => Object.hasOwn(schema.properties, k)) && (schema.required ?? []).every(k => Object.hasOwn(value, k)) && Object.entries(value).every(([k, v]) => conforms(v, schema.properties[k]));
    case 'string': return typeof value === 'string' && value.length >= (schema.minLength ?? 0) && value.length <= (schema.maxLength ?? Infinity);
    case 'array': return Array.isArray(value) && value.length >= (schema.minItems ?? 0) && value.length <= (schema.maxItems ?? Infinity) && value.every(v => conforms(v, schema.items)) && (!schema.uniqueItems || new Set(value.map(v => JSON.stringify(v))).size === value.length);
    case 'integer': return Number.isSafeInteger(value) && value >= (schema.minimum ?? -Infinity) && value <= (schema.maximum ?? Infinity);
    case 'number': return typeof value === 'number' && Number.isFinite(value) && value >= (schema.minimum ?? -Infinity) && value <= (schema.maximum ?? Infinity);
    case 'boolean': return typeof value === 'boolean';
    case 'null': return value === null;
    default: return false;
  }
}
function openRouterRouting({ base_url, openrouter_provider: slug, openrouter_quantizations: levels }) {
  if (slug === null && levels === null) return undefined;
  insist(base_url === 'https://openrouter.ai/api/v1', 'configuration_error');
  const routing = { allow_fallbacks: false };
  if (slug !== null) {
    insist(text(slug) && /^[a-z0-9][a-z0-9._-]*(?:\/[a-z0-9][a-z0-9._-]*){0,3}$/.test(slug), 'configuration_error');
    routing.only = [slug];
  }
  if (levels !== null) {
    insist(Array.isArray(levels) && levels.length > 0 && new Set(levels).size === levels.length &&
      levels.every(level => text(level) && /^(?:int4|int8|fp4|mxfp4|nvfp4|fp6|fp8|mxfp8|fp16|bf16|fp32|unknown)$/.test(level)),
      'configuration_error');
    routing.quantizations = levels;
  }
  return routing;
}

function validateStart(frame) {
  const required = ['protocol_version', 'run_id', 'request_id', 'type', 'provider', 'synthesis_remaining_ms', 'system_prompt', 'user_prompt', 'context_id', 'tools', 'private_dir', 'session_path', 'error_dir'];
  exactKeys(frame, [...required, 'session_feedback', 'operation'], required);
  insist(frame.operation === undefined || frame.operation === 'gpe/1');
  insist(frame.session_feedback === undefined || frame.session_feedback === true);
  insist(frame.protocol_version === VERSION && frame.type === 'start_turn' && [frame.run_id, frame.request_id, frame.context_id].every(text));
  for (const path of [frame.session_path, frame.error_dir]) {
    insist(text(path) && isAbsolute(path) && !path.includes('\0'));
  }
  insist(typeof frame.system_prompt === 'string' && typeof frame.user_prompt === 'string' && isAbsolute(frame.private_dir));
  const p = frame.provider;
  exactKeys(p, ['base_url', 'model', 'context_window', 'compaction_threshold', 'max_tokens', 'timeout_seconds', 'max_turns', 'max_tool_calls',
    'reasoning_effort', 'openrouter_provider', 'openrouter_quantizations']);
  insist(p.reasoning_effort === null || REASONING_EFFORTS.includes(p.reasoning_effort), 'configuration_error');
  insist(text(p.base_url) && !/[\x00-\x20\x7f]/.test(p.base_url) && text(p.model), 'configuration_error');
  let base;
  try { base = new URL(p.base_url); } catch { throw new SafeError('configuration_error'); }
  insist(base.protocol === 'https:' && base.hostname && !base.username && !base.password && !base.search && !base.hash, 'configuration_error');
  const hostname = base.hostname.replace(/\.$/, '');
  if (hostname === 'ollama.com' || hostname.endsWith('.ollama.com')) {
    insist(p.base_url === 'https://ollama.com/v1', 'configuration_error');
  }
  chatEndpoint = new URL(base.href.replace(/\/$/, '') + '/chat/completions').href;
  insist([p.context_window, p.max_tokens, p.max_turns, p.max_tool_calls].every(positive), 'configuration_error');
  insist(p.compaction_threshold === null || (positive(p.compaction_threshold) && p.compaction_threshold < p.context_window),
    'configuration_error');
  insist(positive(p.timeout_seconds) && p.timeout_seconds * 1000 <= 2147483647, 'configuration_error');
  insist(positive(frame.synthesis_remaining_ms) && frame.synthesis_remaining_ms <= 2147483647, 'configuration_error');
  const names = operationTools(frame);
  insist(Array.isArray(frame.tools) && frame.tools.length === names.length, 'invalid_tool_schema');
  insist(new Set(frame.tools.map(t => t.name)).size === names.length && frame.tools.every(t => names.includes(t.name)), 'invalid_tool_schema');
  for (const tool of frame.tools) {
    exactKeys(tool, ['name', 'description', 'parameters']);
    insist(text(tool.description), 'invalid_tool_schema');
    schemaSupported(tool.parameters);
    insist(tool.parameters.type === 'object' && tool.parameters.required?.includes('context_id'), 'invalid_tool_schema');
  }
}

function retryDelay(value) {
  if (value === null) return null;
  if (/^\d+(\.\d+)?$/.test(value)) { const n = Number(value); return Number.isFinite(n) ? n : null; }
  const time = Date.parse(value);
  return Number.isFinite(time) ? Math.max(0, (time - Date.now()) / 1000) : null;
}
async function rateLimitWait(milliseconds, signal) {
  await new Promise((resolve, reject) => {
    const abort = () => { clearTimeout(wait); reject(new SafeError(failure ?? 'cancelled')); };
    const wait = setTimeout(() => { signal.removeEventListener('abort', abort); resolve(); }, milliseconds);
    signal.addEventListener('abort', abort, { once: true });
    if (signal.aborted) { signal.removeEventListener('abort', abort); abort(); }
  });
}
async function guardedFetch(input, init, attempt = 0) {
  const url = new URL(input instanceof Request ? input.url : input);
  insist(chatEndpoint && url.href === chatEndpoint && (init?.method ?? (input instanceof Request ? input.method : 'GET')) === 'POST', 'transport_rejected');
  insist(!failure && !pending.size && remoteSettled(), 'transport_rejected');
  const record = { active: true, complete: false, usage: null };
  requests.push(record);
  const requestIndex = requests.length;
  let response;
  try {
    const signal = init?.signal ? AbortSignal.any([init.signal, aborter.signal]) : aborter.signal;
    response = await nativeFetch(input, { ...init, redirect: 'manual', signal });
  } catch (error) {
    record.active = false;
    diagnosticError('transport_error', error, requestIndex);
    throw new SafeError('provider_transport_error');
  }
  httpStatus = response.status;
  retryAfter = response.status === 429 ? retryDelay(response.headers.get('retry-after')) : null;
  let capture;
  try { if (!response.ok) capture = beginResponseCapture(response, requestIndex, url.href); }
  catch (error) {
    await response.body?.cancel().catch(() => {});
    record.active = false;
    throw error;
  }
  // Retry only a settled HTTP 429, at most twice, under the original operation
  // and provider watchdogs. Credentials/capability/transport errors never retry.
  const delay = (retryAfter ?? (.25 * 2 ** attempt)) * 1000;
  if (response.status === 429 && !reviewPhase && attempt < 2 && delay <= 30000 &&
      performance.now() + delay < Math.min(providerDeadline, synthesisDeadline)) {
    try {
      if (response.body) {
        for await (const bytes of response.body) captureResponseBytes(capture, bytes);
      }
      endResponseCapture(capture, true);
      record.complete = true;
    } catch (error) {
      diagnosticError('transport_error', error, requestIndex);
      endResponseCapture(capture, false);
      throw new SafeError('provider_transport_error');
    } finally { record.active = false; }
    const signal = init?.signal ? AbortSignal.any([init.signal, aborter.signal]) : aborter.signal;
    await rateLimitWait(delay, signal);
    insist(!failure && performance.now() < Math.min(providerDeadline, synthesisDeadline), failure ?? 'timeout');
    return guardedFetch(input, init, attempt + 1);
  }
  if (response.status >= 300 && response.status < 400) {
    try {
      // Preserve the rejected response, but never follow its Location header.
      if (response.body) {
        for await (const bytes of response.body) captureResponseBytes(capture, bytes);
      }
      endResponseCapture(capture, true);
      record.complete = true;
    } catch (error) {
      diagnosticError('transport_error', error, requestIndex);
      endResponseCapture(capture, false);
      throw new SafeError('provider_transport_error');
    } finally { record.active = false; }
    throw new SafeError('provider_redirect_rejected');
  }
  if (!response.body) {
    record.active = false;
    record.complete = !response.ok;
    endResponseCapture(capture, true);
    throw new SafeError('provider_transport_error');
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let doneMarker = false;
  let finishReason = false;
  let cancelled = false;
  const inspect = bytes => {
    if (!response.ok) return;
    buffer += decoder.decode(bytes, { stream: true });
    insist(buffer.length <= MAX_FRAME, 'resource_limit');
    let split;
    while ((split = buffer.indexOf('\n')) >= 0) {
      const line = buffer.slice(0, split).trimEnd();
      buffer = buffer.slice(split + 1);
      if (!line.startsWith('data:')) continue;
      const data = line.slice(5).trim();
      if (data === '[DONE]') doneMarker = true;
      else if (data) {
        try {
          const event = JSON.parse(data);
          if (event.choices?.some(c => typeof c.finish_reason === 'string' && c.finish_reason.length)) finishReason = true;
          const u = event.usage;
          if (u && ['prompt_tokens', 'completion_tokens', 'total_tokens'].every(k => Number.isSafeInteger(u[k]) && u[k] >= 0)) {
            record.usage = { input: u.prompt_tokens, output: u.completion_tokens, totalTokens: u.total_tokens };
          }
        } catch { /* Provider parser owns malformed-event handling. */ }
      }
    }
  };
  const body = new ReadableStream({
    async pull(controller) {
      try {
        const { value, done } = await reader.read();
        // cancel() closes this controller while a read may still be pending.
        if (cancelled) return;
        if (done) {
          record.active = false;
          record.complete = !response.ok || (doneMarker && finishReason);
          endResponseCapture(capture, true);
          reader.releaseLock();
          controller.close();
        } else { captureResponseBytes(capture, value); inspect(value); controller.enqueue(value); }
      } catch (error) {
        record.active = false;
        try { await reader.cancel(); } catch {}
        try {
          diagnosticError('transport_error', error, requestIndex);
          endResponseCapture(capture, false);
        } catch { /* diagnosticIO has already failed the operation. */ }
        controller.error(new SafeError('provider_transport_error'));
      }
    },
    async cancel() {
      // A consumer may cancel immediately after [DONE], before requesting EOF.
      cancelled = true;
      try {
        await reader.cancel();
        record.complete = !response.ok || (doneMarker && finishReason);
      } catch (error) { diagnosticError('transport_error', error, requestIndex); }
      finally {
        record.active = false;
        reader.releaseLock();
        endResponseCapture(capture, false);
      }
    },
  });
  return new Response(body, { status: response.status, statusText: response.statusText, headers: response.headers });
}

// Pi validates before execute(). Preserve the native call and the advertised
// schema; only relocate unambiguous filters, never discard a query constraint.
function prepareArguments(tool, args) {
  if (!object(args)) return args;
  const { properties, required } = tool.parameters;
  let result = args;
  for (const key of Object.keys(args)) {
    if (args[key] === null && Object.hasOwn(properties, key) && !required.includes(key)) {
      if (result === args) result = { ...args };
      delete result[key];
    }
  }
  if (tool.name !== 'list_cases') return result;
  if (Object.hasOwn(result, 'filters') && !object(result.filters)) return result;
  for (const key of Object.keys(properties.filters.properties)) {
    if (!Object.hasOwn(result, key)) continue;
    if (Object.hasOwn(result.filters ?? {}, key)) throw Error('Duplicate list_cases filter; use filters only');
    result = { ...result, filters: { ...result.filters, [key]: result[key] } };
    delete result[key];
  }
  const value = result.filters?.register?.value;
  if (typeof value === 'number' && !Number.isSafeInteger(value)) {
    throw Error('Use an exact signed decimal string for filters.register.value');
  }
  return result;
}

// Only a serialized test_candidate can pause the provider clock. The wall
// deadline also includes model time and cannot be extended by a tool call.
function beginEvaluation() {
  const started = performance.now();
  const remaining = providerDeadline - started;
  if (pending.size || !remoteSettled()) stop('provider_unsettled');
  if (remaining <= 0) stop('timeout');
  if (failure) throw new SafeError(failure);
  clearTimeout(timer);
  timer = setTimeout(() => stop('host_evaluation_timeout'), Math.ceil(synthesisDeadline - started));
  return (ok = true) => {
    clearTimeout(timer);
    if (failure) return;
    const now = performance.now();
    const elapsed = Math.max(0, now - started);
    if (ok || elapsed > lastHostEvalMs) lastHostEvalMs = elapsed;
    if (now >= synthesisDeadline) { stop('host_evaluation_timeout'); return; }
    providerDeadline = Math.min(synthesisDeadline, now + remaining);
    timer = setTimeout(() => stop('timeout'), Math.ceil(providerDeadline - now));
  };
}

function chargeToolCall() {
  if (reviewPhase) { stop('feedback_tool_forbidden'); return false; }
  if (toolCalls >= start.provider.max_tool_calls) { stop('resource_limit'); return false; }
  toolCalls++;
  return true;
}
function toolBudget() {
  const p = start.provider;
  const limit = Math.ceil(start.synthesis_remaining_ms / 1000);
  const remainingMs = Math.max(0, synthesisDeadline - performance.now());
  const remaining = Math.round(remainingMs / 1000);
  const budget = {
    tool_calls: { used: toolCalls, remaining: p.max_tool_calls - toolCalls, limit: p.max_tool_calls },
    model_turns: { used: modelTurns, remaining: p.max_turns - modelTurns, limit: p.max_turns },
    synthesis_seconds: { used: limit - remaining, remaining, limit },
  };
  if (!budgetNudged && (toolCalls >= Math.ceil(p.max_tool_calls * 0.8) ||
      modelTurns >= Math.ceil(p.max_turns * 0.8) ||
      remainingMs <= start.synthesis_remaining_ms * 0.2 || remainingMs < lastHostEvalMs)) {
    budgetNudged = true;
    budget.nudge = start.operation === 'gpe/1'
      ? 'At least 80% of a tool, model-turn or synthesis budget is used. Finish with a statement checked by evaluate_gpe in this context, citing its result, or abstain. Offline predictions are not executed repairs.'
      : 'At least 80% of a tool, model-turn or synthesis budget is used, or remaining synthesis time is shorter than the previous test_candidate duration. Stop broad exploration; use the best tested candidate and finish within the remaining budget. If none is suitable, abstain. Do not invent a tested result or final proposal.';
  }
  return budget;
}
function addToolBudget(result) {
  // This event precedes SDK tool-result message construction, including schema
  // and prepareArguments errors that never reach execute(). Keep host feedback
  // unchanged in the protocol journal; the native/model reply adds the budget.
  let feedback;
  if (result.content?.length === 1 && result.content[0].type === 'text') {
    try { feedback = JSON.parse(result.content[0].text); } catch {}
  }
  if (!object(feedback)) feedback = { ok: false, error: { code: 'invalid_arguments',
    message: result.content?.filter(c => c.type === 'text').map(c => c.text).join('\n') ?? '' } };
  result.content = [{ type: 'text', text: JSON.stringify({ ...feedback, budget: toolBudget() }) }];
}
function needsHostEvaluation(result) {
  const counts = result.objective;
  return result.ok === true && result.mode === 'offline' &&
    result.admission?.status === 'eligible' && result.admission.predicate_traps === 0 &&
    object(counts) && Number.isSafeInteger(counts.candidate_known) && counts.candidate_known >= 0 &&
    Number.isSafeInteger(counts.candidate_unknown) && counts.candidate_unknown > counts.candidate_known;
}
function automaticHostDecision(result) {
  const p = start.provider;
  if (!needsHostEvaluation(result) || toolCalls >= p.max_tool_calls) {
    return { run: false, skipReason: null };
  }
  if (result.host_evaluated === true ||
      (typeof result.predicate === 'string' && hostTestedPredicates.has(result.predicate))) {
    return { run: false, skipReason: 'already_host_evaluated' };
  }
  if (p.max_tool_calls >= 10 && toolCalls >= Math.ceil(p.max_tool_calls * 0.8)) {
    return { run: false, skipReason: 'tool_budget_wrap_up' };
  }
  const remainingMs = synthesisDeadline - performance.now();
  if (remainingMs <= start.synthesis_remaining_ms * 0.25 || lastHostEvalMs * 3 > remainingMs) {
    return { run: false, skipReason: 'host_evaluation_budget_low' };
  }
  return { run: true, skipReason: null };
}
async function dispatchTool(name, args, signal) {
  if (failure || signal?.aborted) throw new SafeError(failure ?? 'cancelled');
  let requestId;
  do { requestId = `tool-${++serial}`; } while (usedIds.has(requestId));
  usedIds.add(requestId);
  const evaluation = name === 'test_candidate';
  const resume = evaluation ? beginEvaluation() : undefined;
  let result;
  try {
    result = await new Promise((resolveResult, reject) => {
      const onAbort = () => { pending.delete(requestId); reject(new SafeError('cancelled')); };
      const clean = () => signal?.removeEventListener('abort', onAbort);
      pending.set(requestId, { resolve: resolveResult, reject, clean, evaluation });
      signal?.addEventListener('abort', onAbort, { once: true });
      emit({ type: 'tool_request', request_id: requestId, context_id: start.context_id, tool: name, arguments: args });
    });
  } finally { resume?.(result?.ok === true); }
  if (failure) throw new SafeError(failure);
  if (evaluation && result.ok === true && typeof result.predicate === 'string') {
    hostTestedPredicates.add(result.predicate);
  }
  return result;
}
function toolBridge(tool) {
  return {
    ...tool, label: tool.name, executionMode: 'sequential',
    prepareArguments: args => prepareArguments(tool, args),
    async execute(_id, args, signal) {
      if (reviewPhase) { stop('feedback_tool_forbidden'); throw new SafeError('feedback_tool_forbidden'); }
      if (failure || signal?.aborted) throw new SafeError(failure ?? 'cancelled');
      if (!conforms(args, tool.parameters) || args.context_id !== start.context_id) {
        return { content: [{ type: 'text', text: JSON.stringify({ error_code: 'invalid_arguments' }) }], details: {} };
      }
      const remainingMs = tool.name === 'test_candidate' ? synthesisDeadline - performance.now() : null;
      if (remainingMs !== null && lastHostEvalMs > 0 && remainingMs < lastHostEvalMs) {
        return {
          content: [{
            type: 'text',
            text: JSON.stringify({
              context_id: start.context_id,
              ok: false,
              error: {
                code: 'host_evaluation_budget_low',
                message: `Remaining synthesis time (${Math.max(0, Math.round(remainingMs / 1000))}s) is shorter than the previous test_candidate duration (${Math.round(lastHostEvalMs / 1000)}s). Do not submit a new predicate that has only been screened offline with evaluate_predicate—post-proposal host evaluation shares this synthesis deadline and will likely time out without publishing. Submit your best already host-tested candidate (its completed host evaluation is reused immediately) or abstain.`,
              },
            }),
          }],
          details: {},
        };
      }
      let result = await dispatchTool(tool.name, args, signal);
      if (tool.name === 'evaluate_predicate') {
        const { run, skipReason } = automaticHostDecision(result);
        if (run) {
          // A separate, charged dispatch with the same deadlines as an explicit test.
          if (!chargeToolCall()) throw new SafeError(failure);
          const host = await dispatchTool('test_candidate', args, signal);
          result = { ...result, automatic_host_evaluation: {
            label: 'Automatic host evaluation (separate test_candidate; not offline inference)',
            tool: 'test_candidate', reason: 'Offline unknown outcomes exceed known outcomes', result: host,
            host_result_id: typeof host?.result_id === 'string' ? host.result_id : null,
            usage_note: 'For get_case/list_cases host candidate witnesses use automatic_host_evaluation.result.result_id, not the outer offline result_id.',
          } };
        } else if (skipReason !== null) {
          const extra = skipReason === 'host_evaluation_budget_low'
            ? {
                automatic_host_evaluation_note:
                  `Remaining synthesis time (${Math.max(0, Math.round((synthesisDeadline - performance.now()) / 1000))}s)` +
                  (lastHostEvalMs > 0 ? ` is low relative to the previous host evaluation (${Math.round(lastHostEvalMs / 1000)}s)` : ' is low') +
                  '. Submitting a predicate that has not already been host-tested will trigger post-proposal host evaluation under this synthesis deadline and may time out without publishing. Submit your best already host-tested candidate (reused immediately) or abstain.',
              }
            : {};
          result = { ...result, automatic_host_evaluation_skipped: skipReason, ...extra };
        }
      }
      return { content: [{ type: 'text', text: JSON.stringify(result) }], details: {} };
    },
  };
}
function emptyLoader(sdk) {
  const extensions = { extensions: [], errors: [], runtime: sdk.createExtensionRuntime() };
  return {
    getExtensions: () => extensions,
    getSkills: () => ({ skills: [], diagnostics: [] }),
    getPrompts: () => ({ prompts: [], diagnostics: [] }),
    getThemes: () => ({ themes: [], diagnostics: [] }),
    getAgentsFiles: () => ({ agentsFiles: [] }),
    getSystemPrompt: () => start.system_prompt,
    getSystemPromptSource: () => undefined,
    getAppendSystemPrompt: () => [],
    getAppendSystemPromptSources: () => [],
    extendResources() {}, async reload() {},
  };
}
function reportedUsage(offset = 0) {
  const selected = requests.slice(offset);
  if (!selected.length || selected.some(r => r.usage === null)) return null;
  const result = { scope: 'all_requests', input: 0, output: 0, totalTokens: 0 };
  for (const request of selected) {
    for (const key of ['input', 'output', 'totalTokens']) result[key] += request.usage[key];
  }
  return ['input', 'output', 'totalTokens'].every(k => Number.isSafeInteger(result[k])) ? result : null;
}
async function run(frame, options, keyPromise) {
  let completion;
  let nativeSession;
  let validStart = false;
  try {
    validateStart(frame);
    const routing = openRouterRouting(frame.provider);
    validStart = true;
    usedIds.add(frame.request_id);
    const now = performance.now();
    synthesisDeadline = now + frame.synthesis_remaining_ms;
    providerDeadline = Math.min(synthesisDeadline, now + frame.provider.timeout_seconds * 1000);
    timer = setTimeout(() => stop('timeout'), Math.ceil(providerDeadline - now));
    const privateInfo = await stat(frame.private_dir);
    insist(privateInfo.isDirectory() && (privateInfo.mode & 0o077) === 0, 'isolation_error');
    const { sdk, ai, chat } = await loadSdk(options.sdkRoot);
    const key = await keyPromise;
    insist(!failure, failure);
    runtime = await sdk.ModelRuntime.create({ credentials: new ai.InMemoryCredentialStore(), modelsPath: null, allowModelNetwork: false, refreshOnCreate: false });
    const p = frame.provider;
    const reasoningEffort = p.reasoning_effort ?? undefined;
    const thinkingLevel = reasoningEffort ?? 'off';
    const reserveTokens = p.compaction_threshold !== null
      ? p.context_window - p.compaction_threshold
      : Math.min(p.context_window - 1, Math.min(16384, Math.max(1, Math.floor(p.context_window * 0.1))));
    const thresholdTokens = p.context_window - reserveTokens;
    const compaction = {
      enabled: true,
      reserveTokens,
      keepRecentTokens: Math.min(20000, Math.floor(thresholdTokens * 0.1)),
    };
    const summaryMaxTokens = Math.min(p.max_tokens, 16384);
    const responseFailure = () => {
      const usage = finalAssistant?.usage;
      if (finalAssistant && (ai.isContextOverflow(finalAssistant, p.context_window) ||
          (finalAssistant.stopReason === 'length' && usage &&
           usage.input + usage.cacheRead + usage.output >= p.context_window * 0.99 &&
           usage.output < p.max_tokens))) return 'context_limit';
      return finalAssistant?.stopReason === 'length' ? 'output_limit'
        : httpStatus >= 300 && httpStatus < 400 ? 'provider_redirect_rejected'
        : httpStatus === 429 ? 'provider_rate_limited'
        : httpStatus === 401 || httpStatus === 403 ? 'provider_authentication_failed'
        : httpStatus === 400 || httpStatus === 404 || httpStatus === 422 ? 'provider_capability_rejected'
        : 'provider_error';
    };
    runtime.registerProvider(PROVIDER_ID, {
      baseUrl: p.base_url, api: 'openai-completions', authHeader: true,
      models: [{ id: p.model, name: p.model, input: ['text'], reasoning: reasoningEffort !== undefined,
        // Pi otherwise clamps extended efforts for explicitly registered models.
        thinkingLevelMap: { xhigh: 'xhigh', max: 'max' },
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }, contextWindow: p.context_window, maxTokens: p.max_tokens,
        compat: { supportsStore: false, supportsDeveloperRole: false, supportsReasoningEffort: reasoningEffort !== undefined, thinkingFormat: 'openai', supportsUsageInStreaming: true, maxTokensField: 'max_tokens' } }],
      streamSimple(model, context, opts) {
        if (failure) throw new SafeError(failure);
        // SDK compaction uses this same guarded provider, possibly twice for a split turn.
        if (reviewPhase ? (compacting ? modelTurns - synthesisModelTurns >= 2 : reviewResponses >= 1)
            : modelTurns >= p.max_turns) {
          stop('resource_limit'); throw new SafeError('resource_limit');
        }
        if (reviewPhase && !compacting) {
          reviewResponses++;
          // No post-review compaction or overflow retry after the one review response.
          session.setAutoCompactionEnabled(false);
        }
        modelTurns++;
        insist(model.provider === PROVIDER_ID && model.id === p.model && model.baseUrl === p.base_url, 'model_mismatch');
        const phaseEffort = reviewPhase ? reviewPhase.review_reasoning_effort ?? undefined : reasoningEffort;
        const effort = compacting && phaseEffort && phaseEffort !== 'minimal' ? 'low' : phaseEffort;
        return chat.streamSimple(model, context, { ...opts, env: {}, fetch: guardedFetch,
          maxTokens: compacting ? summaryMaxTokens : reviewPhase ? reviewPhase.review_max_tokens : p.max_tokens, maxRetries: 0,
          timeoutMs: p.timeout_seconds * 1000, cacheRetention: 'none', reasoning: effort,
          onPayload(payload) {
            if (routing) payload.provider = routing;
            // Only an explicit provider effort enables the OpenAI reasoning field.
            delete payload.tool_choice;
            const finalNoTools = !reviewPhase && !compacting &&
              (toolCalls >= p.max_tool_calls || modelTurns >= p.max_turns);
            if (reviewPhase || compacting || finalNoTools) delete payload.tools;
            if (effort === undefined) delete payload.reasoning_effort;
            return payload;
          } });
      },
    });
    await runtime.setRuntimeApiKey(PROVIDER_ID, key);
    const model = runtime.getModel(PROVIDER_ID, p.model);
    insist(model && model.provider === PROVIDER_ID && model.id === p.model && model.baseUrl === p.base_url, 'model_mismatch');
    const sessionManager = sdk.SessionManager.inMemory(frame.private_dir);
    const result = await sdk.createAgentSession({
      cwd: frame.private_dir, agentDir: frame.private_dir, modelRuntime: runtime, model, thinkingLevel,
      scopedModels: [{ model, thinkingLevel }], noTools: 'builtin', tools: operationTools(frame),
      customTools: frame.tools.map(toolBridge), resourceLoader: emptyLoader(sdk),
      sessionManager,
      settingsManager: sdk.SettingsManager.inMemory({ cacheWarming: 'off', compaction, retry: { enabled: false, maxRetries: 0, provider: { maxRetries: 0 } } }),
    });
    session = result.session;
    nativeSession = new NativeSessionWriter(sessionManager);
    nativeSession.open(frame.session_path);
    const active = session.getActiveToolNames();
    const names = operationTools(frame);
    insist(active.length === names.length && names.every(name => active.includes(name)), 'tool_isolation_error');
    unsubscribe = session.subscribe(event => {
      if (event.type === 'tool_execution_start') chargeToolCall();
      if (event.type === 'tool_execution_end' && !reviewPhase) addToolBudget(event.result);
      if (event.type === 'compaction_start') {
        compacting = true;
        // At most one preparation cycle (one or two summary requests) before review.
        if (reviewPhase) session.setAutoCompactionEnabled(false);
      }
      if (event.type === 'compaction_end') {
        compacting = false;
        nativeSession.schedule();
        const noOpCompaction = Boolean(reviewPhase) && event.reason === 'manual' &&
          requests.length === synthesisRequestCount &&
          /^(?:Compaction failed: )?(Already compacted|Nothing to compact\b)/.test(event.errorMessage ?? '');
        if (!event.result && !noOpCompaction) {
          if (event.errorMessage) diagnosticError('adapter_error', new Error(event.errorMessage));
          stop(event.reason === 'overflow' && finalAssistant?.stopReason !== 'stop'
            ? responseFailure() : 'compaction_failed');
        }
      }
      if (event.type === 'message_end' || event.type === 'entry_appended') nativeSession.schedule();
      if (event.type === 'agent_settled') settledEvent = !event.aborted;
      if (event.type === 'message_end' && event.message.role === 'assistant') finalAssistant = event.message;
    });
    if (failure) throw new SafeError(failure);
    await session.prompt(frame.user_prompt);
    await session.waitForIdle();
    nativeSession.checkpoint();
    insist(!failure, failure);
    insist(settledEvent && remoteSettled() && requests.length > 0, 'provider_unsettled');
    if (!finalAssistant || finalAssistant.stopReason !== 'stop') throw new SafeError(responseFailure());
    const finalText = finalAssistant.content.filter(c => c.type === 'text').map(c => c.text).join('');
    insist(text(finalText), 'empty_response');
    completion = { type: 'turn_complete', final_text: finalText, remote_settled: true, tool_calls: toolCalls, model_turns: modelTurns, usage: reportedUsage(), request_count: requests.length, active_tools: active,
      provider_metadata: { provider: PROVIDER_ID, base_url: p.base_url, model: p.model,
        ...(routing && { openrouter_routing: routing }), api: 'openai-completions', sdk_version: '1.4.0', node_version: process.versions.node, pricing: 'unknown', context_window: p.context_window, max_tokens: p.max_tokens, reasoning_effort: p.reasoning_effort, bounds_source: 'client_configuration', capability_admission: 'unverified',
        compaction: { enabled: true, threshold_tokens: thresholdTokens, reserve_tokens: compaction.reserveTokens,
          keep_recent_tokens: compaction.keepRecentTokens, max_tokens: summaryMaxTokens } } };
    if (frame.session_feedback) {
      // The proposal is settled, but its original in-memory session remains owned
      // until the host decides whether this is the final refinement round.
      clearTimeout(timer);
      synthesisRequestCount = requests.length;
      synthesisModelTurns = modelTurns;
      const outcome = new Promise((resolve, reject) => { outcomeWaiter = { resolve, reject }; });
      emit({ request_id: frame.request_id, ...completion });
      const review = await outcome;
      outcomeWaiter = undefined;
      feedbackRequestId = review.request_id;
      reviewPhase = review;
      if (review.review_prompt !== null) {
        settledEvent = false;
        finalAssistant = undefined;
        timer = setTimeout(() => stop('timeout'), p.timeout_seconds * 1000);
        // Pi's new-prompt check excludes the incoming prompt. Include it before
        // the one allowed review response; use the same SDK summary machinery.
        const contextTokens = session.getContextUsage()?.tokens ??
          session.messages.reduce((total, message) => total + sdk.estimateTokens(message), 0);
        const reviewTokens = sdk.estimateTokens({ role: 'user', content: review.review_prompt });
        if (sdk.shouldCompact(contextTokens + reviewTokens, p.context_window, compaction)) {
          try {
            await session.compact();
          } catch (error) {
            if (!(requests.length === synthesisRequestCount &&
                /^(Already compacted|Nothing to compact\b)/.test(error?.message ?? ''))) {
              throw error;
            }
          }
          insist(!failure, failure);
        }
        await session.prompt(review.review_prompt);
        await session.waitForIdle();
        nativeSession.checkpoint();
        insist(!failure, failure);
        insist(settledEvent && remoteSettled() && reviewResponses === 1 &&
          requests.length > synthesisRequestCount && requests.length <= synthesisRequestCount + 3,
          'provider_unsettled');
        insist(finalAssistant?.stopReason !== 'length', 'feedback_output_limit');
        insist(finalAssistant?.stopReason === 'stop', 'feedback_response_error');
        const markdown = finalAssistant.content.filter(c => c.type === 'text').map(c => c.text).join('');
        insist(text(markdown), 'empty_response');
        completion = { type: 'feedback_complete', final_text: markdown, remote_settled: true,
          tool_calls: 0, model_turns: modelTurns - synthesisModelTurns,
          request_count: requests.length - synthesisRequestCount, usage: reportedUsage(synthesisRequestCount) };
      } else {
        completion = { type: 'feedback_complete', final_text: '', remote_settled: true,
          tool_calls: 0, model_turns: 0, request_count: 0, usage: null };
      }
    }
  } catch (error) {
    if (validStart && !(error instanceof SafeError)) {
      try { diagnosticError('adapter_error', error); }
      catch { /* diagnosticIO has already failed the operation. */ }
    }
    failure ??= error instanceof SafeError ? error.code : 'adapter_error';
  } finally {
    clearTimeout(timer);
    if (failure) { aborter.abort(); rejectTools(); }
    if (session) {
      try { if (failure) await session.abort(); await session.waitForIdle(); } catch { failure ??= 'cleanup_error'; }
      try { nativeSession?.checkpoint(); } catch (error) { failure = error.code; }
      unsubscribe?.();
      try { session.dispose(); } catch { failure ??= 'cleanup_error'; }
    }
    try { nativeSession?.close(); } catch (error) { failure = error.code; }
    try { closeDiagnostics(); } catch (error) { failure = error.code; }
    if (runtime) { try { await runtime.removeRuntimeApiKey(PROVIDER_ID); } catch { failure ??= 'cleanup_error'; } }
    finished = true;
    const failed = code => feedbackRequestId
      ? { type: 'feedback_failed', error_code: code, remote_settled: remoteSettled(), request_count: requests.length - synthesisRequestCount,
          model_turns: modelTurns - synthesisModelTurns, tool_calls: 0, usage: reportedUsage(synthesisRequestCount) }
      : { type: 'turn_failed', error_code: code, remote_settled: remoteSettled(), retry_after_seconds: retryAfter, http_status: httpStatus, request_count: requests.length };
    const terminal = failure ? failed(failure) : completion;
    try { emit({ request_id: feedbackRequestId ?? frame.request_id, ...terminal }); }
    catch { emit({ request_id: feedbackRequestId ?? frame.request_id, ...failed('resource_limit') }); }
    process.stdin.destroy();
    // No lingering SDK telemetry/background handles may extend the credential worker lifetime.
    process.exitCode = failure ? 1 : 0;
    process.stdout.end(() => process.exit(process.exitCode));
  }
}

function receive(frame, options, keyPromise) {
  insist(!finished && object(frame) && frame.protocol_version === VERSION && text(frame.run_id) && text(frame.request_id));
  if (!start) {
    start = frame;
    void run(frame, options, keyPromise);
    return;
  }
  insist(frame.run_id === start.run_id);
  if (frame.type === 'host_outcome') {
    exactKeys(frame, ['protocol_version', 'run_id', 'request_id', 'type', 'review_prompt', 'review_max_tokens', 'review_reasoning_effort']);
    insist(start.session_feedback && outcomeWaiter && !failure && !usedIds.has(frame.request_id));
    insist(frame.review_prompt === null || (text(frame.review_prompt) && Buffer.byteLength(frame.review_prompt) <= 65536));
    const effort = frame.review_prompt === null ? null : start.provider.reasoning_effort;
    insist(frame.review_reasoning_effort === (effort === null || effort === 'minimal' ? effort : 'low'));
    insist(frame.review_max_tokens === (frame.review_prompt === null ? null : Math.min(start.provider.max_tokens, 32768)));
    usedIds.add(frame.request_id);
    outcomeWaiter.resolve(frame);
    // Reject duplicate host outcomes before the awaiting continuation runs.
    outcomeWaiter = undefined;
  } else if (frame.type === 'host_evaluation_timeout') {
    exactKeys(frame, ['protocol_version', 'run_id', 'request_id', 'type']);
    insist(pending.get(frame.request_id)?.evaluation);
    stop('host_evaluation_timeout');
  } else if (frame.type === 'cancel') {
    exactKeys(frame, ['protocol_version', 'run_id', 'request_id', 'type']);
    insist(!usedIds.has(frame.request_id));
    usedIds.add(frame.request_id);
    stop('cancelled');
  } else {
    exactKeys(frame, ['protocol_version', 'run_id', 'request_id', 'type', 'result']);
    insist(!failure && frame.type === 'tool_result' && object(frame.result));
    const waiter = pending.get(frame.request_id);
    insist(waiter);
    pending.delete(frame.request_id);
    waiter.clean();
    waiter.resolve(frame.result);
  }
}
async function main() {
  const [major, minor] = process.versions.node.split('.').map(Number);
  insist(major > 22 || (major === 22 && minor >= 19), 'node_version_mismatch');
  const argv = process.argv.slice(2);
  if (argv.length === 3 && argv[0] === '--sdk-root' && isAbsolute(argv[1]) && argv[2] === '--check') {
    // Local import/ABI admission only: no credentials, session, model or request.
    globalThis.fetch = async () => { throw new SafeError('network_disabled'); };
    const { sdk, ai, chat } = await loadSdk(argv[1]);
    insist(typeof sdk.createAgentSession === 'function' && typeof sdk.ModelRuntime?.create === 'function'
      && typeof ai.InMemoryCredentialStore === 'function' && typeof chat.streamSimple === 'function', 'sdk_configuration_error');
    output('Pi SDK 1.4.0 ready\n');
    process.stdout.end(() => process.exit(0));
    return;
  }
  const options = parseArgs(argv);
  globalThis.fetch = guardedFetch;
  const keyPromise = credentials(options.fd);
  // Attach immediately so a malformed closed pipe cannot become an unhandled rejection.
  keyPromise.catch(() => { stop('credential_error'); });
  process.stdin.on('data', chunk => {
    if (finished) return;
    try {
      inputBuffer = Buffer.concat([inputBuffer, chunk]);
      let newline;
      while ((newline = inputBuffer.indexOf(10)) >= 0) {
        insist(newline <= MAX_FRAME, 'resource_limit');
        const line = inputBuffer.subarray(0, newline);
        inputBuffer = inputBuffer.subarray(newline + 1);
        insist(line.length > 0);
        const frame = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(line));
        receive(frame, options, keyPromise);
      }
      insist(inputBuffer.length <= MAX_FRAME, 'resource_limit');
    } catch { if (start) stop('protocol_error'); else process.exit(1); }
  });
  process.stdin.on('end', () => { if (!finished) { if (start) stop('host_disconnected'); else process.exit(1); } });
  process.stdin.on('error', () => stop('host_disconnected'));
  process.stdout.on('error', () => { stop('host_disconnected'); process.exitCode = 1; });
  for (const signal of ['SIGTERM', 'SIGINT']) process.on(signal, () => { if (start) stop('cancelled'); else process.exit(1); });
}
main().catch(() => { process.stderr.write('taosc Pi adapter: initialization failed\n'); process.exit(1); });
