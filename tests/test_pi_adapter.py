"""Real pinned Pi SDK with an in-process fake HTTP transport, never a provider."""

import asyncio
import json
import os
from pathlib import Path

import pytest
from taosc_llm.bridge import AdapterError, FinalReview, adapter_command, run_adapter
from taosc_llm.context import prepare_context
from taosc_llm.provider import ProviderConfig

PRELOAD = r'''
import { deepStrictEqual } from 'node:assert/strict';
const mode = __MODE__;
const streamEnd = __STREAM_END__;
const reasoningEffort = __REASONING_EFFORT__;
let count = 0;
let synthesisMaxTokens;
const encode = x => new TextEncoder().encode(x);
let expireDeadlines;
if (mode.startsWith('release-cleanup')) {
  const {default:fs} = await import('node:fs');
  const {syncBuiltinESMExports} = await import('node:module');
  const originalClose = fs.closeSync;
  fs.closeSync = function(fd) {
    let session = false;
    try { session = fs.readlinkSync('/proc/self/fd/' + fd).endsWith('.pi.jsonl'); } catch {}
    originalClose.call(this, fd);
    if (session) throw Object.assign(new Error('offline session close failure'), {code:'EIO'});
  };
  syncBuiltinESMExports();
}
if (mode.startsWith('release-transport')) {
  process.stdin.on('data', data => {
    if (data.toString().includes('"type":"host_outcome"')) process.exit(1);
  });
}
if (mode.startsWith('release-invalid')) {
  const write = process.stdout.write.bind(process.stdout);
  process.stdout.write = (data, ...args) => {
    if (typeof data === 'string' && data.includes('"type":"feedback_complete"')) {
      const frame = JSON.parse(data);
      frame.request_count = 1; // A null review cannot make an HTTP request.
      data = JSON.stringify(frame) + '\n';
    }
    return write(data, ...args);
  };
}
const hostSeconds = mode === 'auto-slow' ? [26] : mode === 'auto-delayed' ? [24] : mode === 'auto-low' ? [25,18,14,10,7,6]
  : mode === 'auto-quarter' ? [25,18,14,10,8] : [];
const budget = mode.startsWith('budget-') || mode.startsWith('auto-');
const twoEvaluations = ['budget-node', 'budget-python', 'budget-low', 'budget-soft'].includes(mode);
if (mode === 'feedback-deadline' || budget) {
  // Advance the operation clocks at protocol boundaries, independent of SDK
  // startup speed. The stall spends 21s of a turn with only 20s left.
  let now = 0;
  if (budget) Object.defineProperty(performance, 'now', {value: () => now});
  const schedule = globalThis.setTimeout, cancel = globalThis.clearTimeout;
  const deadlines = new Set();
  globalThis.setTimeout = (callback, milliseconds, ...args) => {
    if (!(budget ? [20000, 30000, 50000, 90000, 100000] : [30000]).includes(milliseconds)) {
      return schedule(callback, milliseconds, ...args);
    }
    const timer = {at: now + milliseconds, callback: () => callback(...args), unref() { return this; }};
    deadlines.add(timer);
    return timer;
  };
  globalThis.clearTimeout = timer => {
    if (!deadlines.delete(timer)) cancel(timer);
  };
  expireDeadlines = (elapsed = 30000) => {
    now += elapsed;
    for (const timer of [...deadlines]) {
      if (timer.at <= now && deadlines.delete(timer)) timer.callback();
    }
  };
  process.stdin.on('data', data => {
    // An uncleared synthesis deadline would fail before review admission.
    if (data.toString().includes('"type":"host_outcome"')) expireDeadlines();
    if (mode === 'auto-timeout' && data.toString().includes('"mode":"host"')) expireDeadlines(90001);
    if (hostSeconds.length && data.toString().includes('"mode":"host"')) {
      expireDeadlines(hostSeconds[count - 1] * 1000);
    } else if (mode === 'budget-low' && data.toString().includes('"type":"tool_result"')) {
      expireDeadlines(102 * 60 * 1000);
    } else if (mode === 'budget-soft' && data.toString().includes('"type":"tool_result"')) {
      expireDeadlines(92000);
    } else if (mode.startsWith('budget-') && (count === 2 || twoEvaluations) && data.toString().includes('"type":"tool_result"')) {
      const elapsed = ['budget-node', 'budget-python'].includes(mode) && count === 1 ? 40000 : 60000;
      expireDeadlines(elapsed);
    }
  });
}
if (mode === 'write-failure') {
  const {default:fs} = await import('node:fs');
  const {syncBuiltinESMExports} = await import('node:module');
  const originalWrite = fs.writeSync;
  fs.writeSync = function(fd, ...args) {
    if (fs.readlinkSync('/proc/self/fd/' + fd).endsWith('.errors/request-1.body')) {
      throw Object.assign(new Error('offline diagnostic disk full'), {code:'ENOSPC'});
    }
    return originalWrite.call(this, fd, ...args);
  };
  syncBuiltinESMExports();
}
globalThis.fetch = async (input, init) => {
  const url = input instanceof Request ? input.url : String(input);
  if (url !== __ENDPOINT__) throw Error('unexpected endpoint');
  const body = JSON.parse(init.body);
  if (body.model !== __MODEL__ || body.tool_choice !== undefined) throw Error('wrong model/protocol');
  deepStrictEqual(body.provider, __ROUTING__);
  count++;
  if (count === 1 && ['budget-success', 'budget-stall', 'auto-delayed'].includes(mode)) expireDeadlines(10000);
  if (mode === 'budget-stall' && count === 3) {
    return new Response(new ReadableStream({start(c) {
      init.signal.addEventListener('abort', () => c.error(Error('aborted')), {once:true});
      setImmediate(() => {
        expireDeadlines(21000);
        if (!init.signal.aborted) c.close();
      });
    }}), {headers:{'content-type':'text/event-stream'}});
  }
  if (mode === 'no-route') return new Response('{"error":{"message":"No matching endpoints"}}', {status:404});
  const reviewing = JSON.stringify(body.messages.at(-1)).includes('Host review phase:');
  const expectedEffort = reviewing && reasoningEffort && reasoningEffort !== 'minimal' ? 'low' : reasoningEffort;
  if (body.reasoning_effort !== (expectedEffort ?? undefined)) throw Error('wrong phase reasoning effort');
  if (!reviewing) synthesisMaxTokens ??= body.max_tokens;
  if (body.max_tokens !== (reviewing ? Math.min(synthesisMaxTokens, 32768) : synthesisMaxTokens)) {
    throw Error('wrong synthesis/review HTTP output budget');
  }
  if (reviewing) {
    if (body.tools !== undefined) throw Error('review offered executable tools');
    if (!JSON.stringify(body.messages).includes('Offline transport fixture only.')) throw Error('original proposal history missing');
    if (mode === 'feedback-auth') return new Response('{"error":{"message":"review denied"}}', {status:401});
    if (mode === 'feedback-cancel' || mode === 'feedback-timeout' || mode === 'feedback-deadline') {
      return new Response(new ReadableStream({start(c) {
        init.signal.addEventListener('abort', () => c.error(Error('aborted')), {once:true});
        if (mode === 'feedback-deadline') setImmediate(expireDeadlines);
        if (mode === 'feedback-cancel') setImmediate(() => process.kill(process.pid, 'SIGTERM'));
      }}), {headers:{'content-type':'text/event-stream'}});
    }
    const delta = mode === 'feedback-tool' ? {role:'assistant',tool_calls:[{index:0,id:'forbidden',type:'function',
      function:{name:'get_patch_context',arguments:'{}'}}]} : {role:'assistant',content:'# Session review\n\nEvidence was bounded; activation is distinct from outcome.'};
    const longReasoning = mode === 'feedback-long-reasoning';
    const exhausted = longReasoning && body.max_tokens <= 16384;
    const used = longReasoning ? Math.min(18000, body.max_tokens) : 7;
    if (longReasoning) {
      delta.reasoning_content = 'Private review reasoning. '.repeat(4096);
      if (exhausted) delete delta.content;
    }
    const event = {id:'review',object:'chat.completion.chunk',created:1,model:body.model,
      choices:[{index:0,delta,finish_reason:null}]};
    const end = {...event,choices:[{index:0,delta:{},finish_reason:mode === 'feedback-tool' ? 'tool_calls'
      : exhausted ? 'length' : 'stop'}],
      usage:{prompt_tokens:11,completion_tokens:used,total_tokens:11+used}};
    return new Response('data: '+JSON.stringify(event)+'\n\ndata: '+JSON.stringify(end)+'\n\ndata: [DONE]\n\n',
      {headers:{'content-type':'text/event-stream'}});
  }
  if (mode === 'rate' || mode === 'rate-no-budget' || mode === 'rate-long' ||
      mode === 'rate-cancel' || (mode === 'rate-recover' && count === 1)) {
    if (mode === 'rate-cancel') {
      setImmediate(() => process.kill(process.pid, 'SIGTERM'));
    }
    return new Response(JSON.stringify({error:{message:'offline-secret-for-transport'}}),
      {status:429,headers:{'retry-after': mode === 'rate-long' ? '31' : mode === 'rate-no-budget' ? '30' :
        mode === 'rate-cancel' ? '2' : '0'}});
  }
  if (mode === 'auth' || mode === 'write-failure' || (mode === 'failure-prefix' && count === 2)) return new Response(JSON.stringify({error:{message:'private-provider-body offline-secret-for-transport',detail:'private-response-detail'}}), {status:401});
  if (mode === 'checkpoint') {
    // Let the public message_end callback's deferred checkpoint run before
    // inspecting the sidecar while the next provider request is still active.
    await new Promise(resolve => setImmediate(resolve));
    const fs = await import('node:fs');
    const session = __SESSION_PATH__;
    fs.writeFileSync(session + (count === 1 ? '.initial' : '.live'), fs.readFileSync(session));
    if (count === 2) return new Response(new ReadableStream({start(c) {
      init.signal.addEventListener('abort', () => c.error(Error('aborted')), {once:true});
      setImmediate(() => process.kill(process.pid, 'SIGTERM'));
    }}),{headers:{'content-type':'text/event-stream'}});
  }
  if (mode === 'context-limit') return new Response(JSON.stringify({error:{code:'context_length_exceeded',message:'maximum context length exceeded: private context detail offline-secret-for-transport'}}), {status:400});
  if (mode === 'binary') return new Response(new Uint8Array([0,255,128,13,10,65,0]), {status:502,headers:{'content-type':'application/octet-stream'}});
  if (mode === 'large') return new Response('private-large-body offline-secret-for-transport\n' + 'x'.repeat(4 * 1024 * 1024 + 137), {status:503});
  if (mode === 'network') throw new TypeError('private network detail offline-secret-for-transport', {cause:new Error('private socket cause')});
  if (mode === 'partial-cancel') {
    let pulls = 0;
    return new Response(new ReadableStream({pull(c) {
      if (pulls++ === 0) c.enqueue(encode('cancelled-body offline-secret-for-transport\n'));
      else return new Promise(resolve => {
        init.signal.addEventListener('abort', () => {
          c.error(new Error('offline transfer cancelled')); resolve();
        }, {once:true});
        setImmediate(() => process.kill(process.pid, 'SIGTERM'));
      });
    }}), {status:502});
  }
  if (mode === 'partial') {
    let pulls = 0;
    return new Response(new ReadableStream({pull(c) {
      if (pulls++ === 0) c.enqueue(encode('partial-body offline-secret-for-transport\n'));
      else c.error(new Error('private interrupted transfer', {cause:new Error('private stream cause')}));
    }}), {status:502});
  }
  if (mode === 'redirect') return new Response('private redirect body offline-secret-for-transport',{status:302,headers:{location:'https://example.invalid/elsewhere'}});
  if (mode === 'cancel') {
    return new Response(new ReadableStream({start(c) {
      init.signal.addEventListener('abort', () => c.error(Error('aborted')), {once:true});
      setImmediate(() => process.kill(process.pid, 'SIGTERM'));
    }}),{headers:{'content-type':'text/event-stream'}});
  }
  const context = body.messages.flatMap(message => typeof message.content === 'string'
    ? [message.content] : (message.content ?? []).map(part => part.text ?? ''))
    .map(text => text.match(/"context_id"\s*:\s*"(ctx-[A-Za-z0-9_-]+)"/)?.[1]).find(Boolean);
  if (!context) throw Error('scoped JSON context missing');
  if (mode.startsWith('calls-') && count > 1) {
    const reply = body.messages.filter(message => message.role === 'tool').at(-1);
    const feedback = JSON.parse(typeof reply.content === 'string' ? reply.content : reply.content[0].text);
    if (feedback.budget.tool_calls.used !== count - 1 || feedback.budget.tool_calls.remaining < 0 ||
        feedback.budget.model_turns.used !== count - 1) throw Error('stale or missing attempt budget');
    const final = feedback.budget.tool_calls.remaining === 0 || feedback.budget.model_turns.remaining === 1;
    if (final !== (body.tools === undefined)) throw Error('wrong final-turn tool availability');
  }
  const chunk = (delta, finish=null) => 'data: ' + JSON.stringify({id:'offline',object:'chat.completion.chunk',created:1,
    model:body.model,choices:[{index:0,delta,finish_reason:finish}],
    ...(finish ? {usage:{prompt_tokens:11,completion_tokens:7,total_tokens:18}} : {})}) + '\n\n';
  const spacedPredicate = ' \t rax  <=\n 0  ';
  let data;
  const repeatedCalls = Number(mode.match(/^calls-(\d+)/)?.[1] ?? 0);
  const autoTurns = mode === 'auto-repeat' ? 2 : mode === 'auto-wrap' ? 8 : hostSeconds.length + 1;
  if (mode.startsWith('auto-') && count <= autoTurns) {
    const lookup = mode === 'auto-wrap' && count < autoTurns;
    const predicate = hostSeconds.length ? 'rax <= ' + count : spacedPredicate;
    const args = lookup ? {context_id:context} : {context_id:context,predicate};
    data = chunk({role:'assistant',tool_calls:[{index:0,id:'offline-auto-'+count,type:'function',
      function:{name:lookup ? 'get_patch_context' : 'evaluate_predicate',arguments:JSON.stringify(args)}}]});
    data += chunk({},'tool_calls') + 'data: [DONE]\n\n';
  } else if (count <= repeatedCalls) {
    const args = {context_id:context};
    const name = mode.endsWith('-invalid') ? 'unknown_tool' : 'get_patch_context';
    data = chunk({role:'assistant',tool_calls:[{index:0,id:'repeat-'+count,type:'function',
      function:{name,arguments:JSON.stringify(args)}}]});
    data += chunk({},'tool_calls') + 'data: [DONE]\n\n';
  } else if (mode === 'misplaced-filter' && count <= 4) {
    const register = {hit:'any',op:'ne',register:'rdx',value:'2'};
    const args = {context_id:context,domain:'all',filters:{baseline_outcome:'normal'},register,cursor:null};
    if (count === 2) args.filters.register = {...register,op:'eq'};
    if (count === 3) args.register.value = 9223372036854775807;
    if (count === 4) args.execute = null;
    data = chunk({role:'assistant',tool_calls:[{index:0,id:'filter-'+count,type:'function',
      function:{name:'list_cases',arguments:JSON.stringify(args)}}]});
    data += chunk({},'tool_calls') + 'data: [DONE]\n\n';
  } else if (mode.startsWith('release-') && !mode.endsWith('-final')) {
    data = chunk({role:'assistant',content:'{malformed'},'stop') + 'data: [DONE]\n\n';
  } else if (mode === 'missing-finish') data = chunk({role:'assistant',content:'incomplete'}) + 'data: [DONE]\n\n';
  else if (mode === 'truncated') data = chunk({role:'assistant',content:'incomplete'},'stop');
  else if (count <= 2 && mode !== 'abstain' && !mode.startsWith('release-') && !mode.startsWith('auto-') && !mode.startsWith('calls-')) {
    const slots = mode === 'slots';
    const name = budget && (twoEvaluations || count === 2) ? 'test_candidate'
      : count === 1 ? (slots ? 'get_case' : 'get_patch_context') : 'evaluate_predicate';
    const args = count === 1 && twoEvaluations ? {context_id:context,predicate:mode === 'budget-low' ? 'rax > 0' : 'rax < 0'}
      : count === 1 ? (slots ? {context_id:context,case_id:'function:0',include_all_obs:true} : {context_id:context})
      : {context_id:context,predicate:slots ? 'valid(o61) && o61 < 0' : mode.startsWith('spacing-') ? spacedPredicate : 'rax <= 0'};
    data = chunk({role:'assistant',content:'Intermediate explanation '+count,reasoning_content:'Intermediate reasoning '+count,
      tool_calls:[{index:0,id:'call-'+count,type:'function',function:{name,arguments:JSON.stringify(args)}}]});
    data += chunk({},'tool_calls') + 'data: [DONE]\n\n';
  } else if (count === 3 && (mode === 'results' || mode === 'slots')) {
    const tool = body.messages.filter(m => m.role === 'tool').at(-1);
    const result = JSON.parse(typeof tool.content === 'string' ? tool.content : tool.content[0].text);
    if (!result.ok || !/^r[1-9][0-9]*$/.test(result.result_id)) throw Error('missing short host result');
    const args = {context_id:context,result_id:result.result_id};
    const name = mode === 'slots' ? 'list_cases' : 'get_candidate_result';
    if (mode === 'slots') args.filters = {candidate_outcome:'other_crash'};
    data = chunk({role:'assistant',tool_calls:[{index:0,id:'result-call',type:'function',function:{name,arguments:JSON.stringify(args)}}]});
    data += chunk({},'tool_calls') + 'data: [DONE]\n\n';
  } else {
    let predicate = mode === 'abstain' || mode.endsWith('-final') ? null
      : mode === 'slots' ? 'valid(o61) && o61 < 0' : mode === 'spacing-exact' ? spacedPredicate : 'rax <= 0';
    if (mode === 'budget-low' || mode === 'budget-soft') {
      const replies = body.messages.filter(m => m.role === 'tool')
        .map(m => JSON.parse(typeof m.content === 'string' ? m.content : m.content[0].text));
      if (replies.at(-1)?.error?.code !== 'host_evaluation_budget_low') throw Error('missing budget refusal');
      predicate = replies.find(r => r.ok && r.result_id)?.predicate ?? null;
    }
    const proposal = {schema_version:1,context_id:context,decision:predicate === null ? 'abstain' : 'candidate',
      predicate,
      evidence_ids:[],assumptions:[],reason:'Offline transport fixture only.'};
    data = chunk({role:'assistant',content:JSON.stringify(proposal)}) + chunk({},'stop') + 'data: [DONE]\n\n';
  }
  return new Response(new ReadableStream({
    start(c) { c.enqueue(encode(data)); if (streamEnd === 'eof') c.close(); },
    cancel() {
      if (streamEnd === 'cancel-error') {
        throw new Error('private cancellation failure', {cause:new Error('private cancellation cause')});
      }
    },
  }), {headers:{'content-type':'text/event-stream'}});
};
'''


COMPACTION_PRELOAD = r'''
import {appendFileSync} from 'node:fs';
import {deepStrictEqual} from 'node:assert/strict';
const mode = __MODE__;
const effort = __REASONING_EFFORT__;
let contextId, contextWindow, synthesisMaxTokens, synthesisCalls = 0, summaries = 0;
const finalCall = mode === 'compact-repeat' ? 5 : 3;
const deadlines = new Set();
if (mode === 'compact-timeout') {
  const schedule = globalThis.setTimeout, cancel = globalThis.clearTimeout;
  globalThis.setTimeout = (callback, ms, ...args) => {
    if (ms !== 30000) return schedule(callback, ms, ...args);
    const timer = {callback: () => callback(...args), unref() {return this;}};
    deadlines.add(timer);
    return timer;
  };
  globalThis.clearTimeout = timer => {if (!deadlines.delete(timer)) cancel(timer);};
}
globalThis.fetch = async (input, init) => {
  if (String(input) !== __ENDPOINT__) throw Error('unexpected endpoint');
  const body = JSON.parse(init.body);
  if (body.model !== __MODEL__ || body.tool_choice !== undefined) throw Error('wrong model/protocol');
  deepStrictEqual(body.provider, __ROUTING__);
  const text = body.messages.map(m => typeof m.content === 'string' ? m.content
    : (m.content ?? []).map(b => b.text ?? '').join('')).join('\n');
  const summary = text.startsWith('You are a context summarization assistant.');
  const review = !summary && text.includes('Host review phase:');
  contextId ??= text.match(/"context_id"\s*:\s*"(ctx-[A-Za-z0-9_-]+)"/)?.[1];
  contextWindow ??= Number(text.match(/"context_window"\s*:\s*(\d+)/)?.[1]);
  synthesisMaxTokens ??= body.max_tokens;
  if (!contextId || !contextWindow) throw Error('missing host context');
  const expectedEffort = (summary || review) && effort && effort !== 'minimal' ? 'low' : effort;
  if (body.reasoning_effort !== (expectedEffort ?? undefined)) throw Error('wrong phase effort');
  const expectedMax = summary ? Math.min(synthesisMaxTokens, 16384)
    : review ? Math.min(synthesisMaxTokens, 32768) : synthesisMaxTokens;
  if (mode === 'compact-review-nothing' && review ? (body.max_tokens < 1 || body.max_tokens > expectedMax)
      : body.max_tokens !== expectedMax) throw Error('wrong phase output bound');
  if ((summary || review) && body.tools !== undefined) throw Error('summary/review offered tools');
  const kind = summary ? 'summary' : review ? 'review' : 'synthesis';
  appendFileSync(__SESSION_PATH__ + '.requests', JSON.stringify({kind, body}) + '\n');
  let delta, finish = 'stop', promptTokens = 11, outputTokens = 7;
  if (summary) {
    summaries++;
    if (mode === 'compact-auth' || (mode === 'compact-review-fail' && synthesisCalls === finalCall)) {
      return new Response('{"error":{"message":"private summary failure"}}', {status:401});
    }
    if (mode === 'compact-cancel' || mode === 'compact-timeout') {
      return new Response(new ReadableStream({start(c) {
        init.signal.addEventListener('abort', () => c.error(Error('summary aborted')), {once:true});
        setImmediate(() => {
          if (mode === 'compact-cancel') process.kill(process.pid, 'SIGTERM');
          else for (const timer of [...deadlines]) timer.callback();
        });
      }}), {headers:{'content-type':'text/event-stream'}});
    }
    delta = {role:'assistant',content:'Compacted fixture memory ' + summaries + '. ' +
      JSON.stringify({context_id:contextId}) + ' The host evaluated rax <= 0; consult result r1. Not repair proof.'};
    if (mode === 'compact-length') finish = 'length';
    if (mode === 'compact-tool') {
      delta = {role:'assistant',tool_calls:[{index:0,id:'forbidden-summary-tool',type:'function',
        function:{name:'test_candidate',arguments:JSON.stringify({context_id:contextId,predicate:'1'})}}]};
      finish = 'tool_calls';
    }
  } else if (review) {
    if (mode !== 'compact-review-nothing' && !text.includes('Compacted fixture memory')) throw Error('compacted history missing');
    // Above threshold on purpose: a completed review must not trigger more summaries.
    promptTokens = Math.ceil(contextWindow * 0.98);
    delta = {role:'assistant',content:'# Session review\n\nUnknown evidence is not success.'};
  } else {
    synthesisCalls++;
    if (mode.startsWith('compact-overflow') && (synthesisCalls === 3 ||
        (mode === 'compact-overflow-fail' && synthesisCalls > 3))) {
      promptTokens = Math.ceil(contextWindow * 0.995);
      outputTokens = 0;
      delta = {role:'assistant',content:''};
      finish = 'length';
    } else if (mode.startsWith('compact-limit-')) {
      promptTokens = mode === 'compact-limit-output' ? 11
        : mode === 'compact-limit-combined' ? Math.ceil(contextWindow * 0.98) : Math.ceil(contextWindow * 0.995);
      outputTokens = mode === 'compact-limit-output' ? synthesisMaxTokens
        : mode === 'compact-limit-combined' ? Math.ceil(contextWindow * 0.015)
        : mode === 'compact-limit-zero' ? 0 : 7;
      delta = {role:'assistant',content:''};
      finish = 'length';
    } else if (mode === 'compact-review-nothing') {
      promptTokens = Math.ceil(contextWindow * 0.98);
      delta = {role:'assistant',content:JSON.stringify({schema_version:1,context_id:contextId,
        decision:'abstain',predicate:null,evidence_ids:[],assumptions:[],
        reason:'Single-turn review skip fixture.'})};
    } else if (synthesisCalls < finalCall) {
      const name = synthesisCalls % 2 ? 'get_patch_context' : 'evaluate_predicate';
      const args = {context_id:contextId, ...(name === 'evaluate_predicate' ? {predicate:'rax <= 0'} : {})};
      delta = {role:'assistant',tool_calls:[{index:0,id:'compact-call-'+synthesisCalls,type:'function',
        function:{name,arguments:JSON.stringify(args)}}]};
      finish = 'tool_calls';
      if (synthesisCalls % 2 === 0 && !mode.startsWith('compact-overflow')) {
        promptTokens = mode === 'compact-explicit-threshold' ? 401000 : Math.ceil(contextWindow * 0.97);
      }
    } else {
      if (!summaries || !text.includes('Compacted fixture memory')) throw Error('no summary in continuation');
      if (text.includes('OLD_OBSERVATION_PAYLOAD')) throw Error('old tool payload was not compacted');
      const tool = body.messages.filter(m => m.role === 'tool').at(-1);
      const result = JSON.parse(typeof tool.content === 'string' ? tool.content : tool.content[0].text);
      if (!result.ok || !result.result_id) throw Error('recent evaluation result missing');
      if (mode.startsWith('compact-review')) {
        const reserve = Math.min(contextWindow - 1, Math.min(16384, Math.max(1, Math.floor(contextWindow * 0.1))));
        promptTokens = contextWindow - reserve - 5000;
      }
      delta = {role:'assistant',content:JSON.stringify({schema_version:1,context_id:contextId,
        decision:'candidate',predicate:'rax <= 0',evidence_ids:[result.result_id],assumptions:[],
        reason:'Offline compaction fixture only.'})};
    }
  }
  const event = {id:'compact',object:'chat.completion.chunk',created:1,model:body.model,
    choices:[{index:0,delta,finish_reason:null}]};
  const end = {...event,choices:[{index:0,delta:{},finish_reason:finish}],
    ...(mode === 'compact-missing-usage' && summary ? {} : {usage:{prompt_tokens:promptTokens,
      completion_tokens:outputTokens,total_tokens:promptTokens+outputTokens,
      prompt_tokens_details:{cached_tokens:mode.startsWith('compact-limit-') ? Math.floor(promptTokens/2) : 0}}})};
  return new Response('data: '+JSON.stringify(event)+'\n\ndata: '+JSON.stringify(end)+'\n\ndata: [DONE]\n\n',
    {headers:{'content-type':'text/event-stream'}});
};
'''


@pytest.mark.parametrize("error_code", ["timeout", "cancelled", "host_evaluation_timeout", None])
def test_closed_tool_result_pipe_preserves_only_valid_terminal(tmp_path, monkeypatch, error_code):
    import sys
    from types import SimpleNamespace
    from taosc_llm import bridge
    from test_context_tools import make_dataset

    context = prepare_context(make_dataset(tmp_path / "dataset"), run_dir=tmp_path / "run")
    calls = []
    tool = "test_candidate" if error_code == "host_evaluation_timeout" else "get_patch_context"
    now = 0
    monkeypatch.setattr(bridge, "time", SimpleNamespace(monotonic=lambda: now))

    def drained_tool(current, name, arguments, *, operation_check=None):
        nonlocal now
        calls.append(name)
        if name == "test_candidate":
            now = 60
            operation_check()  # More than a whole provider turn, but still admitted.
            now = 90
            with pytest.raises(TimeoutError):
                operation_check()
        return {"context_id": current.context_id, "ok": False,
                "error": {"code": "backend_error", "message": "operation stopped"}}

    monkeypatch.setattr(type(context), "call_tool", drained_tool)
    # A worker terminal can precede host tool settlement. Close its input first
    # so the bridge's late tool_result write deterministically hits a dead pipe.
    worker = tmp_path / "closed-pipe.py"
    worker.write_text('''import json, os, sys
start = json.loads(sys.stdin.readline())
os.close(0)
envelope = {key: start[key] for key in ("protocol_version", "run_id")}
def emit(frame):
    print(json.dumps({**envelope, **frame}), flush=True)
tool = ''' + repr(tool) + '''
args = {"context_id": start["context_id"]}
if tool == "test_candidate":
    args["predicate"] = "rax <= 0"
emit({"request_id": "tool-1", "type": "tool_request", "context_id": start["context_id"],
      "tool": tool, "arguments": args})
code = ''' + repr(error_code) + '''
if code is not None:
    emit({"request_id": start["request_id"], "type": "turn_failed", "error_code": code,
          "remote_settled": True, "request_count": 1, "retry_after_seconds": None, "http_status": None})
sys.exit(1)
''')
    monkeypatch.setattr(bridge, "DEFAULT_SYNTHESIS_TIMEOUT", 90)
    provider = ProviderConfig(api_key="offline-closed-pipe", base_url="https://example.invalid/v1", model="offline",
                              timeout_seconds=30)
    journal = tmp_path / "turn.jsonl"
    operation = run_adapter(context, provider, [sys.executable, str(worker)], "offline", journal)
    if error_code is None:
        with pytest.raises(AdapterError, match="missing or oversized adapter frame"):
            asyncio.run(operation)
    else:
        terminal = asyncio.run(operation)
        assert terminal["type"] == "turn_failed" and terminal["error_code"] == error_code
        assert terminal["remote_settled"] is True
    assert calls == [tool]
    frames = [record["frame"] for record in native_records(journal)]
    assert not any(frame["type"] == "tool_result" for frame in frames)
    assert context._results == {}


@pytest.fixture
def adapter_context(tmp_path):
    root = os.environ.get("TAOSC_LLM_PI_SDK_ROOT")
    if not root:
        pytest.skip("set TAOSC_LLM_PI_SDK_ROOT for offline pinned-SDK tests")
    from test_context_tools import make_dataset
    return prepare_context(make_dataset(tmp_path / "dataset"), run_dir=tmp_path / "run"), Path(root)


def provider_script(mode, *, base_url="https://example.invalid/v1", model="offline-exact-model",
                    stream_end="eof", reasoning_effort=None, session_path=None, routing=None):
    source = COMPACTION_PRELOAD if mode.startswith("compact-") else PRELOAD
    return (source.replace("__MODE__", json.dumps(mode))
            .replace("__ROUTING__", "undefined" if routing is None else json.dumps(routing))
            .replace("__ENDPOINT__", json.dumps(base_url + "/chat/completions"))
            .replace("__MODEL__", json.dumps(model))
            .replace("__STREAM_END__", json.dumps(stream_end))
            .replace("__REASONING_EFFORT__", json.dumps(reasoning_effort))
            .replace("__SESSION_PATH__", json.dumps(str(session_path) if session_path else None)))


def offline_adapter(root, tmp_path, mode, *, session_path=None,
                    api_key="offline-secret-for-transport", stream_end="eof", reasoning_effort=None,
                    timeout_seconds=30, max_tokens=65536,
                    context_window=400000, compaction_threshold=None, max_turns=128, max_tool_calls=256):
    preload = tmp_path / "provider.mjs"
    preload.write_text(provider_script(mode, stream_end=stream_end, reasoning_effort=reasoning_effort,
                                       session_path=session_path))
    command = adapter_command(root)
    command[1:1] = ["--import", str(preload)]
    provider = ProviderConfig(api_key=api_key, base_url="https://example.invalid/v1",
                              model="offline-exact-model", timeout_seconds=timeout_seconds,
                              max_tokens=max_tokens, reasoning_effort=reasoning_effort,
                              context_window=context_window, compaction_threshold=compaction_threshold,
                              max_turns=max_turns, max_tool_calls=max_tool_calls)
    return command, provider


def operation(adapter_context, tmp_path, mode, *, journal=None, on_complete=None, **options):
    context, root = adapter_context
    journal = journal if journal is not None else tmp_path / "turn.jsonl"
    command, provider = offline_adapter(root, tmp_path, mode, session_path=journal.with_suffix(".pi.jsonl"), **options)
    result = asyncio.run(run_adapter(context, provider, command, "offline", journal,
                                    on_complete=on_complete))
    assert provider.api_key not in journal.read_text()
    return result, context


def native_records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def tool_replies(directory, session='turn.pi.jsonl'):
    return [json.loads(row['message']['content'][0]['text'])
            for row in native_records(directory / session)
            if row.get('type') == 'message' and row['message']['role'] == 'toolResult']


@pytest.mark.parametrize('limit', [5, 6, 7])
def test_pi_tool_budget_rounded_boundary_and_single_nudge(adapter_context, tmp_path, limit):
    result, _ = operation(adapter_context, tmp_path, f'calls-{limit}', max_tool_calls=limit)
    assert result['type'] == 'turn_complete' and result['tool_calls'] == limit
    replies = tool_replies(tmp_path)
    threshold = (4 * limit + 4) // 5
    for used, reply in enumerate(replies, 1):
        assert reply['budget']['tool_calls'] == {'used': used, 'remaining': limit - used, 'limit': limit}
        assert reply['budget']['model_turns'] == {'used': used, 'remaining': 128 - used, 'limit': 128}
        assert ('nudge' in reply['budget']) == (used == threshold)
    assert 'best tested candidate' in replies[threshold - 1]['budget']['nudge']
    assert replies[-1]['budget']['tool_calls']['remaining'] == 0


def test_pi_turn_budget_nudges_once_before_tool_free_submission(adapter_context, tmp_path):
    result, _ = operation(adapter_context, tmp_path, 'calls-9', max_turns=10)
    assert result['type'] == 'turn_complete' and result['model_turns'] == 10
    assert [r['budget']['model_turns']['used'] for r in tool_replies(tmp_path) if 'nudge' in r['budget']] == [8]


@pytest.mark.parametrize('invalid', [False, True])
def test_pi_tool_budget_stops_valid_and_invalid_requests(adapter_context, tmp_path, invalid):
    mode = 'calls-3-invalid' if invalid else 'calls-3'
    result, _ = operation(adapter_context, tmp_path, mode, max_tool_calls=2)
    assert result['type'] == 'turn_failed' and result['error_code'] == 'resource_limit'
    frames = [row['frame'] for row in native_records(tmp_path / 'turn.jsonl')]
    assert len([frame for frame in frames if frame['type'] == 'tool_request']) == (0 if invalid else 2)
    replies = tool_replies(tmp_path)
    assert [reply['budget']['tool_calls']['used'] for reply in replies[:2]] == [1, 2]
    assert replies[1]['budget']['tool_calls']['remaining'] == 0
    if invalid:
        assert all(not reply['ok'] and reply['error']['code'] == 'invalid_arguments' for reply in replies)


def test_pi_attempt_budgets_reset_and_review_stays_tool_free(adapter_context, tmp_path):
    async def review(proposal):
        return FinalReview('Host review phase: frozen host outcome. Markdown only; no tools.')

    for index in range(2):
        directory = tmp_path / str(index)
        directory.mkdir()
        result, _ = operation(adapter_context, directory, 'calls-5', max_tool_calls=6, on_complete=review)
        assert result['type'] == 'turn_complete' and result['tool_calls'] == 5
        assert result['session_feedback']['tool_calls'] == 0
        assert result['session_feedback']['model_turns'] == 1
        replies = tool_replies(directory)
        assert [reply['budget']['tool_calls']['used'] for reply in replies] == [1, 2, 3, 4, 5]
        assert sum('nudge' in reply['budget'] for reply in replies) == 1
        frames = [row['frame'] for row in native_records(directory / 'turn.jsonl')]
        outcome = next(i for i, frame in enumerate(frames) if frame['type'] == 'host_outcome')
        assert not any(frame['type'] == 'tool_request' for frame in frames[outcome:])


@pytest.mark.parametrize('known,unknown,admission,ok,mode,limit,host_ok,escalates', [
    (0, 3, 'eligible', True, 'offline', 2, True, True),
    (1, 2, 'eligible', True, 'offline', 2, True, True),
    (0, 3, 'eligible', True, 'offline', 2, False, True),
    (3, 0, 'eligible', True, 'offline', 2, True, False),
    (1, 1, 'eligible', True, 'offline', 2, True, False),
    (0, 0, 'eligible', True, 'offline', 2, True, False),
    (0, 3, 'rejected-predicate-trap', True, 'offline', 2, True, False),
    (0, 3, 'eligible-known-trap', True, 'offline', 2, True, False),
    (0, 3, 'missing', True, 'offline', 2, True, False),
    (0, 3, 'eligible', False, 'offline', 2, True, False),
    (0, 3, 'eligible', True, 'host', 2, True, False),
    (0, 3, 'eligible', True, 'offline', 1, True, False),
])
def test_pi_automatic_host_evaluation_is_separate_and_charged(
        adapter_context, tmp_path, monkeypatch, known, unknown, admission, ok, mode, limit, host_ok, escalates):
    context, _ = adapter_context
    calls = []
    offline = {'context_id': context.context_id, 'ok': ok, 'mode': mode, 'predicate': 'rax <= 0',
               'objective': {'candidate_known': known, 'candidate_unknown': unknown},
               'admission': {'status': 'eligible' if admission == 'eligible-known-trap' else admission,
                             'predicate_traps': 0 if admission == 'eligible' else 1}}
    if admission == 'missing':
        del offline['admission']
    host = {'context_id': context.context_id, 'ok': host_ok, 'mode': 'host', 'predicate': 'rax <= 0',
            'objective': {'candidate_known': 2, 'candidate_unknown': 1}}

    def call_tool(current, name, arguments, *, operation_check=None):
        if operation_check:
            operation_check()
        calls.append((name, arguments))
        return offline if name == 'evaluate_predicate' else host

    monkeypatch.setattr(type(context), 'call_tool', call_tool)
    result, _ = operation(adapter_context, tmp_path, 'auto-result', max_tool_calls=limit)
    assert result['type'] == 'turn_complete', result
    assert result['tool_calls'] == (2 if escalates else 1)
    assert [name for name, _ in calls] == (['evaluate_predicate', 'test_candidate'] if escalates
                                         else ['evaluate_predicate'])
    requested = {'context_id': context.context_id, 'predicate': ' \t rax  <=\n 0  '}
    assert all(arguments == requested for _, arguments in calls)
    frames = [row['frame'] for row in native_records(tmp_path / 'turn.jsonl')]
    assert [frame['tool'] for frame in frames if frame['type'] == 'tool_request'] == [name for name, _ in calls]
    assert [frame['result'] for frame in frames if frame['type'] == 'tool_result'] == ([offline, host] if escalates else [offline])
    reply, = tool_replies(tmp_path)
    budget = reply.pop('budget')
    assert budget['tool_calls'] == {'used': len(calls), 'remaining': limit - len(calls), 'limit': limit}
    assert ('nudge' in budget) == (len(calls) >= (4 * limit + 4) // 5)
    if escalates:
        automatic = reply.pop('automatic_host_evaluation')
        assert automatic['result'] == host and automatic['tool'] == 'test_candidate'
        assert automatic['host_result_id'] is None
        assert 'Automatic host evaluation' in automatic['label'] and 'not offline inference' in automatic['label']
    else:
        assert 'automatic_host_evaluation' not in reply
    assert reply == offline  # Unknowns and offline provenance are unchanged.


@pytest.mark.parametrize('mode,reason,used,host_calls', [
    ('auto-repeat', 'already_host_evaluated', 0, 1),
    ('auto-prior', 'already_host_evaluated', 0, 0),
    ('auto-wrap', 'tool_budget_wrap_up', 0, 0),
    ('auto-slow', 'host_evaluation_budget_low', 26, 1),
    ('auto-delayed', 'host_evaluation_budget_low', 34, 1),  # 10s provider + 24s host; 66s < 3 * 24s.
    ('auto-quarter', 'host_evaluation_budget_low', 75, 5),
    ('auto-low', 'host_evaluation_budget_low', 80, 6),
])
def test_pi_offline_skip_respects_synthesis_time(adapter_context, tmp_path, monkeypatch, mode, reason, used, host_calls):
    from taosc_llm import bridge

    monkeypatch.setattr(bridge, 'DEFAULT_SYNTHESIS_TIMEOUT', 100)
    context, _ = adapter_context
    calls = []

    def call_tool(current, name, arguments, *, operation_check=None):
        calls.append(name)
        response = {'context_id': current.context_id, 'ok': True}
        if name != 'get_patch_context':
            response.update(predicate=arguments['predicate'].strip(),
                            mode='host' if name == 'test_candidate' else 'offline',
                            objective={'candidate_known': 0, 'candidate_unknown': 2},
                            admission={'status': 'eligible', 'predicate_traps': 0})
        if mode == 'auto-prior':
            response['host_evaluated'] = True
        return response

    monkeypatch.setattr(type(context), 'call_tool', call_tool)
    result, _ = operation(adapter_context, tmp_path, mode, max_tool_calls=10 if mode == 'auto-wrap' else 32)
    assert result['type'] == 'turn_complete' and result['tool_calls'] == len(calls)
    assert calls.count('test_candidate') == host_calls
    replies = tool_replies(tmp_path)
    last = replies[-1]
    assert last['mode'] == 'offline' and 'automatic_host_evaluation' not in last
    assert last['automatic_host_evaluation_skipped'] == reason
    if reason == 'host_evaluation_budget_low':
        assert 'already host-tested' in last['automatic_host_evaluation_note']
    else:
        assert 'automatic_host_evaluation_note' not in last
    assert last['budget']['synthesis_seconds'] == {'limit': 100, 'used': used, 'remaining': 100 - used}
    if mode == 'auto-low':
        assert [r['budget']['synthesis_seconds']['used'] for r in replies if 'nudge' in r['budget']] == [80]


@pytest.mark.parametrize('host_clock', ['node', 'python'])
def test_pi_automatic_host_timeout_propagates_without_retry(adapter_context, tmp_path, monkeypatch, host_clock):
    from types import SimpleNamespace
    from taosc_llm import bridge
    context, _ = adapter_context
    calls = []
    now = 0
    monkeypatch.setattr(bridge, 'DEFAULT_SYNTHESIS_TIMEOUT', 90)
    if host_clock == 'python':
        monkeypatch.setattr(bridge, 'time', SimpleNamespace(monotonic=lambda: now))

    def call_tool(current, name, arguments, *, operation_check=None):
        nonlocal now
        calls.append(name)
        if host_clock == 'python' and name == 'test_candidate':
            now += 91
        return {'context_id': current.context_id, 'ok': True, 'predicate': 'rax <= 0',
                'mode': 'offline' if name == 'evaluate_predicate' else 'host',
                'objective': {'candidate_known': 0, 'candidate_unknown': 2},
                'admission': {'status': 'eligible', 'predicate_traps': 0}}

    monkeypatch.setattr(type(context), 'call_tool', call_tool)
    result, _ = operation(adapter_context, tmp_path, 'auto-timeout', max_tool_calls=2)
    assert result['type'] == 'turn_failed' and result['error_code'] == 'host_evaluation_timeout'
    assert calls == ['evaluate_predicate', 'test_candidate']
    assert result['request_count'] == 1


def test_standalone_offline_tool_never_executes(tmp_path, monkeypatch):
    from test_context_tools import make_dataset
    from taosc_llm import evaluation
    context = prepare_context(make_dataset(tmp_path / 'dataset'), run_dir=tmp_path / 'run',
                              replay_socket=tmp_path / 'must-not-open.sock')
    evaluate = evaluation.evaluate_dataset
    calls = []

    def offline_only(dataset, predicate, *, execute, replay_socket, **kwargs):
        calls.append(execute)
        assert execute is False and replay_socket is None
        return evaluate(dataset, predicate, execute=execute, replay_socket=replay_socket, **kwargs)

    monkeypatch.setattr(evaluation, 'evaluate_dataset', offline_only)
    response = context.call_tool('evaluate_predicate', {'context_id': context.context_id, 'predicate': 'rax <= 0'})
    assert response['ok'] and response['mode'] == 'offline'
    assert response['objective']['candidate_unknown'] > response['objective']['candidate_known']
    assert calls == [False] and 'automatic_host_evaluation' not in response
    report = evaluate(context.dataset, 'rax <= 0', execute=False,
                      replay_socket=context.replay_socket, cache_dir=context.run_dir / 'cache')
    assert report['evaluation_mode'] == 'offline'


def assert_error_body(directory, expected, *, status, request_index=1, complete=True, request_count=1):
    assert directory.stat().st_mode & 0o777 == 0o700
    events_path = directory / "events.jsonl"
    body_path = directory / f"request-{request_index}.body"
    assert events_path.stat().st_mode & 0o777 == 0o600
    assert body_path.stat().st_mode & 0o777 == 0o600
    assert body_path.read_bytes() == expected
    events = native_records(events_path)
    responses = [event for event in events if event["type"] == "http_response"]
    assert len(responses) == request_count
    responses = [event for event in responses if event['request_index'] == request_index]
    assert responses[0]["request_index"] == request_index
    assert responses[0]["status"] == status
    assert isinstance(responses[0]["status_text"], str)
    assert responses[0]["body_file"] == body_path.name
    endings = [event for event in events if event["type"] == "http_body_end" and event['request_index'] == request_index]
    assert endings == [{"type": "http_body_end", "request_index": request_index,
                        "complete": complete, "body_bytes": len(expected)}]
    return events


def load_native_session(root, path, *, export=False):
    """Use the pinned SDK's public reader and real standalone HTML exporter."""
    import subprocess

    package = root / "node_modules" / "@earendil-works" / "pi-coding-agent"
    metadata = json.loads((package / "package.json").read_text())
    entry = package / metadata["exports"]["."]["import"]
    exporter = package / "dist" / "core" / "export-html" / "index.js"
    code = r'''
globalThis.fetch = () => { throw Error('native consumer must remain offline'); };
const {SessionManager} = await import(process.argv[1]);
const session = SessionManager.open(process.argv[3]);
if (process.argv[4] === 'export') {
  const {exportFromFile} = await import(process.argv[2]);
  await exportFromFile(process.argv[3], {outputPath:process.argv[3]+'.html'});
}
console.log(JSON.stringify({header:session.getHeader(),entries:session.getEntries(),
  messages:session.buildSessionContext().messages}));
'''
    completed = subprocess.run(
        [adapter_command(root)[0], "--input-type=module", "-e", code,
         entry.resolve().as_uri(), exporter.resolve().as_uri(), str(path),
         "export" if export else "load"],
        capture_output=True, text=True, check=True, timeout=30)
    return json.loads(completed.stdout)


@pytest.mark.parametrize("ok,predicate", [(True, "rax < 0"), (True, None), (False, "rax <= 0")])
def test_host_checks_only_successful_exact_predicate_response(adapter_context, tmp_path, monkeypatch,
                                                             ok, predicate):
    context, _ = adapter_context
    original = type(context).call_tool

    def call_tool(current, name, arguments, *, operation_check=None):
        response = original(current, name, arguments, operation_check=operation_check)
        if name == "evaluate_predicate":
            response = {**response, "ok": ok, "predicate": predicate,
                        "valid_syntax": True}  # Obsolete marker must confer no authority.
        return response

    monkeypatch.setattr(type(context), "call_tool", call_tool)
    result, _ = operation(adapter_context, tmp_path, "tools")
    assert result["type"] == "turn_complete"
    assert result["host_checked_predicates"] == (["rax <= 0"] if ok else [])


@pytest.mark.parametrize("session_feedback", [False, True])
@pytest.mark.parametrize("exact", [False, True])
def test_synthesis_exact_whitespace_and_callback_accounting(adapter_context, tmp_path, monkeypatch,
                                                           session_feedback, exact):
    from taosc_llm import evaluation, synthesis

    context, root = adapter_context
    command, provider = offline_adapter(root, tmp_path, "spacing-exact" if exact else "spacing-canonical", max_tool_calls=2)
    monkeypatch.setattr(synthesis, "adapter_command", lambda _: command)
    original_evaluate = evaluation.evaluate_dataset
    requested = " \t rax  <=\n 0  "

    def evaluate(dataset, predicate, *, execute, **kwargs):
        if execute:
            assert predicate == (requested if exact else 'rax <= 0')
            raise RuntimeError("offline post-proposal evaluation failure")
        return original_evaluate(dataset, predicate, execute=execute, **kwargs)

    monkeypatch.setattr(evaluation, "evaluate_dataset", evaluate)
    with pytest.raises(RuntimeError, match="post-proposal evaluation failure"):
        asyncio.run(synthesis.synthesize_context(context, provider, max_rounds=1,
                                                session_feedback=session_feedback))
    record = json.loads((context.run_dir / "run.json").read_text())
    journal = context.run_dir / "trials" / "1" / "turn-1.jsonl"
    frames = [entry["frame"] for entry in native_records(journal)]
    complete = next(frame for frame in frames if frame["type"] == "turn_complete")
    response = next(frame["result"] for frame in frames if frame["type"] == "tool_result"
                    and "predicate" in frame["result"])
    assert response["ok"] is True and response["predicate"] == "rax <= 0"
    assert record["status"] == "infrastructure_error"
    assert record["attempts"] == [{**{key: value for key, value in complete.items() if key != "final_text"},
                                  "host_inspected_context": True, "host_checked_predicates": [requested]}]
    assert complete["request_count"] == 3 and complete["usage"]["totalTokens"] == 54
    assert "session_feedback" not in record
    assert not any(frame["type"] == "host_outcome" for frame in frames)
    if session_feedback:
        assert frames[-1]["type"] == "turn_failed" and frames[-1]["error_code"] == "cancelled"


def test_synthesis_pins_adapter_across_checkout_change(adapter_context, tmp_path, monkeypatch):
    from taosc_llm import bridge, synthesis

    context, root = adapter_context
    live = tmp_path / "adapter.mjs"
    live.write_bytes(bridge._ADAPTER_SOURCE)
    monkeypatch.setattr(bridge, "_ADAPTER", live)
    command, provider = offline_adapter(root, tmp_path, "release-malformed")
    monkeypatch.setattr(synthesis, "adapter_command", lambda _: command)
    prepare = synthesis.prepare_context

    def change_checkout(*args, **kwargs):
        if kwargs["feedback"]:
            # A new process must still start the original strict protocol peer.
            live.write_text("throw new Error('incompatible protocol revision');\n")
            (tmp_path / "provider.mjs").write_text(provider_script("abstain"))
        return prepare(*args, **kwargs)

    monkeypatch.setattr(synthesis, "prepare_context", change_checkout)
    result = asyncio.run(synthesis.synthesize_context(context, provider, max_rounds=2))
    assert [r["status"] for r in result["rounds"]] == ["parse_rejected", "abstained"]
    assert [r["request_count"] for r in result["attempts"]] == [1, 1]
    assert all(r["remote_settled"] for r in result["attempts"])


@pytest.mark.parametrize("model", ["Lab/Model-X:1214", "Other:cloud"])
def test_ollama_sends_exact_model_from_provider_file(adapter_context, tmp_path, model):
    from taosc_llm.provider import load_provider

    context, root = adapter_context
    base_url = "https://ollama.com/v1"
    path = tmp_path / ".env"
    path.write_text(f'OPENAI_API_KEY=offline-only\nOPENAI_BASE_URL={base_url}\nOPENAI_MODEL="{model}"\n')
    preload = tmp_path / "provider.mjs"
    preload.write_text(provider_script("abstain", base_url=base_url, model=model))
    command = adapter_command(root)
    command[1:1] = ["--import", str(preload)]
    result = asyncio.run(run_adapter(context, load_provider(path), command, "offline", tmp_path / "turn.jsonl"))
    assert result["type"] == "turn_complete", result
    assert result["request_count"] == 1
    assert result["provider_metadata"]["model"] == model


@pytest.mark.parametrize("model,options,routing,mode", [
    ("deepseek/test-model", "TAOSC_LLM_OPENROUTER_PROVIDER=deepseek\n",
     {"only": ["deepseek"], "allow_fallbacks": False}, "tools"),
    ("other/Model-X:latest", "TAOSC_LLM_OPENROUTER_PROVIDER=google-vertex/us-east5\n"
     "TAOSC_LLM_OPENROUTER_QUANTIZATIONS=bf16, fp16,fp32\n",
     {"only": ["google-vertex/us-east5"], "allow_fallbacks": False, "quantizations": ["bf16", "fp16", "fp32"]}, "tools"),
    ("other/test", "TAOSC_LLM_OPENROUTER_QUANTIZATIONS=fp16\n",
     {"allow_fallbacks": False, "quantizations": ["fp16"]}, "tools"),
    ("other/test", "", None, "tools"),
    ("deepseek/test-model", "TAOSC_LLM_OPENROUTER_PROVIDER=deepseek\nTAOSC_LLM_OPENROUTER_QUANTIZATIONS=bf16\n",
     {"only": ["deepseek"], "allow_fallbacks": False, "quantizations": ["bf16"]}, "no-route"),
])
def test_openrouter_routing_covers_tools_and_review(adapter_context, tmp_path, monkeypatch, model, options, routing, mode):
    from taosc_llm.provider import load_provider

    context, root = adapter_context
    base_url = "https://openrouter.ai/api/v1"
    path = tmp_path / ".env.openrouter"
    path.write_text(f"OPENAI_API_KEY=offline-only\nOPENAI_BASE_URL={base_url}\nOPENAI_MODEL={model}\n"
                    f"TAOSC_LLM_PROFILE=openai-compatible\n{options}")
    monkeypatch.setenv("TAOSC_LLM_OPENROUTER_PROVIDER", "ambient-vendor")
    monkeypatch.setenv("TAOSC_LLM_OPENROUTER_QUANTIZATIONS", "fp4")
    preload = tmp_path / "provider.mjs"
    preload.write_text(provider_script(mode, base_url=base_url, model=model, routing=routing))
    command = adapter_command(root)
    command[1:1] = ["--import", str(preload)]

    async def review(proposal):
        return FinalReview("Host review phase: return Markdown without tools.")

    result = asyncio.run(run_adapter(context, load_provider(path), command, "offline", tmp_path / "turn.jsonl",
                                     on_complete=review))
    if mode == "no-route":
        assert result["type"] == "turn_failed" and result["request_count"] == 1
        assert result["http_status"] == 404 and result["error_code"] == "provider_capability_rejected"
        return
    assert result["type"] == "turn_complete" and result["request_count"] == 3, result
    assert result["provider_metadata"].get("openrouter_routing") == routing
    assert result["session_feedback"]["type"] == "feedback_complete"
    assert result["session_feedback"]["request_count"] == 1


@pytest.fixture
def compact_context(adapter_context, monkeypatch):
    context, _ = adapter_context
    call_tool = type(context).call_tool

    def with_old_observations(current, name, arguments, **kwargs):
        result = call_tool(current, name, arguments, **kwargs)
        if name == 'get_patch_context':
            result = {**result, 'old_observations': 'OLD_OBSERVATION_PAYLOAD' + 'x' * 90000}
        return result

    monkeypatch.setattr(type(context), 'call_tool', with_old_observations)
    return adapter_context


@pytest.mark.parametrize('mode,effort,window,max_tokens', [
    ('compact-success', None, 400000, 65536),
    ('compact-success', 'minimal', 40000, 4096),
    ('compact-repeat', 'max', 400000, 65536),
    ('compact-missing-usage', None, 400000, 65536),
])
def test_compaction_preserves_recent_evidence_and_accounts_all_requests(
        compact_context, tmp_path, mode, effort, window, max_tokens):
    result, context = operation(compact_context, tmp_path, mode, reasoning_effort=effort,
                                context_window=window, max_tokens=max_tokens)
    assert result['type'] == 'turn_complete', result
    assert result['remote_settled'] and result['host_checked_predicates'] == ['rax <= 0']
    assert context.validate_proposal(result['final_text'])['predicate'] == 'rax <= 0'
    sidecar = tmp_path / 'turn.pi.jsonl'
    requests = native_records(Path(str(sidecar) + '.requests'))
    summaries = [row for row in requests if row['kind'] == 'summary']
    assert len(summaries) == (2 if mode == 'compact-repeat' else 1)
    assert result['request_count'] == result['model_turns'] == len(requests)
    assert result['tool_calls'] == (5 if mode == 'compact-repeat' else 3)
    if mode == 'compact-repeat':
        repeated = tool_replies(tmp_path)[-1]
        assert repeated['host_evaluated'] is True
        assert repeated['automatic_host_evaluation_skipped'] == 'already_host_evaluated'
    expected_reserve = min(window - 1, min(16384, max(1, window // 10)))
    assert result['provider_metadata']['compaction']['reserve_tokens'] == expected_reserve
    assert result['provider_metadata']['compaction']['threshold_tokens'] == window - expected_reserve
    if mode == 'compact-missing-usage':
        assert result['usage'] is None
    else:
        threshold_input = (window * 97 + 99) // 100
        expected_input = sum(threshold_input if index % 2 else 11
                             for index in range(4 if mode == 'compact-repeat' else 2)) + 11 * (len(summaries) + 1)
        assert result['usage'] == {'scope': 'all_requests', 'input': expected_input,
                                   'output': 7 * len(requests), 'totalTokens': expected_input + 7 * len(requests)}
    records = native_records(sidecar)
    checkpoints = [row for row in records if row['type'] == 'compaction']
    assert len(checkpoints) == len(summaries)
    assert 'OLD_OBSERVATION_PAYLOAD' in json.dumps(records)
    loaded = load_native_session(compact_context[1], sidecar, export=True)
    assert 'Compacted fixture memory' in json.dumps(loaded['messages'])
    assert 'OLD_OBSERVATION_PAYLOAD' not in json.dumps(loaded['messages'])


def test_explicit_compaction_threshold_decouples_trigger_from_context_window(compact_context, tmp_path):
    result, context = operation(compact_context, tmp_path, 'compact-explicit-threshold',
                                context_window=500000, compaction_threshold=400000, max_tokens=100000)
    assert result['type'] == 'turn_complete', result
    assert context.validate_proposal(result['final_text'])['predicate'] == 'rax <= 0'
    compaction_meta = result['provider_metadata']['compaction']
    assert compaction_meta == {
        'enabled': True, 'threshold_tokens': 400000, 'reserve_tokens': 100000,
        'keep_recent_tokens': 20000, 'max_tokens': 16384,
    }
    requests = native_records(Path(str(tmp_path / 'turn.pi.jsonl') + '.requests'))
    assert len([row for row in requests if row['kind'] == 'summary']) == 1


@pytest.mark.parametrize('mode,code,settled', [
    ('compact-auth', 'compaction_failed', True),
    ('compact-length', 'compaction_failed', True),
    ('compact-tool', 'compaction_failed', True),
    ('compact-cancel', 'cancelled', False),
    ('compact-timeout', 'timeout', False),
    ('compact-budget', 'resource_limit', True),
])
def test_compaction_failures_never_admit_summary_or_more_tools(compact_context, tmp_path, mode, code, settled):
    result, _ = operation(compact_context, tmp_path, mode, max_turns=2 if mode == 'compact-budget' else 128)
    assert result['type'] == 'turn_failed' and result['error_code'] == code, result
    assert result['remote_settled'] is settled
    assert result['request_count'] == (2 if mode == 'compact-budget' else 3)
    frames = [row['frame'] for row in native_records(tmp_path / 'turn.jsonl')]
    assert len([row for row in frames if row['type'] == 'tool_request']) == 3
    assert not any(row['type'] == 'compaction' for row in native_records(tmp_path / 'turn.pi.jsonl'))


@pytest.mark.parametrize('mode', ['compact-review', 'compact-review-fail', 'compact-review-release'])
def test_review_compaction_has_separate_accounting_and_frozen_proposal(compact_context, tmp_path, monkeypatch, mode):
    context, _ = compact_context
    call_tool = type(context).call_tool

    def with_recent_observations(current, name, arguments, **kwargs):
        result = call_tool(current, name, arguments, **kwargs)
        return {**result, 'recent_observations': 'y' * 90000} if name == 'evaluate_predicate' else result

    monkeypatch.setattr(type(context), 'call_tool', with_recent_observations)

    async def review(proposal):
        assert proposal['type'] == 'turn_complete' and proposal['request_count'] == 4
        if mode == 'compact-review-release':
            return None
        return FinalReview('Host review phase: frozen host result. ' + 'bounded diagnostic context ' * 2200)

    result, _ = operation(compact_context, tmp_path, mode, on_complete=review, reasoning_effort='max')
    assert result['type'] == 'turn_complete' and result['request_count'] == 4
    assert result['host_checked_predicates'] == ['rax <= 0']
    rows = native_records(Path(str(tmp_path / 'turn.pi.jsonl') + '.requests'))
    if mode == 'compact-review-release':
        assert 'session_feedback' not in result and len(rows) == 4
        return
    feedback = result['session_feedback']
    assert feedback['tool_calls'] == 0 and feedback['remote_settled']
    if mode == 'compact-review-fail':
        assert feedback['type'] == 'feedback_failed' and feedback['error_code'] == 'compaction_failed'
        assert feedback['request_count'] == feedback['model_turns'] == 1 and feedback['usage'] is None
    else:
        assert feedback['type'] == 'feedback_complete', feedback
        assert feedback['request_count'] == feedback['model_turns'] == 2
        assert feedback['usage'] == {'scope': 'all_requests', 'input': 392011, 'output': 14, 'totalTokens': 392025}
        assert [row['kind'] for row in rows[4:]] == ['summary', 'review']
        assert feedback['final_text'].startswith('# Session review')


def test_review_skips_compaction_when_nothing_compactable(adapter_context, tmp_path):
    async def review(proposal):
        assert proposal['type'] == 'turn_complete' and proposal['request_count'] == 1
        return FinalReview('Host review phase: frozen host result. ' + 'bounded diagnostic context ' * 2200)

    result, _ = operation(adapter_context, tmp_path, 'compact-review-nothing',
                          on_complete=review, reasoning_effort='max')
    assert result['type'] == 'turn_complete' and result['request_count'] == 1
    feedback = result['session_feedback']
    assert feedback['type'] == 'feedback_complete', feedback
    assert feedback['request_count'] == feedback['model_turns'] == 1
    assert feedback['final_text'].startswith('# Session review')


@pytest.mark.parametrize('mode', ['compact-overflow', 'compact-overflow-fail'])
def test_context_overflow_recovery_is_once_and_accounted(compact_context, tmp_path, mode):
    result, _ = operation(compact_context, tmp_path, mode)
    assert result['request_count'] == 5 and result['remote_settled'], result
    if mode == 'compact-overflow-fail':
        assert result['type'] == 'turn_failed' and result['error_code'] == 'context_limit'
    else:
        assert result['type'] == 'turn_complete' and result['model_turns'] == 5
        assert result['usage'] == {'scope': 'all_requests', 'input': 398044, 'output': 28, 'totalTokens': 398072}
    records = native_records(tmp_path / 'turn.pi.jsonl')
    assert len([row for row in records if row['type'] == 'compaction']) == 1
    assert any(row['type'] == 'context_edit' for row in records)


@pytest.mark.parametrize('mode,code', [('compact-limit-zero', 'context_limit'),
                                      ('compact-limit-small', 'context_limit'),
                                      ('compact-limit-combined', 'context_limit'),
                                      ('compact-limit-output', 'output_limit')])
def test_context_pressure_is_distinct_from_output_cap(adapter_context, tmp_path, mode, code):
    result, _ = operation(adapter_context, tmp_path, mode)
    assert result['type'] == 'turn_failed' and result['error_code'] == code, result
    assert result['remote_settled'] and result['request_count'] == 1


@pytest.mark.parametrize("stream_end", ["eof", "pending"])
def test_pi_custom_tools_and_settled_final_proposal(adapter_context, tmp_path, stream_end):
    result, context = operation(adapter_context, tmp_path, "tools", stream_end=stream_end)
    assert result["type"] == "turn_complete", result
    assert result["remote_settled"] is True
    assert result["request_count"] == 3
    assert result["host_inspected_context"] is True
    assert result["host_checked_predicates"] == ["rax <= 0"]
    assert set(result["active_tools"]) == {"get_patch_context", "get_function_analysis", "list_cases", "get_case", "evaluate_predicate", "test_candidate", "get_candidate_result"}
    assert context.validate_proposal(result["final_text"])["predicate"] == "rax <= 0"
    assert result["usage"] == {"scope": "all_requests", "input": 33, "output": 21, "totalTokens": 54}
    assert not (tmp_path / "turn.errors").exists()


@pytest.mark.parametrize("effort", ["xhigh", "max"])
def test_pi_extended_reasoning_effort_is_not_clamped(adapter_context, tmp_path, effort):
    result, context = operation(adapter_context, tmp_path, "tools",
                                stream_end="pending", reasoning_effort=effort)
    assert result["type"] == "turn_complete", result
    assert result["remote_settled"] is True
    assert result["request_count"] == 3
    assert context.validate_proposal(result["final_text"])["predicate"] == "rax <= 0"
    assert not (tmp_path / "turn.errors").exists()


def test_pi_relocates_only_unambiguous_filters_before_schema_validation(tmp_path):
    from test_case_discovery import context_for
    root = os.environ.get('TAOSC_LLM_PI_SDK_ROOT')
    if not root:
        pytest.skip('set TAOSC_LLM_PI_SDK_ROOT for offline pinned-SDK tests')
    context = context_for(tmp_path, count=2)
    terminal, _ = operation((context, Path(root)), tmp_path, 'misplaced-filter')
    assert terminal['type'] == 'turn_complete' and terminal['request_count'] == 5
    frames = [row['frame'] for row in native_records(tmp_path / 'turn.jsonl')]
    call, = [frame for frame in frames if frame['type'] == 'tool_request']
    response, = [frame['result'] for frame in frames if frame['type'] == 'tool_result']
    assert call['arguments'] == {'context_id': context.context_id, 'domain': 'all', 'filters': {
        'baseline_outcome': 'normal', 'register': {'hit': 'any', 'op': 'ne', 'register': 'rdx', 'value': '2'}}}
    assert response['ok'] and response['search']['matched'] == 2
    assert all(row['registers']['match']['register'] == 'rdx' for row in response['non_crash'])
    messages = [record['message'] for record in native_records(tmp_path / 'turn.pi.jsonl')
                if record.get('type') == 'message']
    original = next(block['arguments'] for message in messages if message['role'] == 'assistant'
                    for block in message['content'] if block['type'] == 'toolCall')
    assert 'register' in original and 'register' not in original['filters']
    assert sum(message.get('isError', False) for message in messages) == 3
    assert terminal['tool_calls'] == 4
    assert [reply['budget']['tool_calls']['used'] for reply in tool_replies(tmp_path)] == [1, 2, 3, 4]


def test_pi_retrieves_high_slot_and_submits_evaluated_expression(tmp_path, monkeypatch):
    from test_context_tools import observation_context
    root = os.environ.get('TAOSC_LLM_PI_SDK_ROOT')
    if not root:
        pytest.skip('set TAOSC_LLM_PI_SDK_ROOT for offline pinned-SDK tests')
    context = observation_context(tmp_path, monkeypatch)
    result, _ = operation((context, Path(root)), tmp_path, 'slots')
    assert result['type'] == 'turn_complete' and result['remote_settled']
    expression = 'valid(o61) && o61 < 0'
    assert result['host_checked_predicates'] == [expression]
    assert context.validate_proposal(result['final_text'])['predicate'] == expression
    case, evaluation, search = [r['frame']['result'] for r in native_records(tmp_path / 'turn.jsonl')
                                if r['direction'] == 'host' and r['frame']['type'] == 'tool_result']
    assert search['ok'] and search['other_crashes'] == [] and search['search']['matched'] == 0
    slots = case['states']['items'][0]['observations']
    assert slots['o61']['value'] == '-9223372036854775808' and slots['o62']['value'] is None
    assert slots['o63']['value'] == '9223372036854775807'  # hidden on a default page
    assert evaluation['ok'] and evaluation['mode'] == 'offline'


def test_pi_continues_after_actual_offline_result_reference(adapter_context, tmp_path):
    result, context = operation(adapter_context, tmp_path, "results")
    assert result["type"] == "turn_complete"
    assert result["request_count"] == 4
    assert result["tool_calls"] == 4
    assert result["remote_settled"] is True
    assert context._results
    assert all(item["verified"] is False for item in context._results.values())

    sidecar = tmp_path / "turn.pi.jsonl"
    assert sidecar.stat().st_mode & 0o777 == 0o600
    records = native_records(sidecar)
    loaded = load_native_session(adapter_context[1], sidecar, export=True)
    assert loaded["header"] == records[0]
    assert loaded["header"]["type"] == "session"
    assert loaded["header"]["version"] == 3
    assert loaded["entries"] == records[1:]
    entries = loaded["entries"]
    assert len({entry["id"] for entry in entries}) == len(entries)
    assert [entry["parentId"] for entry in entries] == [None] + [entry["id"] for entry in entries[:-1]]
    messages = [entry["message"] for entry in entries if entry["type"] == "message"]
    assert [message["role"] for message in messages] == [
        "system", "user", "assistant", "toolResult", "assistant", "toolResult",
        "assistant", "toolResult", "assistant"]
    assert json.dumps(context.system_prompt(), ensure_ascii=False)[1:-1] in json.dumps(messages[0], ensure_ascii=False)
    assert {tool["name"] for tool in messages[0]["toolsAdded"]} == {
        tool["name"] for tool in context.tool_definitions()}
    for index, message in enumerate((messages[2], messages[4]), start=1):
        assert {"type": "text", "text": f"Intermediate explanation {index}"} in message["content"]
        assert any(block["type"] == "thinking" and block["thinking"] == f"Intermediate reasoning {index}"
                   for block in message["content"])
    calls = [block for message in messages if message["role"] == "assistant"
             for block in message["content"] if block["type"] == "toolCall"]
    replies = [message for message in messages if message["role"] == "toolResult"]
    assert [call["name"] for call in calls] == ["get_patch_context", "evaluate_predicate", "get_candidate_result"]
    assert [reply["toolCallId"] for reply in replies] == [call["id"] for call in calls]
    assert all(call["arguments"]["context_id"] == context.context_id for call in calls)
    host_results = [record["frame"]["result"] for record in native_records(tmp_path / "turn.jsonl")
                    if record["direction"] == "host" and record["frame"]["type"] == "tool_result"]
    model_results = [json.loads(reply["content"][0]["text"]) for reply in replies]
    assert [reply.pop('budget')['tool_calls']['used'] for reply in model_results] == [1, 3, 4]
    automatic = model_results[1].pop('automatic_host_evaluation')
    assert automatic['tool'] == 'test_candidate' and 'not offline inference' in automatic['label']
    assert automatic['result'] == host_results[2]
    assert automatic['host_result_id'] == host_results[2]['result_id'] != model_results[1]['result_id']
    assert 'automatic_host_evaluation.result.result_id' in automatic['usage_note']
    assert model_results == [host_results[0], host_results[1], host_results[3]]
    assert {reply["result_id"] for reply in host_results if "result_id" in reply} == set(context._results)
    private_ids = [key.removeprefix("r:") for key in context._references if key.startswith("r:")]
    assert all(result_id not in json.dumps(replies) for result_id in private_ids)
    assert messages[-1]["content"] == [{"type": "text", "text": result["final_text"]}]
    for message in messages:
        if message["role"] == "assistant":
            assert message["usage"]["input"] == 11
            assert message["usage"]["output"] == 7
    # The SDK reader/exporter must not rewrite the original capture.
    assert native_records(sidecar) == records


@pytest.mark.parametrize('mode', ['rate-long', 'rate-no-budget'])
def test_rate_limit_delay_never_exceeds_remaining_provider_window(adapter_context, tmp_path, mode):
    result, _ = operation(adapter_context, tmp_path, mode)
    assert result['error_code'] == 'provider_rate_limited'
    assert result['request_count'] == 1 and result['remote_settled']
    assert result['retry_after_seconds'] == (31 if mode == 'rate-long' else 30)


def test_rate_limit_delay_respects_remaining_host_operation(adapter_context, tmp_path):
    import time
    from taosc_llm import bridge
    context, root = adapter_context
    command, provider = offline_adapter(root, tmp_path, 'rate-no-budget', timeout_seconds=60)
    token = bridge._SYNTHESIS_DEADLINE.set(time.monotonic() + 10)
    try:
        result = asyncio.run(run_adapter(context, provider, command, 'offline', tmp_path / 'turn.jsonl'))
    finally:
        bridge._SYNTHESIS_DEADLINE.reset(token)
    assert result['error_code'] == 'provider_rate_limited'
    assert result['request_count'] == 1 and result['remote_settled']


def test_rate_limit_wait_cancellation_does_not_start_another_request(adapter_context, tmp_path):
    result, _ = operation(adapter_context, tmp_path, 'rate-cancel')
    assert result['error_code'] == 'cancelled'
    assert result['request_count'] == 1 and result['remote_settled']


def test_settled_rate_limit_can_recover_in_the_same_operation(adapter_context, tmp_path):
    result, _ = operation(adapter_context, tmp_path, 'rate-recover')
    assert result['type'] == 'turn_complete' and result['remote_settled']
    assert result['request_count'] == 3
    assert result['model_turns'] == 2


@pytest.mark.parametrize("mode,status,code", [
    ("rate",429,"provider_rate_limited"),
    ("auth",401,"provider_authentication_failed"),
    ("redirect",302,"provider_redirect_rejected"),
])
def test_pi_http_failures_keep_private_bodies_and_safe_terminal(adapter_context, tmp_path, mode, status, code):
    result, _ = operation(adapter_context, tmp_path, mode)
    assert result["type"] == "turn_failed"
    assert result["http_status"] == status
    assert result["error_code"] == code
    assert result["request_count"] == (3 if mode == 'rate' else 1)
    assert result["remote_settled"] is True
    if mode == "rate":
        assert result["retry_after_seconds"] == 0
    sidecar = tmp_path / "turn.pi.jsonl"
    expected = {
        "rate": b'{"error":{"message":"offline-secret-for-transport"}}',
        "auth": b'{"error":{"message":"private-provider-body offline-secret-for-transport","detail":"private-response-detail"}}',
        "redirect": b'private redirect body offline-secret-for-transport',
    }[mode]
    events = assert_error_body(tmp_path / "turn.errors", expected, status=status,
                               request_count=3 if mode == 'rate' else 1)
    if mode == 'rate':
        for index in (2, 3):
            assert_error_body(tmp_path / 'turn.errors', expected, status=status,
                              request_index=index, request_count=3)
    response = next(event for event in events if event["type"] == "http_response")
    assert response["url"] == "https://example.invalid/v1/chat/completions"
    if mode == "rate":
        assert ["retry-after", "0"] in response["headers"]
    if mode == "redirect":
        assert ["location", "https://example.invalid/elsewhere"] in response["headers"]
    loaded = load_native_session(adapter_context[1], sidecar)
    assert any(message["role"] == "user" for message in loaded["messages"])
    if mode in ("auth", "rate"):
        errors = [entry["message"]["errorMessage"] for entry in loaded["entries"]
                  if entry["type"] == "message" and entry["message"].get("errorMessage")]
        assert len(errors) == 1
        assert "offline-secret-for-transport" in errors[0]
        assert errors[0] != "provider_error"
        if mode == "auth":
            assert "private-provider-body" in errors[0]
            assert "private-response-detail" in (tmp_path / "turn.errors" / "request-1.body").read_text()


@pytest.mark.parametrize("mode", ["checkpoint", "failure-prefix"])
def test_native_completed_prefix_survives_cancel_or_provider_failure(adapter_context, tmp_path, mode):
    result, _ = operation(adapter_context, tmp_path, mode)
    assert result["type"] == "turn_failed"
    assert result["request_count"] == 2
    sidecar = tmp_path / "turn.pi.jsonl"
    if mode == "checkpoint":
        initial = sidecar.with_suffix(".jsonl.initial")
        live = sidecar.with_suffix(".jsonl.live")
        initial_messages = [entry["message"] for entry in native_records(initial)
                            if entry["type"] == "message"]
        assert [message["role"] for message in initial_messages] == ["system", "user"]
        live_messages = [entry["message"] for entry in native_records(live)
                         if entry["type"] == "message"]
        assert [message["role"] for message in live_messages] == ["system", "user", "assistant", "toolResult"]
        assert sidecar.read_bytes().startswith(live.read_bytes())
        assert live.read_bytes().startswith(initial.read_bytes())
        assert result["remote_settled"] is False
    else:
        assert result["error_code"] == "provider_authentication_failed"
        assert result["remote_settled"] is True
    loaded = load_native_session(adapter_context[1], sidecar, export=True)
    messages = [entry["message"] for entry in loaded["entries"] if entry["type"] == "message"]
    completed = next(message for message in messages if message["role"] == "assistant")
    assert {"type": "text", "text": "Intermediate explanation 1"} in completed["content"]
    reply = next(message for message in messages if message["role"] == "toolResult")
    call = next(block for block in completed["content"] if block["type"] == "toolCall")
    assert reply["toolCallId"] == call["id"]
    assert sidecar.stat().st_mode & 0o777 == 0o600
    if mode == "failure-prefix":
        errors = [message["errorMessage"] for message in messages if message.get("errorMessage")]
        assert len(errors) == 1
        assert "private-provider-body offline-secret-for-transport" in errors[0]
        assert_error_body(tmp_path / "turn.errors",
                          b'{"error":{"message":"private-provider-body offline-secret-for-transport","detail":"private-response-detail"}}',
                          status=401, request_index=2)


@pytest.mark.parametrize("mode,status,expected", [
    ("context-limit", 400, b'{"error":{"code":"context_length_exceeded","message":"maximum context length exceeded: private context detail offline-secret-for-transport"}}'),
    ("binary", 502, bytes([0, 255, 128, 13, 10, 65, 0])),
    ("large", 503, b'private-large-body offline-secret-for-transport\n' + b'x' * (4 * 1024 * 1024 + 137)),
])
def test_private_http_payloads_are_byte_complete(adapter_context, tmp_path, mode, status, expected):
    result, _ = operation(adapter_context, tmp_path, mode)
    assert result["type"] == "turn_failed"
    assert result["http_status"] == status
    assert result["request_count"] == 1
    assert result["remote_settled"] is True
    assert_error_body(tmp_path / "turn.errors", expected, status=status)
    if mode == "context-limit":
        loaded = load_native_session(adapter_context[1], tmp_path / "turn.pi.jsonl")
        errors = [entry["message"]["errorMessage"] for entry in loaded["entries"]
                  if entry["type"] == "message" and entry["message"].get("errorMessage")]
        assert len(errors) == 1
        assert "maximum context length exceeded" in errors[0]
        assert "offline-secret-for-transport" in errors[0]


@pytest.mark.parametrize("mode", ["partial", "network"])
def test_private_transport_errors_retain_stack_and_cause(adapter_context, tmp_path, mode):
    result, _ = operation(adapter_context, tmp_path, mode)
    assert result["type"] == "turn_failed"
    assert result["request_count"] == 1
    assert result["remote_settled"] is False
    directory = tmp_path / "turn.errors"
    if mode == "partial":
        events = assert_error_body(directory, b'partial-body offline-secret-for-transport\n',
                                   status=502, complete=False)
        details = ("private interrupted transfer", "private stream cause")
    else:
        assert directory.stat().st_mode & 0o777 == 0o700
        assert (directory / "events.jsonl").stat().st_mode & 0o777 == 0o600
        events = native_records(directory / "events.jsonl")
        assert not list(directory.glob("request-*.body"))
        details = ("private network detail offline-secret-for-transport", "private socket cause")
    errors = [event for event in events if event["type"] == "transport_error"]
    assert len(errors) == 1
    assert errors[0]["request_index"] == 1
    assert all(detail in errors[0]["error"] for detail in details)
    assert "at " in errors[0]["error"]


def test_failed_stream_cancellation_remains_unsettled(adapter_context, tmp_path):
    result, _ = operation(adapter_context, tmp_path, "abstain", stream_end="cancel-error")
    assert result["type"] == "turn_failed"
    assert result["remote_settled"] is False
    assert result["request_count"] == 1
    events = native_records(tmp_path / "turn.errors" / "events.jsonl")
    errors = [event for event in events if event["type"] == "transport_error"]
    assert len(errors) == 1
    assert "private cancellation failure" in errors[0]["error"]
    assert "private cancellation cause" in errors[0]["error"]


def test_partial_http_body_survives_cancellation(adapter_context, tmp_path):
    result, _ = operation(adapter_context, tmp_path, "partial-cancel")
    assert result["type"] == "turn_failed"
    assert result["request_count"] == 1
    assert result["remote_settled"] is False
    assert_error_body(tmp_path / "turn.errors", b'cancelled-body offline-secret-for-transport\n',
                      status=502, complete=False)


def test_failed_diagnostic_write_is_terminal_and_observable(adapter_context, tmp_path):
    result, _ = operation(adapter_context, tmp_path, "write-failure")
    assert result["type"] == "turn_failed"
    assert result["error_code"] == "diagnostic_persistence_error"
    assert result["request_count"] == 1
    directory = tmp_path / "turn.errors"
    assert directory.stat().st_mode & 0o777 == 0o700
    assert (directory / "request-1.body").read_bytes() == b""
    events = native_records(directory / "events.jsonl")
    assert any(event["type"] == "http_response" for event in events)
    assert not any(event["type"] == "http_body_end" and event["complete"] for event in events)


@pytest.mark.parametrize("symlink", [False, True])
def test_error_directory_is_exclusive_and_never_clobbered(adapter_context, tmp_path, symlink):
    directory = tmp_path / "turn.errors"
    target = tmp_path / "prior-errors" if symlink else directory
    target.mkdir()
    original = b'private prior diagnostic: must not be changed\n'
    (target / "events.jsonl").write_bytes(original)
    (target / "request-1.body").write_bytes(original)
    if symlink:
        directory.symlink_to(target, target_is_directory=True)
    result, _ = operation(adapter_context, tmp_path, "auth")
    assert result["type"] == "turn_failed"
    assert result["error_code"] == "diagnostic_persistence_error"
    assert result["request_count"] == 1
    assert directory.is_symlink() is symlink
    assert {path.name: path.read_bytes() for path in target.iterdir()} == {
        "events.jsonl": original, "request-1.body": original}


@pytest.mark.parametrize("symlink", [False, True])
def test_native_destination_is_exclusive_and_never_clobbered(adapter_context, tmp_path, symlink):
    sidecar = tmp_path / "turn.pi.jsonl"
    original = b"private prior run: must not be changed\n"
    if symlink:
        target = tmp_path / "prior-session.jsonl"
        target.write_bytes(original)
        sidecar.symlink_to(target)
    else:
        sidecar.write_bytes(original)
    result, _ = operation(adapter_context, tmp_path, "abstain")
    assert result["type"] == "turn_failed"
    assert result["error_code"] == "session_persistence_error"
    assert result["request_count"] == 0
    assert sidecar.read_bytes() == original
    assert sidecar.is_symlink() is symlink


def test_native_attempts_have_distinct_sessions_and_preserve_prior_capture(adapter_context, tmp_path):
    first = tmp_path / "turn-1.jsonl"
    second = tmp_path / "turn-2.jsonl"
    failed, _ = operation(adapter_context, tmp_path, "auth", journal=first)
    original_journal = first.read_bytes()
    original_native = first.with_suffix(".pi.jsonl").read_bytes()
    original_errors = {path.name: path.read_bytes() for path in first.with_suffix(".errors").iterdir()}
    third = tmp_path / "turn-3.jsonl"
    failed_again, _ = operation(adapter_context, tmp_path, "auth", journal=third)
    assert failed_again["type"] == "turn_failed"
    assert first.with_suffix(".errors") != third.with_suffix(".errors")
    assert {path.name: path.read_bytes() for path in first.with_suffix(".errors").iterdir()} == original_errors
    assert {path.name: path.read_bytes() for path in third.with_suffix(".errors").iterdir()} == original_errors
    completed, _ = operation(adapter_context, tmp_path, "abstain", journal=second)
    assert not second.with_suffix(".errors").exists()
    assert failed["type"] == "turn_failed"
    assert completed["type"] == "turn_complete"
    assert first.read_bytes() == original_journal
    assert first.with_suffix(".pi.jsonl").read_bytes() == original_native
    sessions = [load_native_session(adapter_context[1], journal.with_suffix(".pi.jsonl"))
                for journal in (first, second)]
    assert sessions[0]["header"]["id"] != sessions[1]["header"]["id"]
    assert all(session["header"]["type"] == "session" for session in sessions)
    assert all(journal.with_suffix(".pi.jsonl").stat().st_mode & 0o777 == 0o600
               for journal in (first, second))


@pytest.mark.parametrize("held_lock", [False, True])
def test_synthesis_processes_ignore_legacy_global_state(adapter_context, tmp_path, held_lock):
    import fcntl
    import subprocess
    import sys
    from taosc_llm import synthesis

    context, root = adapter_context
    home = tmp_path / "fake-home"
    quota = home / ".local" / "state" / "taosc-llm" / "quota"
    quota.mkdir(mode=0o700, parents=True)
    ledger = quota / "reservations.json"
    ledger.write_text(json.dumps({"schema_version": 1, "reservations": {
        "legacy-uncertain": "uncertain", "legacy-quarantined": "quarantined"}}))
    ledger.chmod(0o600)
    lock = quota / "owner.lock"
    lock.write_bytes(b"legacy-lock-untouched")
    lock.chmod(0o600)
    before = {path.name: path.read_bytes() for path in quota.iterdir()}
    rendezvous = tmp_path / "overlapping-fetches"
    rendezvous.mkdir()
    preload = tmp_path / "concurrent-provider.mjs"
    # Neither process can finish its one fake fetch until both have entered it.
    # A shared cross-process admission lock would fail this barrier.
    barrier = r'''
  const fs = await import('node:fs');
  const directory = __RENDEZVOUS__;
  fs.writeFileSync(directory + '/' + process.pid, 'entered');
  const deadline = Date.now() + 10000;
  while (fs.readdirSync(directory).length < 2) {
    if (Date.now() > deadline) throw Error('synthesis processes did not overlap');
    await new Promise(resolve => setTimeout(resolve, 10));
  }
'''.replace("__RENDEZVOUS__", json.dumps(str(rendezvous)))
    preload.write_text(provider_script("abstain", stream_end="pending")
                       .replace("  count++;", "  count++;" + barrier))
    provider_file = tmp_path / "offline-provider.conf"
    provider_file.write_text('TAOSC_LLM_PROFILE=openai-compatible\n'
                             'OPENAI_API_KEY=offline-secret-for-transport\n'
                             'OPENAI_BASE_URL=https://example.invalid/v1\n'
                             'OPENAI_MODEL=offline-exact-model\n'
                             'TAOSC_LLM_TIMEOUT_SECONDS=30\n')
    code = r'''import json, os, pwd, sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
sys.path.insert(0, sys.argv[1])
from taosc_llm import synthesis
home, dataset, provider, root, preload, output = map(Path, sys.argv[2:])
os.environ['HOME'] = str(home)
original = synthesis.adapter_command
def offline_command(root):
    command = original(root)
    command[1:1] = ['--import', str(preload)]
    return command
# The removed quota implementation used passwd, not HOME. Redirect both so a
# regression cannot accidentally consult or mutate the actual account state.
with patch.object(pwd, 'getpwuid', return_value=SimpleNamespace(pw_dir=str(home))), \
     patch.object(synthesis, 'adapter_command', offline_command):
    result = synthesis.generate_with_pi(dataset, provider, sdk_root=root,
                                        output=output, max_rounds=1)
print(json.dumps(result))
'''
    processes = []
    with lock.open("rb") as held:
        if held_lock:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            for index in range(2):
                processes.append(subprocess.Popen(
                    [sys.executable, "-I", "-c", code,
                     str(Path(synthesis.__file__).resolve().parent.parent), str(home),
                     str(tmp_path / "dataset"), str(provider_file), str(root), str(preload),
                     str(tmp_path / f"independent-run-{index}")],
                    cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
            results = []
            for process in processes:
                stdout, stderr = process.communicate(timeout=60)
                assert process.returncode == 0, stderr
                results.append(json.loads(stdout))
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill()
                process.wait()
    assert len(list(rendezvous.iterdir())) == 2
    assert len({result["run_id"] for result in results}) == 2
    for index, result in enumerate(results):
        assert Path(result["run_directory"]) == tmp_path / f"independent-run-{index}"
        assert result["status"] == "abstained"
        assert result["verified"] is False
        assert result["binradar_verification"] == "not_run"
        assert len(result["attempts"]) == 1
        assert result["attempts"][0]["request_count"] == 1
        assert result["attempts"][0]["remote_settled"] is True
        record = Path(result["run_directory"]) / "run.json"
        assert json.loads(record.read_text())["status"] == "abstained"
        journal = record.parent / "trials" / "1" / "turn-1.jsonl"
        assert "offline-secret-for-transport" not in journal.read_text()
        assert not journal.with_suffix(".errors").exists()
    assert {path.name: path.read_bytes() for path in quota.iterdir()} == before


@pytest.mark.parametrize("mode,stream_end", [("truncated", "eof"), ("cancel", "pending"),
                                           ("missing-finish", "pending")])
def test_pi_unfinished_transport_remains_unsettled(adapter_context, tmp_path, mode, stream_end):
    result, _ = operation(adapter_context, tmp_path, mode, stream_end=stream_end)
    assert result["type"] == "turn_failed"
    assert result["request_count"] == 1
    assert result["remote_settled"] is False


@pytest.mark.parametrize("max_tokens", [1024, 16384, 65536])
def test_feedback_uses_original_session_and_separate_accounting(adapter_context, tmp_path, max_tokens):
    callbacks = []

    async def host_outcome(proposal):
        callbacks.append(proposal["final_text"])
        records = native_records(tmp_path / "turn.pi.jsonl")
        assert any("Offline transport fixture only." in json.dumps(record) for record in records)
        return FinalReview('Host review phase: final host result {"status":"unavailable"}. Return Markdown, no tools.')

    result, _ = operation(adapter_context, tmp_path, "tools", on_complete=host_outcome, max_tokens=max_tokens)
    frames = [record["frame"] for record in native_records(tmp_path / "turn.jsonl")]
    assert next(frame for frame in frames if frame["type"] == "start_turn")["provider"]["max_tokens"] == max_tokens
    assert next(frame for frame in frames if frame["type"] == "host_outcome")["review_max_tokens"] == min(max_tokens, 32768)
    assert result["provider_metadata"]["max_tokens"] == max_tokens
    assert len(callbacks) == 1
    assert result["type"] == "turn_complete" and result["request_count"] == 3
    assert result["usage"]["totalTokens"] == 54
    review = result["session_feedback"]
    assert review["type"] == "feedback_complete" and review["request_count"] == 1
    assert review["usage"]["totalTokens"] == 18 and review["tool_calls"] == 0
    assert review["final_text"].startswith("# Session review")
    records = native_records(tmp_path / "turn.pi.jsonl")
    serialized = json.dumps(records)
    assert "Host review phase:" in serialized and "# Session review" in serialized
    assert "Synthesis phase:" in serialized and "max_tool_calls" in serialized
    assert "get_patch_context" in serialized and "evaluate_predicate" in serialized
    assert len([record for record in records if record["type"] == "session"]) == 1


@pytest.mark.parametrize('max_tokens,effort', [(65536, 'max'), (16384, 'max'), (32768, 'minimal')])
def test_review_reasoning_budget_and_exhaustion_preserve_synthesis(adapter_context, tmp_path, max_tokens, effort):
    async def finish(proposal):
        return FinalReview('Host review phase: final result is frozen. At most 250 words and four bullets; no tools.')

    result, _ = operation(adapter_context, tmp_path, 'feedback-long-reasoning', on_complete=finish,
                          max_tokens=max_tokens, reasoning_effort=effort)
    assert result['type'] == 'turn_complete' and result['request_count'] == 3
    assert result['usage']['totalTokens'] == 54
    assert result['provider_metadata']['reasoning_effort'] == effort
    review = result['session_feedback']
    assert review['tool_calls'] == 0 and review['request_count'] == 1 and review['remote_settled']
    if max_tokens == 16384:
        assert review['type'] == 'feedback_failed' and review['error_code'] == 'feedback_output_limit'
        assert review['usage']['output'] == 16384 and 'final_text' not in review
    else:
        assert review['type'] == 'feedback_complete' and review['usage']['output'] == 18000
        assert review['final_text'].startswith('# Session review')
        assert 'Private review reasoning.' not in review['final_text']
    assert 'Private review reasoning.' in json.dumps(native_records(tmp_path / 'turn.pi.jsonl'))


def test_nonfinal_round_releases_original_session_without_review(adapter_context, tmp_path):
    async def release(proposal):
        assert proposal["type"] == "turn_complete"
        return None

    result, _ = operation(adapter_context, tmp_path, "tools", on_complete=release)
    assert result["type"] == "turn_complete" and result["request_count"] == 3
    assert "session_feedback" not in result
    frames = [entry["frame"] for entry in native_records(tmp_path / "turn.jsonl")]
    assert frames[-1]["type"] == "feedback_complete" and frames[-1]["request_count"] == 0
    outcome = next(frame for frame in frames if frame["type"] == "host_outcome")
    assert outcome["review_prompt"] is None and outcome["review_max_tokens"] is None
    assert "Host review phase:" not in (tmp_path / "turn.pi.jsonl").read_text()


@pytest.mark.parametrize("mode,code", [("release-cleanup", "session_persistence_error"),
                                       ("release-invalid", "feedback_transport_error"),
                                       ("release-transport", "feedback_transport_error")])
@pytest.mark.parametrize("final", [False, True])
def test_synthesis_null_review_release_failure(adapter_context, tmp_path, monkeypatch, mode, code, final):
    from taosc_llm import synthesis

    context, root = adapter_context
    command, provider = offline_adapter(root, tmp_path, mode + ("-final" if final else ""))
    monkeypatch.setattr(synthesis, "adapter_command", lambda _: command)
    record_path = context.run_dir / "run.json"

    def fail_preparation(*args):
        # Preparation starts only after the host decision and synthesis accounting
        # are durable, and still releases that session with a null prompt.
        frozen = json.loads(record_path.read_text())
        assert final and frozen["status"] == "abstained"
        assert len(frozen["attempts"]) == 1 and frozen["attempts"][0]["request_count"] == 1
        raise ValueError("offline review preparation failure")

    monkeypatch.setattr(synthesis, "_review_prompt", fail_preparation)
    operation = synthesis.synthesize_context(context, provider, max_rounds=2, session_feedback=True)
    if final:
        result = asyncio.run(operation)
        assert result["status"] == "abstained"
        assert result["session_feedback"]["type"] == "feedback_failed"
        assert result["session_feedback"]["error_code"] == code
        assert json.loads(record_path.read_text()) == result
    else:
        with pytest.raises(AdapterError):
            asyncio.run(operation)
        result = json.loads(record_path.read_text())
        assert result["status"] == "infrastructure_error"
        assert result["rounds"][0]["status"] == "parse_rejected"
        assert "session_feedback" not in result
    attempt, = result["attempts"]
    assert attempt["type"] == "turn_complete" and attempt["remote_settled"] is True
    assert attempt["request_count"] == 1 and attempt["usage"]["totalTokens"] == 18
    assert "final_text" not in attempt and "session_feedback" not in attempt
    assert not (context.run_dir / "trials" / "2").exists()
    assert not (context.run_dir / "session-feedback.md").exists()
    frames = [entry["frame"] for entry in native_records(context.run_dir / "trials" / "1" / "turn-1.jsonl")]
    outcome = next(frame for frame in frames if frame["type"] == "host_outcome")
    assert outcome["review_prompt"] is None and outcome["review_max_tokens"] is None
    # A rejected release can be followed by the host's cancel/drain frame.
    replies = [frame for frame in frames if frame["type"].startswith("feedback_")]
    if mode == "release-transport":
        assert replies == []
    else:
        reply, = replies
        if mode == "release-cleanup":
            assert reply["type"] == "feedback_failed" and reply["error_code"] == code
        else:
            assert reply["type"] == "feedback_complete" and reply["request_count"] == 1


@pytest.mark.parametrize("mode", ["feedback-auth", "feedback-cancel", "feedback-tool"])
def test_feedback_failure_never_overwrites_proposal(adapter_context, tmp_path, mode):
    async def review(proposal):
        return FinalReview('Host review phase: final host result {"status":"not_rejected"}. No tools.')

    result, _ = operation(adapter_context, tmp_path, mode, on_complete=review)
    assert result["type"] == "turn_complete" and result["request_count"] == 3
    assert result["host_checked_predicates"] == ["rax <= 0"]
    assert result["session_feedback"]["type"] == "feedback_failed"
    frames = [entry["frame"] for entry in native_records(tmp_path / "turn.jsonl")]
    assert len([frame for frame in frames if frame["type"] == "tool_request"]) == 3


def test_feedback_deadline_is_fresh_after_host_work(adapter_context, tmp_path):
    async def review(proposal):
        return FinalReview('Host review phase: host outcome unavailable. Markdown only.')

    result, _ = operation(adapter_context, tmp_path, "feedback-deadline", on_complete=review)
    assert result["type"] == "turn_complete" and result["request_count"] == 3
    assert result["session_feedback"]["type"] == "feedback_failed"
    assert result["session_feedback"]["error_code"] == "timeout"
    assert result["session_feedback"]["request_count"] == 1


def test_host_cancellation_during_review_preserves_settled_proposal(adapter_context, tmp_path):
    async def review(proposal):
        task = asyncio.current_task()
        asyncio.get_running_loop().call_later(0.1, task.cancel)
        return FinalReview('Host review phase: host outcome not_rejected. Markdown only.')

    result, _ = operation(adapter_context, tmp_path, "feedback-timeout", on_complete=review)
    assert result["type"] == "turn_complete" and result["request_count"] == 3
    assert result["session_feedback"]["type"] == "feedback_failed"
    assert result["session_feedback"]["error_code"] == "cancelled"
    frames = [entry["frame"] for entry in native_records(tmp_path / "turn.jsonl")]
    assert any(frame["type"] == "cancel" for frame in frames)
    assert frames[-1]["type"] == "feedback_failed"


def test_callback_failure_cancels_and_disposes_live_session(adapter_context, tmp_path):
    async def failed_host(proposal):
        raise RuntimeError("offline host outcome failure")

    with pytest.raises(RuntimeError, match="offline host outcome failure"):
        operation(adapter_context, tmp_path, "tools", on_complete=failed_host)
    frames = [entry["frame"] for entry in native_records(tmp_path / "turn.jsonl")]
    assert any(frame["type"] == "cancel" for frame in frames)
    assert frames[-1]["type"] == "turn_failed" and frames[-1]["error_code"] == "cancelled"
    assert frames[-1]["remote_settled"] is True


@pytest.mark.parametrize("mode", ["budget-success", "budget-stall", "budget-node", "budget-python"])
def test_test_candidate_pauses_only_provider_clock(adapter_context, tmp_path, monkeypatch, mode):
    from types import SimpleNamespace
    from taosc_llm import bridge, presentation

    monkeypatch.setattr(bridge, 'DEFAULT_SYNTHESIS_TIMEOUT', 100 if mode == 'budget-stall' else 90)

    # Use the real captured-only function dataset and expire during result
    # rendering, after evaluation but before publication. The Node-only expiry
    # covers its own cumulative watchdog even when Python finishes in time.
    now = 0
    calls = 0
    monkeypatch.setattr(bridge, "time", SimpleNamespace(monotonic=lambda: now))
    render = presentation.feedback

    def spend_host_budget(*args, **kwargs):
        nonlocal now, calls
        calls += 1
        result = render(*args, **kwargs)
        if mode == "budget-node":
            now += 30
        elif mode == "budget-python":
            now += 40 if calls == 1 else 60
        else:
            now += 60
        return result

    monkeypatch.setattr(presentation, "feedback", spend_host_budget)
    result, context = operation(adapter_context, tmp_path, mode)
    frames = [row["frame"] for row in native_records(tmp_path / "turn.jsonl")]
    replies = [frame["result"] for frame in frames if frame["type"] == "tool_result"]
    if mode in ("budget-node", "budget-python"):
        assert result["type"] == "turn_failed" and result["error_code"] == "host_evaluation_timeout"
        assert result["remote_settled"] and result["request_count"] == 2
        assert replies[0]["ok"] and replies[0]["predicate"] == "rax < 0"
        if mode == "budget-python":
            assert len(replies) == 1 and list(context._results) == [replies[0]["result_id"]]
            assert result["host_checked_predicates"] == ["rax < 0"]
            assert frames[-2]["type"] == "host_evaluation_timeout"
    else:
        assert result["request_count"] == 3 and result["host_checked_predicates"] == ["rax <= 0"]
        assert replies[-1]["ok"] and replies[-1]["result_id"] in context._results
        if mode == "budget-stall":
            assert result["type"] == "turn_failed" and result["error_code"] == "timeout"
            assert not result["remote_settled"]
        else:
            assert result["type"] == "turn_complete" and result["remote_settled"]
            assert context.validate_proposal(result["final_text"])["predicate"] == "rax <= 0"


@pytest.mark.parametrize('mode,limit,elapsed', [('budget-low', 180 * 60, 102 * 60), ('budget-soft', 100, 92)])
def test_pi_budget_refusal_finishes_cli(adapter_context, tmp_path, monkeypatch, capfd, mode, limit, elapsed):
    from types import SimpleNamespace
    from taosc_llm import bridge, cli, evaluation, synthesis
    from test_replay_bridge import rewrite_cases

    context, root = adapter_context
    cases = context.dataset.cases()
    for case in cases:
        case['observation'] = {'outcome': 'normal'}
        case['capture'].update(outcome={'outcome': 'normal'}, same_crash=False)
    dataset = rewrite_cases(context.dataset, cases)
    output = tmp_path / 'result'
    command, provider = offline_adapter(root, tmp_path, mode)
    monkeypatch.setattr(synthesis, 'adapter_command', lambda _: command)
    config = tmp_path / 'provider.env'
    config.write_text(f'OPENAI_API_KEY={provider.api_key}\nOPENAI_BASE_URL={provider.base_url}\n'
                      f'OPENAI_MODEL={provider.model}\nTAOSC_LLM_PROFILE=openai-compatible\n'
                      f'TAOSC_LLM_TIMEOUT_SECONDS={provider.timeout_seconds}\n')

    # Advance both Python clocks inside the real case loop, once. The SDK
    # transport advances Node's clock by the same amount on the first reply.
    now = 0
    clock = SimpleNamespace(monotonic=lambda: now)
    monkeypatch.setattr(bridge, 'time', clock)
    monkeypatch.setattr(synthesis, 'time', clock)
    case_result = evaluation._case_result

    def timed_case(dataset, case, candidate, *args, **kwargs):
        nonlocal now
        result = case_result(dataset, case, candidate, *args, **kwargs)
        if candidate is not None and not now:
            now = elapsed
        return result

    monkeypatch.setattr(evaluation, '_case_result', timed_case)
    code = cli.main(['--dataset', str(dataset.root), '--output', str(output), '--provider-env', str(config),
                     '--pi-sdk-root', str(root), '--max-rounds', '1', '--timeout', str(limit), '--session-feedback'])
    captured = capfd.readouterr()
    assert code == 0, captured.err
    result = json.loads(captured.out)
    assert result == json.loads((output / 'run.json').read_text())
    assert result['verified'] is False and result['binradar_verification'] == 'not_run'
    assert result['session_feedback']['type'] == 'feedback_complete'
    attempt, = result['attempts']
    assert attempt['type'] == 'turn_complete' and attempt['remote_settled']
    trial = output / 'trials' / '1'
    frames = [row['frame'] for row in native_records(trial / 'turn-1.jsonl')]
    assert [f['tool'] for f in frames if f['type'] == 'tool_request'] == ['test_candidate']
    first, refused = tool_replies(trial, 'turn-1.pi.jsonl')
    assert 'nudge' in first['budget']
    assert refused['ok'] is False and refused['error']['code'] == 'host_evaluation_budget_low'
    assert 'result_id' not in refused
    for reply in (first, refused):
        assert reply['budget']['synthesis_seconds'] == {'limit': limit, 'used': elapsed, 'remaining': limit - elapsed}
    if mode == 'budget-low':
        assert first['ok'] and first['result_id']
        assert attempt['host_checked_predicates'] == ['rax > 0']
        assert result['checkpoint']['predicate'] == first['predicate']
        assert result['publication_status'] == 'published' and result['selected_round'] == 1
        assert result['candidate']['predicate'] == result['evaluation']['predicate'] == first['predicate']
        assert json.loads((output / 'candidate.json').read_text()) == result['candidate']
    else:
        assert first['ok'] is False and first['error']['code'] == 'host_evaluation_budget_exhausted'
        assert 'result_id' not in first and attempt['host_checked_predicates'] == []
        assert result['status'] == result['termination'] == 'abstained'
        assert not {'checkpoint', 'candidate', 'evaluation'} & result.keys()
        assert not (output / 'checkpoint.json').exists() and not (output / 'candidate.json').exists()


def test_provider_deadline_does_not_admit_or_mark_expired_evaluation(adapter_context, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from taosc_llm import bridge

    clock = {"now": 0.0}
    monkeypatch.setattr(bridge, "time", SimpleNamespace(monotonic=lambda: clock["now"]))
    context, _ = adapter_context
    original = type(context).call_tool

    def expire(current, name, arguments, *, operation_check=None):
        if name == "evaluate_predicate":
            clock["now"] = 31.0
        return original(current, name, arguments, operation_check=operation_check)

    monkeypatch.setattr(type(context), "call_tool", expire)
    result, _ = operation(adapter_context, tmp_path, "tools", timeout_seconds=30)
    assert result["host_checked_predicates"] == []
    assert context._results == {}


@pytest.mark.parametrize("mode,tool", [("tools", "evaluate_predicate"), ("budget-success", "test_candidate")])
def test_host_cancellation_stops_tool_work_before_adapter_disposal(adapter_context, tmp_path, monkeypatch, mode, tool):
    from threading import Event

    context, root = adapter_context
    entered, stopped, release = Event(), Event(), Event()
    original = type(context).call_tool

    def host_work(current, name, arguments, *, operation_check=None):
        if name != tool:
            return original(current, name, arguments, operation_check=operation_check)
        entered.set()
        try:
            while not release.wait(0.01):
                operation_check()
        except TimeoutError:
            stopped.set()
            return {"context_id": current.context_id, "ok": False,
                    "error": {"code": "backend_error", "message": "stopped"}}
        raise AssertionError("host work was released without observing cancellation")

    monkeypatch.setattr(type(context), "call_tool", host_work)
    journal = tmp_path / "turn.jsonl"
    command, provider = offline_adapter(root, tmp_path, mode, api_key="offline-secret",
                                        session_path=journal.with_suffix(".pi.jsonl"))

    async def cancel_active_tool():
        task = asyncio.create_task(run_adapter(context, provider, command, "offline", journal))
        try:
            assert await asyncio.to_thread(entered.wait, 20), "host tool never started"
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 10)
            assert stopped.is_set()
        finally:
            release.set()
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(cancel_active_tool())
    assert context._results == {}
    frames = [entry["frame"] for entry in native_records(journal)]
    assert any(frame["type"] == "cancel" for frame in frames)
    assert frames[-1]["type"] == "turn_failed" and frames[-1]["error_code"] == "cancelled"
