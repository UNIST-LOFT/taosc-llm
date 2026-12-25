"""Compact model tools over complete, authenticated host evidence."""
from __future__ import annotations

import secrets

from .context import MAX_EXPRESSION, SynthesisContext, canonical, digest, keys, strict_json
from .dataset import _UnknownCase
from .evaluation import HostEvaluationBudgetExhausted
from .replay import ReplayError

STATE_PAGE_SIZE = 3
_CLAMP_PREVIEW_SIZE = 8
_CLAMP_PAGE_SIZE = 16
_STACK_PAGE_BYTES = 512


class ToolError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def tool_definitions():
    from binradar.binradar_taosc_predicates import REGISTER_TO_VAR
    from .analysis import FUNCTION_FACETS
    from .cases import COMPARISONS, SIMILAR_FEATURES

    def obj(properties, required=()):
        return {"type": "object", "properties": properties, "required": list(required), "additionalProperties": False}

    def choice(values):
        return {"type": "string", "enum": list(values)}

    identifier = {"type": "string", "minLength": 1, "maxLength": 160}
    cursor = {"type": "string", "minLength": 1, "maxLength": 64}
    predicate = {"type": "string", "minLength": 1, "maxLength": MAX_EXPRESSION}
    register_filter = obj({"register": choice(REGISTER_TO_VAR), "op": choice(COMPARISONS),
        "value": {"type": "string", "minLength": 1, "maxLength": 20},
        "hit": choice(("first", "any", "all", "first_divergence"))}, ("register", "op", "value", "hit"))
    mutation_filter = obj({"kind": identifier, "size": {"type": "integer", "minimum": 1, "maximum": 1048576},
        "value": identifier, "target_extent": {"type": "integer", "minimum": 0, "maximum": 1048576}})
    outcomes = ("target_crash", "normal")
    filters = obj({"candidate_outcome": {**choice((*outcomes, 'other_crash')), "description": "Requires result_id; actual candidate outcome, not offline prediction. other_crash returns diagnostic other_crashes, neither targets nor normals."},
        "baseline_outcome": {**choice(outcomes), "description": "Authenticated same-case neutral p0 outcome on the prepared/cached artifact; not the original POC outcome. Unknown evidence does not match."},
        "activation": {**choice(("fired", "not_fired", "zero_hits", "trapped")), "description": "Requires result_id; authenticated actual candidate capture only."},
        "register": register_filter, "mutation": mutation_filter})
    same_as = obj({"case_id": {**identifier, "description": "Reference case in the selected prepared/result population; excluded from matches."},
        "features": {"type": "array", "minItems": 1, "description": "Explicit feature names only; unknown reference evidence is an error. candidate_outcome requires result_id.",
        "maxItems": len(SIMILAR_FEATURES), "uniqueItems": True, "items": choice(SIMILAR_FEATURES)}}, ("case_id", "features"))
    specs = [
        ("get_patch_context", "Context is already inline. Request poc_log only for detailed POC diagnostics.",
         {"view": choice(("context", "poc_log")), "cursor": cursor}, []),
        ("get_function_analysis", "Read a frozen procedure using its canonical procedure_id from context.analysis.procedures, not a role or address. ONLY view=function accepts facet and top-level address. Omit both for instructions (use window.address; bounds count instructions), decompilation and references (requires site=patch or destination). view=function without facet lists availability.",
         {"procedure_id": {**identifier, "description": "Exact procedure_id returned in context.analysis.procedures (for example procedure:0x1000)."}, "view": choice(("function", "instructions", "decompilation", "references")),
          "facet": {**choice(FUNCTION_FACETS), "description": "Only with view=function; omit to inspect availability first."},
          "address": {"type": "string", "minLength": 1, "maxLength": 20,
                      "description": "Only with view=function and a facet other than native_api. For instructions use window.address instead."},
          "site": choice(("patch", "destination")), "window": obj({
              "address": {"type": "string", "minLength": 1, "maxLength": 20},
              "before": {"type": "integer", "minimum": 0, "maximum": 100},
              "after": {"type": "integer", "minimum": 0, "maximum": 100,
                        "description": "Decoded instructions after address, at most 100 (window.after <= 100)."}}, ("address",)),
          "cursor": cursor}, ["procedure_id", "view"]),
        ("list_cases", "Search at most 64 scoped cases per call; search.matched counts this window only. Up to three examples per outcome. Follow next_cursor with unchanged arguments while search.remaining > 0, even after zero matches. Register hit=any previews the first matching hit. Candidate-outcome/activation filters and candidate_outcome similarity require a returned result_id. baseline_outcome means the same-case neutral p0 outcome, not original POC. same_as uses explicit known features and excludes its reference case.",
         {"domain": choice(("system", "function", "all")), "result_id": identifier,
          "filters": filters, "same_as": same_as, "cursor": cursor}, []),
        ("get_case", "Inspect at most three captured hits per page. hit_index starts at a zero-based hit; tail=true selects the final page. tail=false may accompany hit_index or state_id; true cannot. Repeat all query arguments unchanged for cursors. include_all_obs=true returns every bound observation slot, not raw stack or full clamps. For CWE-805, state_id reads stack bytes or, with clamp_index, exact indexed clamps instead. Without result_id, reads authenticated neutral p0 captures, never original registers.",
         {"case_id": identifier, "result_id": identifier, "state_id": identifier, "cursor": cursor,
          "clamp_index": {"type": "integer", "minimum": 0, "maximum": 255,
                          "description": "With state_id only: first raw clamp index for a 16-pair page, including zero pairs. Excludes stack_offset."},
          "stack_offset": {"type": "integer", "minimum": 0, "maximum": 1048575,
                           "description": "With state_id only: zero-based captured stack byte offset for up to 512 bytes. Excludes clamp_index."},
          "hit_index": {"type": "integer", "minimum": 0, "maximum": 2147483647},
          "tail": {"type": "boolean"}, "include_all_obs": {"type": "boolean"}}, ["case_id"]),
        ("evaluate_predicate", "Check existing captures only; return missed target crashes and regressions. Does not execute.",
         {"predicate": predicate}, ["predicate"]),
        ("test_candidate", "Host evaluation, including execution when needed; return missed target crashes and regressions. Avoid resubmitting an unchanged incumbent: use get_candidate_result with its result_id. Concrete observations reuse only authenticated full-vector-equivalent cache entries; retained function replay runs again and unavailable cases may execute again.",
         {"predicate": predicate}, ["predicate"]),
        ("get_candidate_result", "Retrieve concise failure feedback for a returned result.",
         {"result_id": identifier}, ["result_id"]),
    ]
    return [{"name": name, "description": description, "parameters": obj({
        "context_id": {"type": "string", "minLength": 1, "maxLength": 64}, **props}, ["context_id", *required])}
        for name, description, props, required in specs]


def _validate(value, schema):
    kind = schema["type"]
    if kind == "object":
        if not isinstance(value, dict) or set(value) - set(schema["properties"]) or set(schema.get("required", ())) - set(value):
            raise ToolError("invalid_arguments", "missing, unknown or invalid object argument")
        for key, item in value.items():
            _validate(item, schema["properties"][key])
    elif kind == "string":
        if (not isinstance(value, str) or not schema.get("minLength", 0) <= len(value.encode()) <= schema.get("maxLength", 4096)
                or ("enum" in schema and value not in schema["enum"])):
            raise ToolError("invalid_arguments", "invalid string argument")
    elif kind == "integer":
        if type(value) is not int or not schema.get("minimum", 0) <= value <= schema.get("maximum", 2**53 - 1):
            raise ToolError("invalid_arguments", "integer argument is outside its bounds")
    elif kind == "boolean":
        if type(value) is not bool:
            raise ToolError("invalid_arguments", "invalid boolean argument")
    elif kind == "array":
        if not isinstance(value, list) or not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", 128):
            raise ToolError("invalid_arguments", "invalid array argument")
        for item in value:
            _validate(item, schema["items"])
        if schema.get("uniqueItems") and len({canonical(item) for item in value}) != len(value):
            raise ToolError("invalid_arguments", "array items must be unique")
    else:
        raise ToolError("invalid_arguments", "unsupported argument type")


def _cursor(context, scope, offset):
    token = "p-" + secrets.token_urlsafe(12)
    context._cursors[token] = (canonical(scope), offset)
    return token


def _offset(context, scope, cursor, *, start=0):
    if cursor is None:
        return start
    record = context._cursors.get(cursor)
    if record is None:
        raise ToolError("invalid_cursor", "cursor was not issued in this context")
    # A changed query starts its own page instead of spending a model turn on
    # a stale continuation. Unknown/context-foreign handles still reject.
    return record[1] if record[0] == canonical(scope) else start


def _page(context, scope, records, cursor, *, start=0, size=STATE_PAGE_SIZE):
    offset = _offset(context, scope, cursor, start=start)
    if offset >= len(records) and offset:
        raise ToolError("invalid_cursor", "cursor outside result")
    end = min(offset + size, len(records))
    result = {"items": records[offset:end], "offset": offset, "total": len(records)}
    if end < len(records):
        result["next_cursor"] = _cursor(context, scope, end)
    return result


def _candidate(dataset, expression, *, observation_count):
    from .family import parse_candidate
    if not isinstance(expression, str) or not expression.strip() or len(expression.encode()) > MAX_EXPRESSION:
        raise ToolError("invalid_predicate", "predicate exceeds expression bound")
    try:
        return parse_candidate(dataset.patch_format, expression,
                               observation_count=observation_count)
    except (ValueError, RecursionError) as error:
        raise ToolError("invalid_predicate", "canonical family parser rejected predicate") from error


def _model_candidate(context, expression):
    from .model_policy import check_model_constants
    projection = context.projection
    candidate = _candidate(context.dataset, expression,
                           observation_count=projection['grammar_contract']['observations']['count'])
    try:
        check_model_constants(candidate, projection)
    except ValueError as error:
        raise ToolError('invalid_predicate', str(error)) from error


def _known_result(context, result_id):
    if result_id not in context._results:
        raise ToolError("out_of_scope", "use a returned result_id")
    result = context._results[result_id]
    # Host evaluations and refinement incumbents use the same content-bound
    # handle. Authenticate the retained report before selecting any witnesses.
    if (context._references.get('r:' + context._results.checksum(result_id)) != result_id
            or result.get('dataset_id', context.dataset.dataset_id) != context.dataset.dataset_id
            or ('observation' in result and result['observation'] != context.dataset.manifest['observation'])):
        raise ValueError('result identity mismatch')
    return result


def _case_examples(context, dataset, args, *, check=None):
    from .cases import DISCOVERY_LIMIT, case_records, select_cases
    from .presentation import sample_cases
    evaluation = _known_result(context, args["result_id"]) if args.get("result_id") else None
    filters, same_as = args.get('filters', {}), args.get('same_as')
    domain = args.get('domain', 'all')
    query = {'kind': 'case-search', 'domain': domain, 'result_id': args.get('result_id'),
             'filters': filters, 'same_as': same_as}
    offset = _offset(context, query, args.get('cursor'))
    if evaluation is None:
        candidate_filters = set(filters) & {"candidate_outcome", "activation"}
        candidate_similarity = "candidate_outcome" in (same_as or {}).get('features', [])
        divergence = filters.get('register', {}).get('hit') == 'first_divergence'
        if candidate_filters or candidate_similarity or divergence:
            raise ToolError("invalid_arguments", "candidate_outcome, activation and first_divergence require result_id; "
                            "call evaluate_predicate or test_candidate, then use its returned result_id")
    # Restrict the authenticated inventory before copying rows or opening case
    # payloads. An integrity failure here is not a model argument error.
    if evaluation is None:
        entries = dataset._memo('case-list-ids', (domain, 'mutation' in filters), lambda: tuple(
            row['id'] for row in dataset._case_rows()
            if (domain == 'all' or domain == row['domain'])
            and ('mutation' not in filters or row['domain'] == 'function')))
    else:
        entries = [item for item in evaluation['cases']
                   if domain == 'all' or item['case_id'].startswith(domain + ':')]
    if offset and offset >= len(entries):
        raise ToolError('invalid_cursor', 'cursor outside case search')
    end = min(offset + DISCOVERY_LIMIT, len(entries))
    window = entries[offset:end]
    cache = context.cache_dir or context.run_dir / 'cache'
    population = case_records(dataset, None if evaluation is None else {**evaluation, 'cases': window},
                              cases=(dataset.case(key) for key in window) if evaluation is None else None,
                              cache_dir=cache, check=check, refresh=True)
    if same_as and not any(record['report']['case_id'] == same_as['case_id'] for record in population):
        if evaluation is None:
            try:
                reference = dataset.case(same_as['case_id'])
            except _UnknownCase:
                raise ToolError('out_of_scope', 'similarity case is outside this population') from None
            population.extend(case_records(dataset, cases=[reference], cache_dir=cache, check=check))
        else:
            reference = next((item for item in evaluation['cases'] if item['case_id'] == same_as['case_id']), None)
            if reference is None:
                raise ToolError('out_of_scope', 'similarity case is outside this result')
            population.extend(case_records(dataset, {**evaluation, 'cases': [reference]},
                                           cache_dir=cache, check=check, refresh=True))
    try:
        records = select_cases(dataset, population, domain, filters, same_as)
    except KeyError as error:
        raise ToolError("out_of_scope", str(error)) from None
    except ValueError as error:
        raise ToolError("invalid_arguments", str(error)) from None
    include_other = (filters.get('candidate_outcome') == 'other_crash'
                     or 'candidate_outcome' in (same_as or {}).get('features', ()))
    result = sample_cases(dataset, records, predicate=(evaluation or {}).get("predicate"),
                          check=check, population=population, include_other_crashes=include_other)
    for examples in result.values():
        for example in examples:
            context._evidence_ids.add(example["case_id"])
    search = {'offset': offset, 'examined': len(window), 'matched': len(records),
              'total': len(entries), 'remaining': len(entries) - end, 'complete': end == len(entries)}
    if records and not any(result.values()):
        search['note'] = ('Matches lack a displayable outcome for this query. Unknown outcomes are not normal; '
                          'use result_id and candidate_outcome=other_crash to inspect other candidate crashes.')
    result['search'] = search
    if end < len(entries):
        result['next_cursor'] = _cursor(context, query, end)
        search['next_action'] = (f'Partial search: {len(records)} matches in this window only; '
                                 f'{search["remaining"]} cases unexamined. Repeat list_cases with cursor=next_cursor '
                                 'and all other arguments unchanged.')
    if evaluation is None and set(filters) & {'baseline_outcome', 'register'}:
        from .cases import _states
        # An explicit similarity reference outside the window is not an examined case.
        missing = sum(('baseline_outcome' in filters and population[i]['report']['neutral_baseline']['outcome'] == 'unknown')
                      or ('register' in filters and not _states(dataset, population[i])) for i in range(len(window)))
        if missing:
            result['note'] = (f'{missing} examined cases lack the authenticated neutral p0 outcome or captured hits '
                              'required by these filters. Original outcomes do not supply neutral registers. '
                              'Read-only retrieval never executes; warm the current dataset/cache under host policy '
                              'or use a returned result_id. Unavailable evidence does not match.')
    return result


def _result(dataset, evaluation, *, check=None, retained=False):
    from .presentation import feedback
    return {"predicate": evaluation.get("predicate"), "mode": evaluation.get("evaluation_mode", "recorded"),
            **feedback(dataset, evaluation, check=check, verify_witnesses=retained)}


def _resolve_case(dataset, case_id):
    from .cases import resolve_case
    try:
        return resolve_case(dataset, case_id)
    except _UnknownCase:
        raise ToolError("out_of_scope", "use a returned case_id") from None


def _clamp(clamps, index):
    begin, end = clamps[index]
    return {'index': index, 'begin': str(begin), 'end': str(end)}


def _clamp_preview(clamps):
    # Preserve evaluator order and raw indices; (0, 0) is still a real input.
    pairs = []
    zeros = clamps.count((0, 0))
    if zeros < len(clamps):
        for index in reversed(range(len(clamps))):
            if clamps[index] != (0, 0):
                pairs.append(_clamp(clamps, index))
                if len(pairs) == _CLAMP_PREVIEW_SIZE:
                    break
    return {'total': len(clamps), 'zero_pairs': zeros, 'items': pairs,
            'omitted_nonzero': len(clamps) - zeros - len(pairs)}


def _case_detail(context, dataset, args, *, check=None):
    from binradar import binradar_taosc_predicates as predicates
    from .evaluation import _snapshots
    from .cases import _capture, _neutral_record, _original_case
    from .evidence import project_case
    from .presentation import compact_case
    result_id = args.get("result_id")
    evaluation = _known_result(context, result_id) if result_id else {}
    evaluated = None
    if result_id:
        evaluated = next((item for item in evaluation['cases'] if item['case_id'] == args['case_id']), None)
        if evaluated is None:
            raise ToolError("out_of_scope", "case is not in that result")
    case = _resolve_case(dataset, args["case_id"])
    neutral_record = None if result_id else _neutral_record(
        dataset, case, context.cache_dir or context.run_dir / 'cache', check=check)
    if result_id:
        case = _original_case(dataset, case, context.cache_dir or context.run_dir / 'cache')
    report = (neutral_record['report'] if neutral_record is not None else project_case(
        dataset, case, evaluated, descriptor=evaluation.get("descriptor"), predicate=evaluation.get("predicate")))
    result = {"case": compact_case(dataset, report, predicate=evaluation.get("predicate"))}
    capture = _capture(neutral_record) if neutral_record is not None else evaluated.get('capture')
    scope = case["id"] + ":" + (result_id or "neutral")
    include_all = args.get('include_all_obs', False)
    state_id = args.get("state_id")
    if ('hit_index' in args and args.get('tail', False)) or (state_id is not None and ('hit_index' in args or args.get('tail', False))):
        raise ToolError('invalid_arguments', 'hit_index, tail and state_id are mutually exclusive')
    clamp_index, stack_offset = args.get('clamp_index'), args.get('stack_offset')
    if clamp_index is not None or stack_offset is not None:
        if state_id is None or (clamp_index is not None and stack_offset is not None):
            raise ToolError('invalid_arguments', 'clamp_index or stack_offset requires state_id; choose only one')
    query_scope = {'case_id': case['id'], 'result_id': result_id, 'state_id': state_id,
                   'clamp_index': clamp_index, 'stack_offset': stack_offset,
                   'include_all_obs': include_all, 'hit_index': args.get('hit_index'), 'tail': args.get('tail', False)}
    state_scope = {'kind': 'states', **query_scope}
    if (capture is None or capture.get("complete") is not True
            or (result_id and report["activation"]["status"] == "unknown")
            or (not result_id and not report['neutral_baseline']['compatible_control'])):
        if state_id is not None:
            raise ToolError("out_of_scope", "state is not captured for this observation")
        if args.get("cursor") is not None:
            _offset(context, state_scope, args["cursor"])
            if context._cursors[args["cursor"]][0] == canonical(state_scope):
                raise ToolError("invalid_cursor", "no state continuation")
        result["note"] = ("No authenticated captured registers for this observation. Without result_id, retrieval "
                          "requires a complete neutral p0 capture in the prepared evidence or current warm cache; "
                          "original outcomes are not register captures. Read-only retrieval does not execute.")
        return result
    try:
        states = _snapshots(dataset, capture)
    except (ValueError, OSError, KeyError, TypeError):
        raise ToolError("not_available", "capture failed validation") from None
    result["basis"] = "candidate_capture" if result_id else "neutral_capture"
    from .cases import CONTRAST_LIMIT, case_records, _prepare_observations, _project_observations
    selected = ()
    if dataset.observation_binding()['count']:
        # Presentation contrasts are optional and bounded to examples already
        # shown in this context, resolved anew; their old context reports never
        # authenticate a case, neutral outcome or capture.
        contrast_cases = []
        if not include_all:
            ids = {example['case_id'] for group in context.projection.get('examples', {}).values()
                   for example in group if example['case_id'] != case['id']}
            result_cases = {item['case_id'] for item in evaluation.get('cases', [])}
            for case_id in sorted(ids):
                if not case_id.startswith(case['domain'] + ':') or (result_id and case_id not in result_cases):
                    continue
                contrast_cases.append(_resolve_case(dataset, case_id))
                if len(contrast_cases) == CONTRAST_LIMIT:
                    break
            records = case_records(dataset, evaluation if result_id else None, cases=contrast_cases,
                                   cache_dir=context.cache_dir or context.run_dir / 'cache', check=check, refresh=True)
            record = {**(neutral_record or {}), 'case': case, 'evaluated': evaluated, 'report': report, 'states': states}
            records.append(record)
            _prepare_observations(dataset, records, evaluation.get('predicate'), check=check)
            selected = record['_obs_slots']
        result['observation_view'] = {'total_slots': dataset.observation_binding()['count'],
                                      'include_all_obs': include_all,
                                      'contrast_cases_examined': len(contrast_cases),
                                      'ranking_scope': 'all_slots' if include_all else 'requested_case_and_fresh_displayed_examples'}
        if not include_all and record.get('_obs_contrast'):
            result['observation_view']['same_register_contrast'] = record['_obs_contrast']
            context._evidence_ids.add(record['_obs_contrast']['case_id'])

    def project(index):
        state = states[index]
        eid = scope + ":hit:" + str(index)
        context._evidence_ids.add(eid)
        value = {"state_id": eid, "hit_index": index, "branch": state.branch,
                 "registers": {name: str(predicates.wrap64(state.registers[position]))
                               for name, position in predicates.REGISTER_TO_VAR.items()}}
        if state.observation_status:
            value['observations'] = _project_observations(state, selected, include_all=include_all)
        if state.is_CWE805:
            if clamp_index is None:
                value['clamps'] = _clamp_preview(state.clamps)
            value['stack_bytes'] = len(state.stack)
        return value

    if state_id is None:
        start = max(0, len(states) - STATE_PAGE_SIZE) if args.get('tail') else args.get('hit_index', 0)
        if 'hit_index' in args and start >= len(states):
            raise ToolError('invalid_arguments', 'hit_index is outside the authenticated captured hits')
        page = _page(context, state_scope, range(len(states)), args.get("cursor"), start=start)
        page["items"] = [project(index) for index in page["items"]]
        result["states"] = page
        if states and states[0].is_CWE805:
            result['capture_view'] = (f'At most {_CLAMP_PREVIEW_SIZE} clamps per hit in descending index order; '
                                      '(0,0) pairs are counted, not shown. Evaluation retains the full capture. '
                                      'Use get_case with state_id and clamp_index (raw pairs ascending) '
                                      'or stack_offset (bytes) for exact data.')
        return result
    prefix = scope + ":hit:"
    if not state_id.startswith(prefix) or not state_id[len(prefix):].isdecimal():
        raise ToolError("out_of_scope", "state does not belong to this observation")
    index = int(state_id[len(prefix):])
    if index >= len(states) or state_id != prefix + str(index):
        raise ToolError("out_of_scope", "state does not belong to this observation")
    state = states[index]
    if clamp_index is not None:
        if clamp_index >= len(state.clamps):
            raise ToolError('invalid_arguments', 'clamp_index is outside the captured CWE-805 clamps')
        page = _page(context, {'kind': 'clamps', **query_scope}, range(len(state.clamps)), args.get('cursor'),
                     start=clamp_index, size=_CLAMP_PAGE_SIZE)
        page['items'] = [_clamp(state.clamps, i) for i in page['items']]
        result['state'] = project(index)
        result['clamps'] = page
        return result
    stack = state.stack if state.is_CWE805 else b""
    if stack_offset is not None and stack_offset >= len(stack):
        raise ToolError('invalid_arguments', 'stack_offset is outside the captured CWE-805 stack')
    stack_scope = {'kind': 'stack', **query_scope}
    offset = _offset(context, stack_scope, args.get('cursor'), start=stack_offset or 0)
    if offset >= len(stack) and offset:
        raise ToolError("invalid_cursor", "cursor outside captured stack")
    end = min(offset + _STACK_PAGE_BYTES, len(stack))
    result["state"] = project(index)
    result["stack"] = {"hex": stack[offset:end].hex(), "byte_offset": offset, "total_bytes": len(stack)}
    if end < len(stack):
        result["stack"]["next_cursor"] = _cursor(context, stack_scope, end)
    return result


def _analysis(context, dataset, args):
    from .analysis import analysis_view
    scope = {key: args.get(key) for key in ("procedure_id", "view", "site", "window", "facet", "address")}
    offset = _offset(context, scope, args.get("cursor"))
    try:
        result = analysis_view(dataset, args["procedure_id"], args["view"], site=args.get("site"),
                               window=args.get("window"), facet=args.get("facet"), address=args.get("address"), offset=offset)
    except ValueError as error:
        raise ToolError("out_of_scope", str(error)) from None
    next_offset = result.pop("next_offset", None)
    if next_offset is not None:
        result["next_cursor"] = _cursor(context, scope, next_offset)
    return context.expose_evidence(result)


def _poc_log(context, dataset, args):
    from .analysis import _page_text
    from .evidence import poc_log
    log = poc_log(dataset)
    scope = {"view": "poc_log"}
    offset = _offset(context, scope, args.get("cursor"))
    text, extent, total, next_offset = _page_text(log["text"], offset)
    if not text:
        return {"note": "No saved POC log text." if not log["source_truncated"] else "POC log exceeds the bounded excerpt."}
    result = {"text": text, "range": extent, "total_bytes": total,
              "evidence_id": context.reference("poc-log:" + digest(canonical([log["source"], extent, text])))}
    if next_offset is not None:
        result["next_cursor"] = _cursor(context, scope, next_offset)
    if log["source_truncated"]:
        result["note"] = "Source excerpt limited to 1 MiB; remaining source is omitted."
    return result


def call_tool(context: SynthesisContext, name, args, *, operation_check=None):
    base = {"context_id": context.context_id}
    try:
        if operation_check is not None:
            operation_check()
        definitions = {item["name"]: item for item in tool_definitions()}
        if name not in definitions:
            raise ToolError("out_of_scope", "tool is not allowed")
        if not isinstance(args, dict):
            raise ToolError("invalid_arguments", "arguments must be an object")
        if args.get("context_id") != context.context_id:
            raise ToolError("stale_context", "context ID mismatch")
        _validate(args, definitions[name]["parameters"])
        evaluating = name in ("evaluate_predicate", "test_candidate")
        if evaluating:
            # Reject malformed predicates before any dataset I/O. Both offline
            # and host evaluation still authenticate the complete population.
            _model_candidate(context, args["predicate"])
        scope = context._evaluations.validation(context.dataset, check=operation_check,
                                                read_only=not evaluating)
        with scope as dataset:
            if dataset.dataset_id != context._audit['dataset_id']:
                raise ValueError('context dataset identity mismatch')
            if name == "get_patch_context":
                if args.get("view", "context") == "poc_log":
                    result = _poc_log(context, dataset, args)
                elif "cursor" in args:
                    raise ToolError("invalid_arguments", "cursor is only valid for view=poc_log")
                else:
                    result = {"patch_context": context.projection}
            elif name == "get_function_analysis":
                result = _analysis(context, dataset, args)
            elif name == "list_cases":
                result = _case_examples(context, dataset, args, check=operation_check)
            elif name == "get_case":
                result = _case_detail(context, dataset, args, check=operation_check)
            elif name == "get_candidate_result":
                evaluation = _known_result(context, args['result_id'])
                result = _result(dataset, evaluation, check=operation_check, retained=True)
                result['result_id'] = args['result_id']
            else:
                from .evaluation import evaluate_dataset
                candidate = _candidate(dataset, args["predicate"],
                                       observation_count=dataset.observation_binding()["count"])
                host_evaluated = candidate.expression in context._results.host_predicates
                encoded = []
                evaluation = evaluate_dataset(dataset, candidate.expression, workers=context.workers, _encoded=encoded.append,
                    execute=name == "test_candidate", cache_dir=context.cache_dir or context.run_dir / "cache",
                    replay_socket=context.replay_socket if name == "test_candidate" else None,
                    operation_check=operation_check)
                # Once evaluate_dataset completed all cases, only hard deadline/cancel
                # may abort projection or retention, never the soft host reserve.
                def hard_check():
                    if operation_check is None:
                        return
                    try:
                        operation_check()
                    except HostEvaluationBudgetExhausted:
                        pass
                hard_check()
                result = _result(dataset, evaluation, check=hard_check)
                if host_evaluated and name == 'evaluate_predicate':
                    result['host_evaluated'] = True
                elif host_evaluated:
                    result['warning'] = ('This predicate was already evaluated. Use get_candidate_result with its '
                                         'result_id for unchanged incumbents. This call followed host execution policy: '
                                         'only authenticated full-vector-equivalent concrete captures are reused; '
                                         'retained function replay runs again and unavailable cases may execute again.')
        post_check = hard_check if evaluating else operation_check
        if post_check is not None:
            post_check()
        if evaluating:
            # A deadline during projection, scope exit or storage must not issue a handle.
            result['result_id'] = context._results.retain(
                context, evaluation, encoded=encoded[0] if encoded else None, check=post_check)
        return {**base, "ok": True, **result}
    except HostEvaluationBudgetExhausted:
        if operation_check is not None:
            # Re-check hard deadline/cancellation after draining admitted native work.
            try:
                operation_check()
            except HostEvaluationBudgetExhausted:
                pass
        return {
            **base,
            "ok": False,
            "error": {
                "code": "host_evaluation_budget_exhausted",
                "message": (
                    "Host evaluation stopped before completing all cases to stay within "
                    "the remaining host evaluation budget. No result handle was published. "
                    "Submit your best already host-tested candidate (its completed host "
                    "evaluation is reused immediately) or abstain; do not submit a new "
                    "predicate checked only offline."
                ),
            },
        }
    except ToolError as error:
        return {**base, "ok": False, "error": {"code": error.code, "message": str(error)}}
    except ReplayError:
        # A failed resident is a host failure, not a query the model can correct.
        raise
    except (ValueError, TypeError, KeyError, OSError, RecursionError):
        return {**base, "ok": False, "error": {"code": "backend_error", "message": "prepared dataset query failed"}}


def _proposal_object(value):
    if not isinstance(value, str) or len(value.encode()) > 16384:
        raise ValueError("proposal exceeds size bound")
    # Only a settled final can reach this boundary. Never search prose for JSON,
    # guess missing fields, or apply model-specific cleanup to protocol frames.
    value = value.strip().replace('\r\n', '\n').removesuffix(
        '\n</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>').rstrip()
    if value.startswith('```') and value.endswith('\n```'):
        header, _, body = value.partition('\n')
        if header.rstrip().lower() in ('```', '```json'):
            value = body[:-4]
    annotations = {'assumptions_note', 'evidence_summary', 'note', 'notes'}
    proposal = keys(strict_json(value), {"schema_version", "context_id", "decision", "predicate",
                                        "evidence_ids", "assumptions", "reason"}, annotations)
    for key in annotations & proposal.keys():
        annotation = proposal.pop(key)
        if annotation is not None and not isinstance(annotation, str):
            raise ValueError('invalid proposal annotation')
    evidence = proposal["evidence_ids"]
    if not isinstance(evidence, list) or len(evidence) > 128 or any(not isinstance(e, str) for e in evidence) or len(set(evidence)) != len(evidence):
        raise ValueError("invalid evidence IDs")
    assumptions = proposal["assumptions"]
    if not isinstance(assumptions, list) or len(assumptions) > 16 or any(not isinstance(a, str) or not a.strip() or len(a.encode()) > 512 for a in assumptions):
        raise ValueError("invalid assumptions")
    if not isinstance(proposal["reason"], str) or not proposal["reason"].strip() or len(proposal["reason"].encode()) > 2048:
        raise ValueError("invalid reason")
    return proposal


def validate_proposal(context: SynthesisContext, value):
    proposal = _proposal_object(value)
    if type(proposal["schema_version"]) is not int or proposal["schema_version"] != 1 or proposal["context_id"] != context.context_id:
        raise ValueError("invalid proposal identity")

    def check_citations(dataset):
        for eid in proposal['evidence_ids']:
            if eid not in context._results and eid not in context._evidence_ids:
                dataset.case(eid)

    if proposal["decision"] == "candidate":
        _model_candidate(context, proposal["predicate"])
        with context._evaluations.validation(context.dataset) as dataset:
            _candidate(dataset, proposal['predicate'], observation_count=dataset.observation_binding()['count'])
            check_citations(dataset)
    elif proposal["decision"] == "abstain" and proposal["predicate"] is None:
        check_citations(context.dataset)
    else:
        raise ValueError("invalid proposal decision")
    return proposal
