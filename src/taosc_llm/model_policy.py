"""Proposal heuristics for Pi only, not changes to the runtime grammar."""
from binradar import binradar_taosc_predicates as predicates

from .no_llm.observation_atoms import _address_literal


def _numeric_slot(slot):
    return (slot['kind'] == 'heap_meta'
            or slot.get('semantic_kind') in ('size_or_index', 'enum_or_flags'))


def address_like_operands(projection):
    """Use only already displayed samples and plan hints, not new capture reads."""
    names = {'rsp', 'rbp'}
    slots = projection['observation_slots']
    for slot in slots:
        if slot.get('semantic_kind') == 'pointer':
            names.add(f"o{slot['id']}")
        root = slot.get('anchor', {})
        if root.get('kind') == 'reg' and (slot['kind'] == 'heap_meta' or slot['deref_offsets']):
            names.add(root['reg'])
    examples = projection['examples']
    for example in (projection['original_poc'], *examples['crash'], *examples['non_crash']):
        for hit in example.get('registers', {}).get('hits', ()):
            names.update(name for name, value in hit['registers'].items() if _address_literal(int(value)))
        for hit in example.get('observations', {}).get('hits', ()):
            for name, cell in hit['slots'].items():
                if cell['valid'] and _address_literal(int(cell['value'])) and not _numeric_slot(slots[int(name[1:])]):
                    names.add(name)
    return sorted(names)


def check_model_constants(candidate, projection):
    """Reject absolute cuts, not masks, scales, stack indices or clamp relations."""
    pointers = projection['address_like_operands']
    slots = projection['observation_slots']

    def check(operand, value):
        if operand.startswith('o') and _numeric_slot(slots[int(operand[1:])]) and operand not in pointers:
            return
        if _address_literal(value) or (operand in pointers and value > 4096):
            raise ValueError(f'Nonportable address-like constant for {operand or "expression"}; '
                             'use a NULL test, a supported relation or object bounds, not a layout cutoff')

    def generic(node):
        # None denotes a constant subtree, '' a computed state-dependent value.
        op = node[0]
        if op == 'const':
            return None
        if op == 'var':
            return registers[node[1]]
        if op == 'obs':
            return f'o{node[1]}'
        if op == 'valid':
            return ''
        left = generic(node[1])
        if len(node) == 2:
            return None if left is None else ''
        right = generic(node[2])
        if left is None and right is None:
            return None
        if op in ('==', '!=', '<', '<=', '>', '>=', '+', '-') and (left is None or right is None):
            literal, operand = (node[1], right) if left is None else (node[2], left)
            try:
                value = (predicates.wrap64(literal[1]) if literal[0] == 'const' else
                         predicates.eval_patch_str(predicates.emit_patch(literal), ()))
            except predicates.PredicateTrap:
                # A skipped constant subtree may trap. Only the evaluator knows reachability.
                return ''
            check('' if op in ('+', '-') else operand, value)
        return ''

    if isinstance(candidate.parsed, str):
        registers = tuple(predicates.REGISTER_TO_VAR)
        generic(predicates.Parser(predicates.tokenize_generic(candidate.expression)).parse())
    else:
        pending = [candidate.parsed]
        while pending:
            leaf = pending.pop()
            if isinstance(leaf, predicates.CWE805LogicalPredicate):
                pending.extend((leaf.left, leaf.right))
            elif isinstance(leaf, predicates.CWE805ComparisonPredicate) and isinstance(leaf.right, int):
                check(f'o{leaf.index}', leaf.right)
