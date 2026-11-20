"""Request-specific JSON schemas for the two agents' existing action protocol.

Constrained decoding binds structure and visible identifiers. Evidence quality,
rule applicability and execution safety remain host checks. Learning rule operations
bind one template and direction to its own visible evidence.
"""
from __future__ import annotations

from itertools import combinations


_ROLE_ACTIONS = {
    'optimization_decision': {'commit_plan', 'inspect_plan', 'retrieve_cases',
                              'request_review', 'propose_candidates', 'abstain', 'finish_optimization'},
    'learning_feedback_review': {'return_review'},
    'learning_feedback_execution': {'compare_cases', 'inspect_counterevidence',
                                    'propose_improvement', 'abstain'},
    'learning_feedback_update': {'compare_cases', 'inspect_counterevidence',
                                 'propose_rule', 'revise_rule', 'retire_rule', 'abstain'},
}
_RULE_OPERATIONS = {'propose_rule', 'revise_rule', 'retire_rule'}


def _object(properties, required=()):
    return {'type': 'object', 'properties': properties, 'required': list(required),
            'additionalProperties': False}


def _enum(values):
    return {'type': 'string', 'enum': list(dict.fromkeys(values))}


def _ids(values, maximum, minimum=0):
    values = list(dict.fromkeys(values))
    # An empty visible catalog permits only [], never an invented identifier.
    return {'type': 'array', 'items': _enum(values) if values else {'type': 'string'},
            'minItems': minimum, 'maxItems': min(maximum, len(values))}


def _commit_arguments(payload, observations, evidence):
    """Bind a submitted candidate to the citations accepted by the decision host."""
    executable = payload.get('executable_candidate_ids')
    baseline = payload.get('baseline_candidate_id')
    for candidate in payload.get('candidates', []):
        key = candidate['candidate_id']
        if executable is not None and key not in executable:
            continue
        citations, minimum = evidence, 0
        if baseline is not None and key != baseline:
            if candidate.get('paired_trial'):
                citations = [r['execution_id'] for r in observations if key in r.get('candidate_ids', [])]
            else:
                citations = (candidate.get('recent_paired_native') or {}).get('evidence_ids', [])
                if not citations:
                    continue
                minimum = 1
        yield _object({'candidate_id': {'const': key}}, ('candidate_id',)), citations, minimum


def _rule_arguments(name, scope_keys, rules, template_evidence, evidence, *,
                    regression_templates, support_templates):
    """One claim per three-citation response; evidence sufficiency is host checked."""
    for scope in scope_keys:
        parents = [None] if name == 'propose_rule' else [
            rule for rule in rules if rule.get('scope_key', scope) == scope]
        for parent in parents:
            fields = {'scope_key': {'const': scope}}
            required = ['scope_key']
            if parent is not None:
                fields.update(rule_id={'const': parent['rule_id']},
                              parent_version={'const': parent['rule_version']})
                required += ['rule_id', 'parent_version']
            if name == 'retire_rule':
                if support_templates is None:
                    yield _object(fields, required), evidence
                continue
            for template, citations in template_evidence.items():
                if not citations or (support_templates is not None and template not in support_templates):
                    continue
                if parent is not None and {template} != set(
                        parent.get('preferred_template_keys', [])+parent.get('avoided_template_keys', [])):
                    # Updating evidence or direction must not silently remove
                    # another template's learned constraint. New targets need
                    # their own proposal; legacy composite rules may be retired.
                    continue
                for direction, unused in (
                        ('preferred_template_keys', 'avoided_template_keys'),
                        ('avoided_template_keys', 'preferred_template_keys')):
                    if direction == 'avoided_template_keys' and support_templates is not None:
                        continue
                    if direction == 'preferred_template_keys' and template in regression_templates:
                        # A qualified regression can support avoidance or rule
                        # retirement, not a new positive performance claim.
                        continue
                    # An already visible identical claim has an identity/version;
                    # the model can revise it, retire it, or choose another claim.
                    if parent is None and any(
                            rule.get('scope_key', scope) == scope
                            and rule.get(direction, []) == [template]
                            and not rule.get(unused) for rule in rules):
                        continue
                    args = _object({**fields, direction: {'const': [template]},
                                    unused: {'const': []}}, [*required, direction])
                    yield args, citations


def action_schema(role, identity, payload):
    """Describe every allowed action using this request's visible identities."""
    if role not in _ROLE_ACTIONS:
        raise ValueError('Unknown action schema role: '+str(role))
    allowed = payload['allowed_actions']
    unknown = set(allowed)-_ROLE_ACTIONS[role]
    if unknown:
        raise ValueError('Unknown action for '+role+': '+', '.join(sorted(unknown)))

    tool = payload.get('tool_observation') or {}
    observations = [*payload.get('observations', []), *tool.get('observations', [])]
    for previous in payload.get('tool_history', []):
        observations.extend(previous.get('observations', []))
    catalog = payload.get('template_evidence_catalog') or {}
    evidence = [r['execution_id'] for r in observations]
    evidence += [key for keys in catalog.values() for key in keys]
    evidence += [key for candidate in payload.get('candidates', [])
                 for key in (candidate.get('recent_paired_native') or {}).get('evidence_ids', [])]
    evidence += (tool.get('review') or {}).get('evidence_ids', [])
    rules = list(payload.get('rules', []))
    if tool.get('rule'):
        rules.append(tool['rule'])
    rules = list({(r['rule_id'], r['rule_version']): r for r in rules}.values())
    if payload.get('counterevidence_target'):
        rules = [r for r in rules if r['rule_id'] == payload['counterevidence_target']]
    rule_keys = list(dict.fromkeys(r['rule_id'] for r in rules))
    compact = (payload.get('compact_action_ids') is True or
               (role == 'learning_feedback_update' and payload.get('compact_learning_ids') is True))
    rule_references = [r['rule_id'] if compact else
                       r.get('rule_reference', r['rule_id']+'@'+str(r['rule_version']))
                       for r in rules]
    template_evidence = {key: list(ids) for key, ids in catalog.items()}
    for record in observations:
        if record.get('template_key'):
            template_evidence.setdefault(record['template_key'], []).append(record['execution_id'])
    if payload.get('cache_counterevidence_target'):
        template_evidence = {key: ids for key, ids in template_evidence.items()
                             if key == payload['cache_counterevidence_target']}
    candidates = [c['candidate_id'] for c in payload.get('candidates', [])]
    scope_keys = list(payload.get('scopes', {}))
    required_rules = payload.get('required_rule_ids', [])
    task = payload.get('learning_task') or {}
    regression_templates = task.get('template_keys', []) if task.get('kind') == 'paired_regression' else []
    support_templates = task.get('template_keys', []) if task.get('kind') == 'paired_support' else None

    variants = []
    for name in allowed:
        if name in {'inspect_counterevidence', 'revise_rule', 'retire_rule'} and not rule_keys:
            continue
        if name in {'abstain', 'finish_optimization'}:
            args = _object({})
        elif name == 'inspect_plan':
            args = _object({'candidate_id': _enum(candidates)}, ('candidate_id',))
        elif name in {'retrieve_cases', 'request_review'}:
            fields = {'candidate_ids': _ids(candidates, 12, int(name == 'request_review'))}
            if name == 'retrieve_cases':
                fields['limit'] = {'type': 'integer', 'minimum': 1, 'maximum': 8}
            else:
                fields['question'] = {'type': 'string', 'maxLength': 300}
            args = _object(fields)
        elif name in {'propose_candidates', 'propose_improvement'}:
            options = [_object({
                'partition': {'const': row['partition']},
                'time_parts': {'const': row['time_parts']},
                'device_parts': {'const': row['device_parts']},
                'parallelism': {'type': 'integer', 'enum': row['parallelism']},
                'fetch_size': {'type': 'integer', 'enum': row['fetch_size']},
            }, ('partition', 'time_parts', 'device_parts', 'parallelism', 'fetch_size'))
                for row in payload['candidate_parameter_options']]
            if not options:
                continue
            if name == 'propose_improvement':
                args = _object({'source_execution_id': {'const': payload['execution']['execution_id']},
                                'parameters': {'anyOf': options}}, ('source_execution_id', 'parameters'))
            else:
                args = _object({'proposals': {'type': 'array', 'items': {'anyOf': options},
                                              'minItems': 1, 'maxItems': 2}}, ('proposals',))
        elif name == 'return_review':
            args = _object({'supported_candidate_ids': _ids(candidates, 2),
                            'avoid_candidate_ids': _ids(candidates, 2),
                            'unknowns': {'type': 'array', 'maxItems': 12,
                                         'items': {'type': 'string', 'minLength': 1, 'maxLength': 256}}})
        elif name == 'compare_cases':
            args = _object({'execution_ids': _ids(evidence, 3, 1)}, ('execution_ids',))
        elif name == 'inspect_counterevidence':
            args = _object({'rule_id': _enum(rule_keys)}, ('rule_id',))
        else:
            args = None

        if name in _RULE_OPERATIONS:
            argument_variants = ((args, citations, 1) for args, citations in _rule_arguments(
                name, scope_keys, rules, template_evidence, evidence,
                regression_templates=regression_templates, support_templates=support_templates))
        elif name == 'commit_plan':
            argument_variants = _commit_arguments(payload, observations, evidence)
        else:
            argument_variants = [(args, evidence, int(name == 'propose_improvement'))]
        for args, citations, minimum in argument_variants:
            citation_schema = _ids(citations, 3, minimum)
            counterexample = (payload.get('counterevidence_execution_id')
                              if name in _RULE_OPERATIONS else None)
            if counterexample is not None:
                if counterexample not in citations:
                    continue
                others = [key for key in dict.fromkeys(citations) if key != counterexample]
                # Fixed arrays use the existing decoder and OpenAI schema adapter.
                # The model chooses the other citations; the host never adds them.
                citation_schema = {'anyOf': [
                    {'const': [counterexample, *extra]}
                    for size in range(3) for extra in combinations(others, size)]}
            # Keep each complete top-level schema inside anyOf: XGrammar does
            # not merge sibling constraints into alternatives.
            properties = {key: {'const': value} for key, value in identity.items()}
            properties.update(action={'const': name}, arguments=args,
                              evidence_ids=citation_schema,
                              rule_ids=_ids(rule_references, 64),
                              reason={'type': 'string', 'maxLength': 100})
            required = [*identity, 'action', 'arguments']
            if minimum:
                required.append('evidence_ids')
            if required_rules:
                properties['rule_ids'] = {'const': required_rules}
                required.append('rule_ids')
            variants.append(_object(properties, required))
    if not variants:
        raise ValueError('No available actions for '+role)
    return {'anyOf': variants}
