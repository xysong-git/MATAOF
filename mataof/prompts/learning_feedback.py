"""Prompt payloads for candidate review and rule learning."""

import statistics

from mataof.agents.learning_feedback.protocol import compact_observation, compact_rule, compact_scope, digest
from mataof.agents.learning_feedback.store import (
    paired_latency_totals, paired_native_comparison, paired_regression_evidence,
)
from mataof.prompts.plan_decision import candidate_calibration, candidate_observations, candidate_rules


CACHE_COUNTEREVIDENCE_INSTRUCTION = (
    ' Review cache_counterevidence_target without a parent rule. '
    'Propose an evidence-backed rule for that template and cite counterevidence_execution_id, '
    'or abstain. Put that evidence ID first, followed by up to two other IDs in catalog order. '
    'The verified cache has been invalidated; do not invent a parent.'
)

PAIRED_SUPPORT_INSTRUCTION = (
    ' Use only preferred_template_keys for the learning_task template. '
    'Revise a visible parent by its rule_id and version, propose if there is no parent, or abstain.'
)

COUNTEREVIDENCE_INSTRUCTION = (
    ' This task reviews counterevidence_target: revise or retire that parent '
    'and cite counterevidence_execution_id, or abstain. '
    'Put that evidence ID first, followed by up to two other IDs in catalog order. '
    'Review the existing claim: a later improvement can contest an avoidance rule. '
    'A revision acknowledging that counterexample need not establish three degraded support facts; '
    'the host determines whether the rule is contested. '
    'Do not create another rule instead.'
)

DRAFT_REVISION_INSTRUCTION = ' Revise the just-published draft using visible evidence or abstain.'

PREFERENCE_REPAIR_INSTRUCTION = (
    '. Cite only IDs from the selected template in template_evidence_catalog. '
    'A revision replaces the rule; do not copy old uncited templates.'
)


def evidence_catalog(observations, compact_ids):
    catalog = {}
    for record in observations:
        template, execution = record['template_key'], record['execution_id']
        if compact_ids:
            template = compact_ids.alias('T', template)
            execution = compact_ids.alias('E', execution)
            if template is None:
                continue
        catalog.setdefault(template, []).append(execution)
    return catalog


def template_statistics(observations, labels, compact_ids):
    grouped = {}
    for record in observations:
        grouped.setdefault(record['template_key'], []).append(record)
    result = {}
    regressions = []
    for template, cohort in grouped.items():
        pairs = [(r, c) for r in cohort if (c := paired_native_comparison(r)) is not None]
        degraded = [r for r, c in pairs if c['degraded']]
        key = compact_ids.alias('T', template) if compact_ids else template
        result[key] = {
            'scope_key': labels[digest(cohort[0]['scope'])],
            'paired_count': len(pairs),
            'paired_query_group_count': len({r.get('query_group') or r['query_id'] for r, _ in pairs}),
            'median_relative_latency': statistics.median(c['latency_ratio'] for _, c in pairs) if pairs else None,
            'degraded_count': len(degraded),
            'degraded_query_group_count': len({r.get('query_group') or r['query_id'] for r in degraded}),
            'degraded_evidence_ids': [compact_ids.alias('E', r['execution_id']) if compact_ids
                                       else r['execution_id'] for r in degraded],
            **paired_latency_totals([c for _, c in pairs]),
        }
        if paired_regression_evidence(cohort) is not None:
            regressions.append(key)
    return result, regressions


def build_review_payload(scope, candidates, ids_by_template, calibration, rules, records, stats, question):
    payload = {'allowed_actions': ['return_review'], 'scopes': {'current_scope': compact_scope(scope)},
               'candidates': candidates, 'rules': candidate_rules(rules, ids_by_template),
               'observations': candidate_observations(records, ids_by_template),
               'calibration_evidence': candidate_calibration(calibration, ids_by_template),
               'statistics': stats,
               'return_review_arguments': {'supported_candidate_ids': [], 'avoid_candidate_ids': [],
                                           'unknowns': ['evidence gaps']},
               'instruction': 'Recommend at most 2 listed candidate IDs and avoid at most 2. Omit unnecessary text.'}
    if question:
        payload['question'] = question
    return payload


def build_execution_review_payload(scope, execution, records, rules, options, remaining_rounds):
    return {
        'scopes': {'current_scope': compact_scope(scope)},
        'execution': execution,
        'observations': [compact_observation(record, 'current_scope') for record in records],
        'rules': [compact_rule(rule, 'current_scope') for rule in rules],
        'candidate_parameter_options': options,
        'remaining_execution_rounds': remaining_rounds,
        'action_arguments': {
            'compare_cases': {'execution_ids': ['one to three supplied execution IDs']},
            'inspect_counterevidence': {'rule_id': 'supplied rule ID'},
            'propose_improvement': {'source_execution_id': execution['execution_id'],
                                    'parameters': 'one legal parameter combination'},
            'abstain': {},
        },
        'instruction': ('Assess this execution with its comparable Native pair and same-scope history. '
                        'execution_profile contains measured fetch/merge costs and result sizes when available. '
                        'Cite the current execution and identify the measured bottleneck your change addresses. '
                        'If Native was executed directly, its measured time is the reference. '
                        'Use tools if they can change the assessment. Treat proposed changes as hypotheses. '
                        'candidate_parameter_options excludes executed combinations and locally blocked plans. '
                        'Choose all five parameter values together from one listed option. '
                        'Propose one different parameter combination with evidence, or abstain with a short '
                        'assessment if further exploration is unwarranted or unavailable. '
                        'Do not propose a change solely because the parameter combination is untested.'),
    }


def build_learning_payload(scopes, displayed_observations, evidence_by_template, template_stats,
                           learning_task, displayed_rules, scope_statistics, *, compact_ids):
    payload = {'scopes': scopes,
               'observations': displayed_observations,
               'template_evidence_catalog': evidence_by_template,
               'template_statistics': template_stats,
               'learning_task': learning_task,
               'rules': displayed_rules,
               'scope_statistics': scope_statistics,
               'action_arguments': {
                   'compare_cases': {'execution_ids': ['at most 3 supplied execution IDs, all in ONE scope']},
                   'inspect_counterevidence': {'rule_id': 'supplied rule ID'},
                   'propose_rule': {'scope_key': 'supplied scope key',
                                    'preferred_template_keys': ['optional observed keys with improvement support'],
                                    'avoided_template_keys': ['optional observed keys with regression support']},
                   'revise_rule': {'scope_key': 'supplied scope key',
                                   'preferred_template_keys': ['optional observed keys with improvement support'],
                                   'avoided_template_keys': ['optional observed keys with regression support'],
                                   'rule_id': 'supplied rule ID', 'parent_version': 'current integer rule_version'},
                   'retire_rule': {'scope_key': 'supplied scope key',
                                   'rule_id': 'supplied rule ID', 'parent_version': 'current integer rule_version'},
                   'abstain': {}},
               'instruction': 'Assess learning_task using template_statistics and the original observations. '
                   'Return the response_contract required top-level fields, including action and arguments. '
                   'Use action_arguments fields only inside arguments; evidence_ids and reason stay at TOP LEVEL. '
                   'For rule operations cite at most three complete execution IDs from this ONE scope. '
                   'Copy ONE template key from template_evidence_catalog and cite only its evidence IDs. '
                   'Each proposal targets ONE template in ONE direction. A revision keeps the same target template '
                   'and replaces its direction/evidence; use a separate proposal for a different template. '
                   'Do not copy previous directions without cited evidence. '
                   'If that same claim already has a rule, revise its current rule_id and parent_version, or abstain. '
                   'A proposal/revision needs preferred_template_keys '
                   'for improvements or avoided_template_keys for regressions; omit the unused direction and never overlap them. '
                   'A pure avoidance rule is valid without any existing rule. It requires three degraded facts across '
                   'two query groups and BOTH recent-window median and total_relative_latency above 1.05; '
                   'the host also checks uncited facts. A high median alone cannot justify forbidding an action '
                   'that saves cumulative execution time. '
                   'Choose avoidance evidence_ids from the template_statistics degraded_evidence_ids, not the first three observations. '
                   'Relative latency above 1 is slower than Native; degraded means more than 5% slower. '
                   'Preferred rules require three comparable successes across two groups, median speedup above 1, '
                   'total_relative_latency below 1 and no regression, including the uncited recent window. '
                   'Scope aggregates alone do not prove every template. Use supplied comparable Native references only. '
                   'Use compare_cases with {"execution_ids":[...]} directly in arguments. Do not request SQL. '
                   'The final generation must use an allowed rule operation or abstain, with valid JSON and no further tools.'}
    if compact_ids:
        payload['compact_learning_ids'] = True
        payload['instruction'] = (
            'execution_ids and evidence_ids use E IDs; preferred_template_keys and avoided_template_keys use T IDs; '
            'rule_id and rule_ids use R IDs. Copy only IDs shown in this job. '
            + payload['instruction'])
    return payload
