"""Plan-decision prompts and model-facing evidence descriptions."""

from mataof.agents.learning_feedback.protocol import (
    compact_analysis, compact_observation, compact_rule, compact_scope,
)


_EVIDENCE_DECISION_INSTRUCTION = (
    'baseline_candidate_id is the original SQL and the latency reference (1.0). '
    'Cite evidence_ids from the paired observations of any supported plan you commit.'
)
_PAIRED_TRIAL_INSTRUCTION = (
    'The original SQL is the timed reference. Candidates marked paired_trial '
    'are for justified experiments without claiming a speedup. '
    'Cite same-template pairs when using a supported plan. Consider observed regressions when '
    'choosing what to try. If needed, propose parameter combinations for compilation.'
)
CALIBRATION_PREFERENCE = (
    'Unconstrained candidates are displayed first, by increasing independent_relative_latency; lower is better, '
    'rank 1 is the lowest calibration prior, and Native is 1.0. Honor active avoidance before that prior; '
    'applicable observations or rules support another candidate. recent_paired_native summarizes comparable past '
    'facts in the current scope: ratios above 1 are slower than their Native reference; '
    'degraded_count counts regressions above 5%. These observations can contradict the '
    'calibration prior. total_relative_latency compares cumulative measured milliseconds; '
    'net_execution_savings_ms is the observed saving, not a prediction. '
    'A contested preference is refuted advice, never positive evidence for that candidate. '
    'An alternative to a prohibited action is not automatically faster: compare its own '
    'recent evidence with Native at 1.0 and explain any choice against measured losses. '
    'Neither summary predicts this SQL absolute cost. '
)
REFERENCE_CASES_INSTRUCTION = (
    ' Use reference_cases to choose or adjust trial candidates. '
    'Cite current-scope pairs to support a known improvement.'
)
REPLAN_INSTRUCTION = ' The previous plan failed. Choose a remaining plan or abstain.'
_IMPROVEMENT_INSTRUCTION = (
    ' Review the completed execution and the feedback suggestion. If the suggestion is worth testing and '
    'suggested_candidate_id is present, you may commit that candidate. If you choose parameters with no '
    'listed candidate, use propose_candidates and commit only a returned ID. You may also choose another '
    'listed executable plan. Only executable_candidate_ids may be committed; other listed candidates '
    'are references for inspection. If no further execution is justified, use finish_optimization. '
    'When paired_native_measured is true, the Native comparison is already available for this scope. '
    'Use finish_optimization to keep the best measured result, including Native if it was faster. '
    'Abstain selects Native for execution only when allowed. '
    'Do not repeat an executed plan. A suggestion is a trial hypothesis. '
    'A compiled suggested_candidate_id proves executability, not a performance benefit. '
    'Consider the measured bottleneck and the suggestion evidence; use finish_optimization when no justified '
    'new experiment remains instead of accepting a suggestion only because it has an ID.'
)


def candidate_ids_by_template(plans, ids_by_key):
    result = {}
    for plan in plans:
        result.setdefault(plan['template_key'], []).append(ids_by_key[plan['plan_key']])
    return result


def candidate_observations(records, ids_by_template):
    result = []
    for record in records:
        ids = ids_by_template.get(record.get('template_key'))
        if not ids:
            continue
        item = compact_observation(record, 'current_scope')
        item.pop('template_key')
        item['candidate_ids'] = ids
        # Candidate IDs and the surrounding scope already carry these labels.
        for key in ('plan_id', 'sequence', 'scope_key', 'effect'):
            item.pop(key, None)
        if item['reference'] is not None:
            item['reference'] = {key: item['reference'][key] for key in
                                 ('response_time_ms', 'count', 'comparable')}
        result.append(item)
    return result


def candidate_rules(rules, ids_by_template):
    result = []
    for rule in rules:
        if not any(ids_by_template.get(key) for key in
                   rule['preferred_template_keys'] + rule.get('avoided_template_keys', [])):
            continue
        item = compact_rule(rule, 'current_scope')
        item['rule_reference'] = rule['rule_id']+'@'+str(rule['rule_version'])
        for direction in ('preferred', 'avoided'):
            keys = item.pop(direction+'_template_keys')
            if direction == 'avoided':
                # Every currently selectable constrained candidate must be visible.
                keys = rule.get('avoided_template_keys') or []
                item['avoidances_truncated'] = False
            item[direction+'_candidate_ids'] = list(dict.fromkeys(
                candidate_id for key in keys
                for candidate_id in ids_by_template.get(key, [])))
        for stats in item['avoidance_statistics']:
            stats['candidate_ids'] = ids_by_template.get(stats.pop('template_key'), [])
        result.append(item)
    return result


def candidate_calibration(calibration, ids_by_template):
    profiles = []
    for profile in calibration['profiles']:
        item = dict(profile)
        ids = ids_by_template.get(item.pop('template_key'))
        if ids:
            profiles.append({**item, 'candidate_ids': ids})
    return {**calibration, 'profiles': profiles}


def build_rule_instruction(applicable_avoid_rule_ids, displayed_rules):
    rule_instruction = (
        'Active avoided_candidate_ids are learned constraints supported by verified paired evidence; '
        'do not commit those candidates. Select another listed candidate or abstain and cite the applicable rule_ids. '
        'Proposed or contested rules are advisory. Calibration does not override an active avoidance rule. '
        if applicable_avoid_rule_ids else '')
    if any(rule['status'] == 'active' and rule['preferred_candidate_ids']
           for rule in displayed_rules):
        rule_instruction += (
            'If an active preference is a reason for choosing one of its preferred_candidate_ids, '
            'copy its full rule_reference into the top-level rule_ids. '
            'If you choose independently, omit that preference citation. '
        )
    return rule_instruction


def build_decision_payload(query, analysis, scope, *, summaries, displayed_rules, observations,
                           displayed_calibration, rule_instruction, preference, generations,
                           required_rule_ids, require_evidence, trial_enabled, baseline_candidate_id,
                           proposal_options, improvement=False):
    payload = {
        'query': {
            'preview': query[:600],
            'preview_truncated': len(query) > 600,
        },
        'analysis': compact_analysis(analysis, query),
        'scopes': {'current_scope': compact_scope(scope)},
        'candidates': summaries,
        'rules': displayed_rules,
        'observations': observations,
        'calibration_evidence': displayed_calibration,
        'calibration_contract': 'relative template evidence only; not this SQL absolute latency; candidate absolute costs are unknown',
        'action_arguments': {
            'commit_plan': {'candidate_id': 'listed candidate ID'},
            'inspect_plan': {'candidate_id': 'listed candidate ID'},
            'retrieve_cases': {'candidate_ids': ['listed candidate IDs'], 'limit': 8},
            'request_review': {'candidate_ids': ['listed candidate IDs'], 'question': 'short question'},
            'abstain': {},
        },
        'instruction': (
            'Select a complete plan. ' + rule_instruction + preference +
            'Unknown cost is allowed but must remain unknown. '
            'In single mode use evidence yourself without a separate reviewer.'
        ),
    }
    if required_rule_ids:
        payload['required_rule_ids'] = required_rule_ids
    if require_evidence:
        payload['baseline_candidate_id'] = baseline_candidate_id
        if trial_enabled:
            payload['instruction'] = _PAIRED_TRIAL_INSTRUCTION
            if proposal_options:
                payload['candidate_parameter_options'] = proposal_options
                payload['action_arguments']['propose_candidates'] = {
                    'proposals': ['one or two combinations from candidate_parameter_options']}
        else:
            payload['instruction'] = _EVIDENCE_DECISION_INSTRUCTION

    terminal = 'commit_plan or abstain'
    if improvement:
        payload['instruction'] += _IMPROVEMENT_INSTRUCTION
        payload['action_arguments']['finish_optimization'] = {}
        terminal = 'commit_plan, abstain, or finish_optimization, as permitted by allowed_actions'
    payload['instruction'] += f' Use at most {generations} model actions. The last must be {terminal}.'
    return payload
