"""Deliver a completed execution to Agent 2 and return its improvement action."""

import math

from mataof.runtime import AgentBus, AgentMessage
from mataof.agents.learning_feedback.store import paired_native_comparison, paired_regression_evidence
from mataof.agents.learning_feedback.protocol import has_current_execution_timing


def propose_improvement(feedback, record, options, remaining_rounds, *, step, previous=None):
    bus = AgentBus()
    result = {}

    def handle_review(message):
        result.update(feedback.review_execution(record, options, message.payload['remaining_execution_rounds'],
                                                previous=previous))
        return {key: value for key, value in result.items() if key not in ('calls', 'actions')}

    bus.register('learning_feedback', handle_review)
    response = bus.send(AgentMessage(
        sender='optimization_decision', recipient='learning_feedback', intent='review_execution',
        payload={'execution_id': record['execution_id'], 'plan_key': record['plan_key'],
                 'remaining_execution_rounds': remaining_rounds}, step=step))
    if response.intent == 'error':
        result['error'] = response.meta['error']
    return {**result, 'bus': bus.trace}


def _is_counterevidence(record, *, include_performance=True):
    return (record.get('execution_status') in ('failed', 'timeout') or bool(record.get('fallback'))
            or record.get('equivalent') is False
            or (include_performance and bool((paired_native_comparison(record) or {}).get('degraded'))))



def _is_measured_native(record):
    latency = record.get('latency_ms')
    return (record['plan_id'] == 'baseline_single_df' and record['execution_status'] == 'success'
            and not record.get('fallback') and type(latency) in (int, float)
            and math.isfinite(latency) and latency > 0 and has_current_execution_timing(record))



def _query_regressions(cohorts, query_group):
    """Local exclusion for repeated losses on this SQL, without publishing a rule."""
    result = {}
    for template, pairs in cohorts.items():
        records = [r for r, _ in pairs if r.get('query_group') == query_group]
        stats = paired_regression_evidence(records, min_query_groups=1)
        if stats is not None:
            result[template] = {**stats, 'query_group': query_group,
                                'evidence_ids': [r['execution_id'] for r in records]}
    return result



def _improvement_options(options, compile_proposal, *, blocked, executed_plan_keys=(),
                         executed_parameters=None):
    """Keep the exact legal combinations that can produce a different admitted plan."""
    filtered, templates = [], set()
    for option in options:
        by_fetch = {}
        for parallel in option['parallelism']:
            fetches = []
            for fetch in option['fetch_size']:
                parameters = {**option, 'parallelism': parallel, 'fetch_size': fetch}
                if parameters == executed_parameters:
                    continue
                plan = compile_proposal(parameters)
                if (plan is None or plan['template_key'] in blocked
                        or plan['plan_key'] in executed_plan_keys):
                    continue
                fetches.append(fetch)
                templates.add(plan['template_key'])
            if fetches:
                by_fetch.setdefault(tuple(fetches), []).append(parallel)
        filtered.extend({**option, 'parallelism': parallels, 'fetch_size': list(fetches)}
                        for fetches, parallels in by_fetch.items())
    return filtered, templates



def deliver_execution(feedback, result, record, request, *, step):
    """Agent 1 delivers every completed attempt; Agent 2 chooses the review work."""
    bus = AgentBus()
    outcome = {}

    def handle(message):
        outcome['improvement'] = feedback.handle_execution(result, record, request, step=step)
        review = result['meta']['execution_reviews'][-1]
        return {'status': review['status'], 'skip_reason': review.get('skip_reason'),
                'improvement': outcome['improvement']}

    bus.register('learning_feedback', handle)
    response = bus.send(AgentMessage(
        sender='optimization_decision', recipient='learning_feedback', intent='execution_completed',
        payload={'execution_id': record['execution_id'], 'plan_key': record['plan_key']}, step=step))
    if response.intent == 'error':
        raise RuntimeError(response.meta['error'])
    return outcome['improvement'], bus.trace
