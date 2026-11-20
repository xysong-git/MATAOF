"""Ask the learning feedback agent to review a subset of the live catalog."""

import time

from mataof.prompts.plan_decision import candidate_ids_by_template
from mataof.runtime import AgentBus, AgentMessage


def request_review(feedback, *, plan_keys, question, identity, scope, summaries, catalog, ids_by_key,
                   calibration, rules, available_evidence, deadline, step, meta):
    bus = AgentBus()
    review_calls = []

    def handle_review(message):
        keys = message.payload['plan_keys']
        review_keys = {ids_by_key[key]: key for key in keys}
        review_templates = candidate_ids_by_template((catalog[key] for key in keys), ids_by_key)
        review_evidence = [r for r in available_evidence.values() if r.get('template_key') in review_templates]
        result = feedback.review(identity=identity, scope=scope,
            candidates=[p for p in summaries if p['candidate_id'] in review_keys],
            plan_keys_by_id=review_keys, ids_by_template=review_templates,
            calibration=calibration, rules=rules, records=review_evidence,
            timeout_s=max(.001, deadline-time.monotonic()), question=message.payload['question'])
        review_calls.extend(result['calls'])
        if result.get('action') is not None:
            meta['actions'].append({'role': 'learning_feedback_review', **result['action']})
        return {key: value for key, value in result.items() if key != 'calls'}

    bus.register('learning_feedback', handle_review)
    response = bus.send(AgentMessage(
        sender='optimization_decision', recipient='learning_feedback', intent='review_candidates',
        payload={'plan_keys': plan_keys, 'question': question, 'knowledge_version': identity['knowledge_version']},
        step=step))
    meta['llm_calls'].extend(review_calls)
    observation = {key: response.payload[key] for key in ('ok', 'review', 'error') if key in response.payload}
    if observation.get('ok'):
        review = dict(observation['review'])
        review['supported_candidate_ids'] = [ids_by_key[key] for key in review.pop('supported_plan_keys')]
        review['avoid_candidate_ids'] = [ids_by_key[key] for key in review.pop('avoid_plan_keys')]
        observation['review'] = review
    meta['bus'] = bus.trace
    return observation
