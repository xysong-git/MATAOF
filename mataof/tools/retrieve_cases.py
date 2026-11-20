"""Retrieve scoped observations for the requested candidate plans."""

from mataof.prompts.plan_decision import candidate_observations


def retrieve_cases(store, scope, *, cutoff, plans, limit, ids_by_template, available_evidence):
    templates = {plan['template_key'] for plan in plans}
    found = store.recent_template_observations(scope, cutoff=cutoff)
    records = [r for r in found if r.get('template_key') in templates][-limit:]
    available_evidence.update((r['execution_id'], r) for r in records)
    return records, {
        'observations': candidate_observations(records, ids_by_template),
        'statistics': store.statistics(records),
    }
