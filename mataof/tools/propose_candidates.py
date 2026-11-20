"""Compile parameter proposals into a bounded catalog of exact plans."""


def add_candidate(plans, plan, limit, protected):
    if any(p['plan_key'] == plan['plan_key'] for p in plans):
        return plans
    if len(plans) < limit:
        return [*plans, plan]
    for index in range(len(plans)-1, -1, -1):
        if plans[index]['family'] != 'baseline' and plans[index]['template_key'] not in protected:
            return [*plans[:index], *plans[index+1:], plan]
    return plans


def propose_candidates(proposals, *, plans, ids_by_key, compile_proposal, candidate_limit, protected, blocked):
    replacements = protected.copy()
    compiled = []
    for proposal in proposals:
        candidate = compile_proposal(proposal)
        if candidate is None or candidate['template_key'] in blocked:
            continue
        plans = add_candidate(plans, candidate, candidate_limit, replacements)
        if any(p['plan_key'] == candidate['plan_key'] for p in plans):
            compiled.append(candidate['plan_key'])
            replacements.add(candidate['template_key'])

    catalog = {plan['plan_key']: plan for plan in plans}
    # Retained candidates keep their IDs. Evicted IDs are never reused.
    next_id = max(int(value[1:]) for value in ids_by_key.values()) + 1
    ids_by_key = {key: value for key, value in ids_by_key.items() if key in catalog}
    for key in catalog:
        if key not in ids_by_key:
            ids_by_key[key] = f'P{next_id:02d}'
            next_id += 1
    return plans, catalog, ids_by_key, {
        'compiled_candidate_ids': list(dict.fromkeys(ids_by_key[key] for key in compiled)),
        'rejected_or_unlisted': len(proposals) - len(compiled),
    }
