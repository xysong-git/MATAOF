"""Compare disclosed execution facts within a single scope."""

from mataof.agents.learning_feedback.protocol import arguments, digest, strings


def compare_cases(store, args, *, cutoff, visible_records, labels, compact_ids):
    arguments(args, ('execution_ids',))
    ids = strings(args['execution_ids'])
    selected = store.observations(cutoff=cutoff, execution_ids=ids)
    if not set(ids) <= set(visible_records):
        raise ValueError('Comparison references undisclosed evidence')
    compared_scopes = {digest(r['scope']) for r in selected}
    if len(compared_scopes) != 1:
        raise ValueError('Comparison requires nonempty evidence from one scope')
    return {
        'scope_key': labels[next(iter(compared_scopes))],
        'execution_ids': [compact_ids.alias('E', key) for key in ids] if compact_ids else ids,
        'statistics': store.statistics(selected),
    }
