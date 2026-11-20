"""Show the first subquery and result shape of a listed plan."""


def inspect_plan(plan, candidate_id):
    sql = (plan.get('subqueries') or [''])[0]
    return {
        'plan': {'candidate_id': candidate_id},
        'first_subquery_preview': sql[:600], 'preview_truncated': len(sql) > 600,
        'expected_column_count': len((plan.get('merge') or {}).get('expected_columns') or []),
    }
