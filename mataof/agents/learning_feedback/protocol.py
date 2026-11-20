"""Small, strict JSON action protocol shared by the two LLM roles."""
from __future__ import annotations

import hashlib
import json
import math
import re


SCOPE_VERSION = 2
PERFORMANCE_EXECUTION_TIMING = 'df_complete_v1'
SCALE_BUCKETS = ('device_count_bucket', 'projection_count_bucket', 'time_span_bucket',
                 'window_interval_bucket', 'window_step_bucket')
DATANODE_SCOPE_KEYS = ('datanode_id', 'datanode_load_bucket', 'datanode_high_cpu_percent')


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON key')
        result[key] = value
    return result


def strings(value, *, maximum=64):
    if (not isinstance(value, list) or len(value) > maximum
            or any(not isinstance(x, str) or not x or len(x) > 256 for x in value)
            or len(set(value)) != len(value)):
        raise ValueError('Expected a bounded, distinct string list')
    return value


def arguments(value, required=(), optional=()):
    if (not isinstance(value, dict) or not set(required) <= set(value)
            or set(value)-set(required)-set(optional)):
        raise ValueError('Unknown or missing action arguments')
    return value


def parse_action(text, identity, allowed):
    if not isinstance(text, str) or len(text) > 32768:
        raise ValueError('Missing or oversized JSON action')
    def nonfinite(_):
        raise ValueError('Nonfinite JSON number')
    action = json.loads(text, object_pairs_hook=_pairs, parse_constant=nonfinite)
    required = {*identity, 'action', 'arguments'}
    optional = {'evidence_ids', 'rule_ids', 'reason'}
    if (not isinstance(action, dict) or not required <= set(action)
            or set(action)-required-optional):
        raise ValueError('Unknown or missing action fields')
    for key, value in identity.items():
        if type(action.get(key)) is not type(value) or action[key] != value:
            raise ValueError('Stale or mismatched action identity: '+key)
    if action['action'] not in allowed:
        raise ValueError('Action not allowed for this role/step')
    action['evidence_ids'] = strings(action.get('evidence_ids', []))
    action['rule_ids'] = strings(action.get('rule_ids', []))
    reason = action.get('reason', '')
    if not isinstance(reason, str) or len(reason) > 500:
        raise ValueError('Reason must be short text')
    action['reason'] = reason
    if not isinstance(action['arguments'], dict):
        raise ValueError('Arguments must be an object')
    return action


def _bucket(value):
    return (int(math.log2(max(1, value)))
            if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None)


def query_scope_features(analysis):
    from mataof.agents.optimization_decision.plans.sql import has_last
    from mataof.agents.query_analysis.features.base import full_reference, select_blocks, structural_flags
    from mataof.agents.query_analysis.parser import parse_query

    query = (analysis or {}).get('query') or ''
    if not query:
        return {}
    parsed = parse_query(query)
    blocks = select_blocks(parsed.ast)
    if not blocks:
        return {'parse_status': 'unknown'}
    qf = analysis.get('query_features') or {}
    agg, filters, time = (qf.get(key) or {} for key in ('aggregation', 'filter', 'time'))
    device = qf.get('device') or {}
    group = agg.get('group_by_details') or {}
    window = group.get('window') or {}
    order = parsed.ast.args.get('order')
    ordering = []
    for item in getattr(order, 'expressions', ()):
        ref = (full_reference(item.this) or '').lower()
        key = 'time' if ref.rsplit('.', 1)[-1] in ('time', 'timestamp') else (ref or item.this.key)
        ordering.append([key, 'desc' if item.args.get('desc') else 'asc'])
    dependencies = []
    for condition in filters.get('conditions', []):
        if condition['type'] == 'time':
            continue
        column = str(condition.get('column') or '').lower()
        dependencies.append([condition['type'], column.rsplit('.', 1)[-1] or None,
                             column.startswith('root.'), condition.get('operator')])
    projection = [expr.this if expr.key == 'alias' else expr for block in blocks for expr in block.expressions]
    # IoTDB tree paths use root.<database>.<devices/series>. The path distinguishes
    # data sources when the runtime has no dataset fingerprint configured.
    data_paths = sorted({'.'.join(path.split('.')[:2]) for path in device.get('device_paths', [])
                         if path.lower().startswith('root.') and '*' not in '.'.join(path.split('.')[:2])})
    return {
        'parse_status': 'parsed', 'ordering': ordering, 'group_by': group.get('type'),
        'group_columns': group.get('columns'), 'group_level': group.get('level'),
        'sliding_window': bool(window.get('sliding_step')),
        'window_step_bucket': _bucket(window.get('sliding_step_ms')),
        'filter_dependencies': dependencies, 'filter_combination': filters.get('combination'),
        'time_condition_form': time.get('time_condition_form'),
        'data_paths': data_paths,
        'aggregation_modifiers': sorted({name for row in agg.get('aggregation_functions', [])
                                         for name in ('distinct', 'nested_in_window') if row.get(name)}),
        'result_modifiers': sorted([key for key in ('limit', 'offset', 'having', 'distinct')
                                    if any(block.args.get(key) is not None for block in [parsed.ast, *blocks])]
                                   + [key for key, value in structural_flags(parsed.ast).items() if value]
                                   + (['align_by_device'] if parsed.align_by_device else [])
                                   + (['last'] if has_last(parsed.statement) else [])),
        'projection_count_bucket': _bucket(len(projection)) if projection and
                                    not any(expr.key == 'star' or (expr.key == 'column' and expr.this.key == 'star')
                                            for expr in projection) else None,
    }


def scope_of(context, analysis=None):
    """Exact scope first: model text cannot broaden an environment boundary."""
    context = context or {}
    result = {key: context.get(key) for key in (
        'database_state', 'system_state', 'query_family', 'query_shape',
        'output_contract', 'dataset_fingerprint', 'environment_fingerprint')}
    qf = (analysis or {}).get('query_features') or {}
    agg, filters = qf.get('aggregation') or {}, qf.get('filter') or {}
    dependencies = [str(c.get('column', '')) for c in filters.get('conditions', [])
                    if c.get('type') != 'time']
    window = (agg.get('group_by_details') or {}).get('window') or {}
    query = (analysis or {}).get('query') or ''
    projection = re.match(r'\s*SELECT\s+(.+?)\s+FROM\b', query, re.I | re.S)
    result['query_features'] = {
        'query_type': (analysis or {}).get('query_type'),
        'aggregation_functions': sorted({str(x.get('function')) for x in agg.get('aggregation_functions', [])}),
        'has_window': agg.get('has_window'), 'window_interval_bucket': _bucket(window.get('interval_ms')),
        'filter_types': {k: v for k, v in (filters.get('type_counts') or {}).items() if k != 'time'},
        'cross_device_filter': any(c.startswith('root.') for c in dependencies),
        'device_count_bucket': _bucket((qf.get('device') or {}).get('device_count')),
        'projection_count_bucket': _bucket(len(projection.group(1).split(','))) if projection else None,
        'time_span_bucket': _bucket((qf.get('time') or {}).get('time_span')),
    }
    if context.get('scope_version') == SCOPE_VERSION:
        result['scope_version'] = SCOPE_VERSION
        result['query_family'] = (analysis or {}).get('query_type') or 'unknown'
        start, end = window.get('start_time'), window.get('end_time')
        if isinstance(start, int) and isinstance(end, int):
            result['query_features']['time_span_bucket'] = _bucket(end-start)
        if not window:
            result['query_features']['window_interval_bucket'] = _bucket(
                (agg.get('group_by_details') or {}).get('interval_ms'))
        structure = context.get('query_scope_features')
        result['query_features'].update(query_scope_features(analysis) if structure is None else structure)
        result['system_state'] = {**(result['system_state'] or {})}
        result['system_state'].setdefault('datanode_load_bucket', 'unknown')
    from mataof.agents.optimization_decision.plans.descriptor import COMPILER_VERSION
    result['compiler_version'] = COMPILER_VERSION
    return result


def has_current_execution_timing(record):
    # Older df_complete_v1 facts recorded the version on the Native reference.
    reference = record.get('reference')
    timing = record.get('execution_timing') or (
        reference.get('execution_timing') if isinstance(reference, dict) else None)
    return timing == PERFORMANCE_EXECUTION_TIMING


def compact_observation(record, scope_label=None):
    """Bound model context; full observation remains immutable in the store."""
    result = {key: record.get(key) for key in (
        'execution_id', 'sequence', 'plan_id', 'template_key', 'execution_status',
        'latency_ms', 'equivalent', 'fallback', 'effect')}
    result['scope_key'] = scope_label or digest(record.get('scope'))
    result['query_group_label'] = str(record.get('query_group') or record.get('query_id') or '')[:12]
    reference = record.get('reference')
    current_timing = has_current_execution_timing(record)
    if not current_timing:
        result['latency_ms'] = None
    result['reference'] = ({k: reference.get(k) for k in
        ('source', 'plan_id', 'response_time_ms', 'count', 'scope', 'comparable')}
        if current_timing and isinstance(reference, dict)
        and reference.get('execution_timing') == PERFORMANCE_EXECUTION_TIMING else None)
    return result


def compact_scope(scope):
    """Display only: the host keeps the complete exact scope for validation."""
    database = scope.get('database_state') or {}
    features = scope.get('query_features')
    if scope.get('scope_version') == SCOPE_VERSION:
        # Keep the full structure in the store. These fields are enough for the
        # model to interpret the selected scope and paired performance data.
        features = {key: value for key, value in (features or {}).items()
                    if key not in ('filter_combination', 'filter_dependencies')}
    result = {'family': str(scope.get('query_family') or '').rsplit('/', 1)[-1],
            'shape': scope.get('query_shape'), 'output': scope.get('output_contract'),
            'scale': database.get('data_scale_level'), 'data_identity': digest(database)[:12],
            'system_identity': digest(scope.get('system_state'))[:12],
              'features': features, 'compiler': scope.get('compiler_version')}
    system = scope.get('system_state') or {}
    if 'datanode_load_bucket' in system:
        result['datanode_load_bucket'] = system['datanode_load_bucket']
        result['datanode_id'] = system.get('datanode_id')
    if 'scope_version' in scope:
        result['scope_version'] = scope['scope_version']
    if 'datanode_high_cpu_percent' in system:
        result['datanode_high_cpu_percent'] = system['datanode_high_cpu_percent']
    return result


def scope_with_datanode_load(context, load):
    state = {**(context.get('system_state') or {}), 'datanode_id': load['node_id'],
             'datanode_load_bucket': load['bucket']}
    return {**context, 'system_state': state, 'datanode_load': load}


def compact_datanode_load(load):
    return {'node_id': load['node_id'], 'bucket': load['bucket'],
            'cpu_percent': load.get('cpu_percent') if load['bucket'] != 'unknown' else None}


def compact_rule(rule, scope_label=None):
    stats = rule.get('computed_statistics') or {}
    if stats.get('execution_timing') != PERFORMANCE_EXECUTION_TIMING:
        stats = {}
    preferred = rule.get('preferred_template_keys') or []
    avoided = rule.get('avoided_template_keys') or []
    return {**{k: rule.get(k) for k in
            ('rule_id', 'rule_version', 'status', 'uncertainty', 'effective_after_sequence')},
            'scope_key': scope_label or digest(rule.get('scope')), 'preferred_template_keys': preferred[:3],
            'preferred_template_count': len(preferred), 'preferences_truncated': len(preferred) > 3,
            'avoided_template_keys': avoided[:3], 'avoided_template_count': len(avoided),
            'avoidances_truncated': len(avoided) > 3,
            'avoidance_statistics': [
                {'template_key': key, **recent}
                for key in avoided[:3]
                if (recent := (stats.get('by_avoided_template', {}).get(key) or {}).get('recent'))],
            'support_count': len(rule.get('supporting_execution_ids') or []),
            'counterevidence_count': len(rule.get('counterevidence_ids') or []),
            'statistics': {k: stats.get(k) for k in ('qualified_count', 'query_group_count',
                'native_reference_count', 'median_paired_native_speedup',
                'paired_native_degraded_count', 'paired_native_regression_tolerance',
                'total_relative_latency', 'net_execution_savings_ms')}}


def compact_analysis(analysis, query):
    qf = (analysis or {}).get('query_features') or {}
    time, device = qf.get('time') or {}, qf.get('device') or {}
    filters, agg = qf.get('filter') or {}, qf.get('aggregation') or {}
    conditions = [c for c in filters.get('conditions') or [] if c.get('type') != 'time']
    projection = re.match(r'\s*SELECT\s+(.+?)\s+FROM\b', query, re.I | re.S)
    order = re.search(r'\bORDER\s+BY\s+time(?:\s+(ASC|DESC))?', query, re.I)
    return {'query_type': (analysis or {}).get('query_type'),
            'analysis_confidence': (analysis or {}).get('analysis_confidence'),
            'time': {k: time.get(k) for k in ('start_time', 'end_time', 'time_span', 'range_level', 'time_condition_form')},
            'device_count': device.get('device_count'),
            'projection_count': len(projection.group(1).split(',')) if projection else None,
            'aggregation_functions': sorted({str(x.get('function')) for x in agg.get('aggregation_functions') or []}),
            'window': (agg.get('group_by_details') or {}).get('window'),
            'filter_type_counts': filters.get('type_counts'),
            'non_time_filter_count': len(conditions),
            'non_time_filters': [{k: str(c.get(k, ''))[:160] for k in ('column', 'operator', 'value')}
                                 for c in conditions[:4]],
            'filters_truncated': len(conditions) > 4,
            'order': (order.group(1) or 'ASC').upper() if order else None}


def compact_calibration(evidence, context, template_keys):
    evidence = evidence if isinstance(evidence, dict) else {}
    scale = str((context.get('database_state') or {}).get('data_scale_level') or '').removesuffix('_scale')
    family = str(context.get('query_family') or '').rsplit('/', 1)[-1].removesuffix('.sql')
    profiles = [p for p in evidence.get('profiles') or [] if isinstance(p, dict)
                and str(p.get('scale', '')).removesuffix('_scale') == scale
                and p.get('family') == family and p.get('template_key') in template_keys][:12]
    return {'profiles': [{k: p.get(k) for k in
            ('scale', 'family', 'template_key', 'relative_latency', 'samples', 'scope')} for p in profiles],
            'calibration_artifact_sha256': evidence.get('calibration_artifact_sha256'),
            'absolute_latency_transfer': 'NOT_ALLOWED',
            'scope': 'Matching family/scale and currently compiled templates; independent relative evidence only'}
