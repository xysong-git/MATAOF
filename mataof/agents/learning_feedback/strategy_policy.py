"""Agent 2's transferable, measured policies for existing execution strategies."""
from __future__ import annotations

import math
import statistics

from .protocol import DATANODE_SCOPE_KEYS, digest
from .store import paired_native_comparison
from mataof.agents.optimization_decision.plans.sql import order_by_direction, select_items


NUMERIC_FILTER_OPERATORS = ('eq', 'neq', 'gt', 'gte', 'lt', 'lte')
FEATURES = ('device_count', 'projection_count', 'output_columns', 'time_span_ms',
            'window_interval_ms', 'window_count', 'filter_count', 'load_bucket') + tuple(
                f'filter_{operator}_{stat}' for operator in NUMERIC_FILTER_OPERATORS
                for stat in ('count', 'min', 'max'))
PARAMETERS = ('partition', 'time_parts', 'device_parts', 'parallelism', 'fetch_size')
POLICY_SCHEMA_VERSION = 4
POLICY_SCORING_VERSION = 1
_STATE = ('__state__', '')


def _successful_pair_skip(record):
    return (record.get('execution_status') == 'success' and not record.get('fallback')
            and record.get('equivalent') is not False
            and record.get('paired_native_skip_reason') in (
                'verified_policy_reuse', 'native_pair_budget_exhausted'))


def learning_family(scope, analysis):
    """Share strategies by query semantics and environment, regardless of dataset name."""
    qf = analysis.get('query_features') or {}
    sf = scope.get('query_features') or {}
    agg, filters = qf.get('aggregation') or {}, qf.get('filter') or {}
    conditions = [c for c in filters.get('conditions', []) if c.get('type') != 'time']
    dependencies = sf.get('filter_dependencies')
    if dependencies is None:
        dependencies = [[c.get('type'), None, str(c.get('column', '')).startswith('root.'),
                         c.get('operator')] for c in conditions]
    group = agg.get('group_by_details') or {}
    state = scope.get('system_state') or {}
    ordering = sf.get('ordering')
    if ordering is None:
        direction = order_by_direction(analysis.get('query', ''))
        ordering = [['time', direction]] if direction in ('asc', 'desc') else []
    return {
        'query_shape': scope.get('query_shape'),
        'aggregation_functions': sf.get('aggregation_functions', sorted({
            f['function'] for f in agg.get('aggregation_functions', [])})),
        'ordering': [[('time' if name == 'time' else 'value'), direction]
                     for name, direction in ordering],
        'group_by': sf.get('group_by', group.get('type')),
        'sliding_window': sf.get('sliding_window', bool((group.get('window') or {}).get('sliding_step'))),
        'filter_structure': sorted({(str(kind), bool(full_path), str(operator))
                                    for kind, _, full_path, operator in dependencies}),
        'filter_combination': sf.get('filter_combination', filters.get('combination')),
        'aggregation_modifiers': sf.get('aggregation_modifiers', []),
        'result_modifiers': sf.get('result_modifiers', []),
        'database_state': {k: v for k, v in (scope.get('database_state') or {}).items()
                           if k != 'data_scale_level'},
        'system_state': {k: v for k, v in state.items() if k not in DATANODE_SCOPE_KEYS},
        'datanode_id': state.get('datanode_id'),
        **{key: scope.get(key) for key in ('environment_fingerprint',
                                          'output_contract', 'compiler_version')},
    }


def dataset_identity(scope, analysis):
    sf = scope.get('query_features') or {}
    device = (analysis.get('query_features') or {}).get('device') or {}
    paths = sf.get('data_paths', ['.'.join(path.split('.')[:2])
                   for path in device.get('device_paths', []) if path.startswith('root.')])
    return {'data_paths': sorted(set(paths)),
            'dataset_fingerprint': scope.get('dataset_fingerprint')}


def query_features(scope, analysis, load=None):
    """Only values available before execution may enter the learned conditions."""
    qf = analysis.get('query_features') or {}
    sf = scope.get('query_features') or {}
    agg, filters = qf.get('aggregation') or {}, qf.get('filter') or {}
    group = agg.get('group_by_details') or {}
    window = group.get('window') or {}
    span = (qf.get('time') or {}).get('time_span')
    if window.get('start_time') is not None and window.get('end_time') is not None:
        span = window['end_time'] - window['start_time']
    interval = window.get('interval_ms', group.get('interval_ms'))
    step = window.get('sliding_step_ms') or interval
    items = select_items(analysis.get('query', ''))
    projections = len(items) if items is not None else None
    devices = (qf.get('device') or {}).get('device_count')
    load = load or {}
    bucket = load.get('bucket', (scope.get('system_state') or {}).get('datanode_load_bucket'))
    values = {
        'device_count': devices, 'projection_count': projections,
        'output_columns': devices * projections if devices is not None and projections is not None else None,
        'time_span_ms': span, 'window_interval_ms': interval,
        'window_count': span / step if span is not None and step else None,
        'filter_count': sum(c.get('type') != 'time' for c in filters.get('conditions', []))
                        if 'conditions' in filters else sum((sf.get('filter_types') or {}).values()),
        'load_bucket': {'low': 0, 'high': 1}.get(bucket),
    }
    thresholds = {operator: [] for operator in NUMERIC_FILTER_OPERATORS}
    for condition in filters.get('conditions', []):
        operator = condition.get('operator')
        if condition.get('type') == 'time' or operator not in thresholds:
            continue
        try:
            value = float(condition.get('value'))
        except (TypeError, ValueError):
            continue  # Column expressions and string literals have no numeric threshold.
        if math.isfinite(value):
            thresholds[operator].append(value)
    for operator, numbers in thresholds.items():
        values.update({f'filter_{operator}_count': len(numbers),
                       f'filter_{operator}_min': min(numbers) if numbers else None,
                       f'filter_{operator}_max': max(numbers) if numbers else None})
    return {key: float(value) if type(value) in (int, float) and math.isfinite(value) else -1.0
            for key, value in values.items()}


def _leaf_summary(rows):
    groups = [group for _, group in rows]
    samples = [sample for group in groups for sample in group['samples']]
    weights = [group['summary']['weight'] for group in groups]
    total_weight = sum(weights)
    predicted = sum(weight * ratio for weight, (ratio, _) in zip(weights, rows)) / total_weight
    dispersion = sum(weight * abs(ratio - predicted)
                     for weight, (ratio, _) in zip(weights, rows)) / total_weight
    datasets = {digest(group['dataset']): group['dataset'] for group in groups}
    return {
        'predicted_ratio': predicted, 'ratio_dispersion': dispersion,
        'selection_ratio': predicted + dispersion,
        'query_group_count': len({(digest(group['dataset']), group['query_group']) for group in groups}),
        'paired_samples': len(samples),
        'evidence_ids': [sample['execution_id'] for sample in samples],
        'observed_ms': sum(sample['observed_ms'] for sample in samples),
        'native_ms': sum(sample['native_ms'] for sample in samples),
        'source_datasets': [datasets[key] for key in sorted(datasets)],
    }


def _summarize_group(group):
    samples = group['samples']
    native_ms = sum(s['native_ms'] for s in samples)
    return {
        'features': [statistics.mean(s['features'][name] for s in samples) for name in FEATURES],
        'ratio': sum(s['observed_ms'] for s in samples) / native_ms,
        # Repeating one SQL does not increase its influence on the learned choice.
        'weight': native_ms / len(samples),
    }


def _fit(policy, *, reuse_summaries=False):
    """Fit one row per SQL/load group; reuse summaries only after explicit invalidation."""
    from sklearn.tree import DecisionTreeRegressor

    rows = []
    for group in policy['groups'].values():
        if not reuse_summaries or 'weight' not in group.get('summary', {}):
            group['summary'] = _summarize_group(group)
        summary = group['summary']
        rows.append((summary['features'], summary['ratio'], group))
    estimator = DecisionTreeRegressor(max_depth=3, min_samples_leaf=2, random_state=0)
    estimator.fit([row[0] for row in rows], [row[1] for row in rows],
                  sample_weight=[row[2]['summary']['weight'] for row in rows])
    tree = estimator.tree_
    leaves = {}
    for leaf, (_, ratio, group) in zip(estimator.apply([row[0] for row in rows]), rows):
        leaves.setdefault(int(leaf), []).append((ratio, group))
    nodes = []
    for index in range(tree.node_count):
        node = {'feature': int(tree.feature[index]), 'threshold': float(tree.threshold[index]),
                'left': int(tree.children_left[index]), 'right': int(tree.children_right[index]),
                'predicted_ratio': float(tree.value[index, 0, 0])}
        if index in leaves:
            node.update(_leaf_summary(leaves[index]))
            by_dataset = {}
            for ratio, group in leaves[index]:
                by_dataset.setdefault(digest(group['dataset']), []).append((ratio, group))
            node['dataset_estimates'] = {key: _leaf_summary(rows) for key, rows in by_dataset.items()}
        nodes.append(node)
    policy['nodes'] = nodes


class StrategyPolicy:
    def __init__(self, store, *, frozen=False):
        self.store = store
        self.frozen = frozen
        persisted = store.load_strategy_policies()
        state = persisted.pop(_STATE, {})
        if (persisted or state) and state.get('schema_version') != POLICY_SCHEMA_VERSION:
            if not frozen:
                store.clear_strategy_policies()
            persisted, state = {}, {}
        self.policies = persisted
        self.sequence = state.get('sequence', 0)
        self.boundary_ids = set(state.get('execution_ids', []))
        self.local_attempts = state.get('local_attempts', {})
        if not frozen and persisted and state.get('scoring_version') != POLICY_SCORING_VERSION:
            for policy in self.policies.values():
                _fit(policy, reuse_summaries=True)
            self.store.save_strategy_policies({
                **self.policies, _STATE: {**state, 'scoring_version': POLICY_SCORING_VERSION},
            })

    def _consume(self, records, *, persist):
        changed = set()
        advanced = False
        for record in records:
            sequence, execution_id = record['sequence'], record['execution_id']
            if sequence == self.sequence and execution_id in self.boundary_ids:
                continue
            advanced = True
            if sequence != self.sequence:
                self.sequence, self.boundary_ids = sequence, set()
            self.boundary_ids.add(execution_id)
            if record.get('plan_id') in (None, 'baseline_single_df') or _successful_pair_skip(record):
                continue
            scope, analysis = record['scope'], record.get('analysis') or {}
            family = learning_family(scope, analysis)
            dataset = dataset_identity(scope, analysis)
            load = (record.get('datanode_load') or {}).get('plan_before') or {}
            features = query_features(scope, analysis, load)
            attempt_key = digest([family, dataset, features['load_bucket']])
            self.local_attempts.setdefault(attempt_key, execution_id)
            pair = paired_native_comparison(record)
            params = record.get('plan_parameters')
            if params:
                parameters = {name: params[name] for name in PARAMETERS}
                if pair is None:
                    parameter_attempt = digest([family, dataset, features['load_bucket'], parameters])
                    self.local_attempts.setdefault(parameter_attempt,
                                                   {'execution_id': execution_id, 'sequence': sequence})
            if pair is None or not params:
                continue
            key = (digest(family), digest(parameters))
            policy = self.policies.setdefault(key, {'family': family, 'parameters': parameters,
                                                     'groups': {}, 'nodes': []})
            query_group = record.get('query_group') or record['query_id']
            group_key = digest([dataset, query_group, features['load_bucket']])
            group = policy['groups'].setdefault(group_key, {'query_group': query_group,
                                                           'dataset': dataset, 'samples': []})
            group['samples'].append({'execution_id': execution_id, 'sequence': sequence,
                                     'features': features, **{name: pair[name] for name in ('observed_ms', 'native_ms')}})
            group['samples'] = group['samples'][-16:]
            group.pop('summary', None)
            policy['updated_sequence'] = sequence
            changed.add(key)
        for key in changed:
            _fit(self.policies[key], reuse_summaries=True)
        if persist and advanced:
            self.store.save_strategy_policies({
                **{key: self.policies[key] for key in changed},
                _STATE: {'schema_version': POLICY_SCHEMA_VERSION,
                         'scoring_version': POLICY_SCORING_VERSION, 'sequence': self.sequence,
                         'local_attempts': self.local_attempts,
                         'execution_ids': sorted(self.boundary_ids)},
            })
        return changed

    def _sync(self, cutoff):
        return self._consume(self.store.strategy_observations(since=self.sequence, cutoff=cutoff), persist=True)

    def update(self, record):
        changed = self._sync(record['sequence'])
        return {'updated_policies': len(changed), 'updated_sequence': self.sequence}

    def recommend(self, scope, analysis, *, cutoff, load=None):
        if self.frozen:
            return self._recommend(scope, analysis, load)
        if cutoff < self.sequence:
            # A historical decision must not read a model fitted on later facts.
            historical = object.__new__(StrategyPolicy)
            historical.store, historical.policies = self.store, {}
            historical.sequence, historical.boundary_ids = 0, set()
            historical.local_attempts = {}
            historical._consume(self.store.strategy_observations(since=0, cutoff=cutoff), persist=False)
            return historical._recommend(scope, analysis, load)
        self._sync(cutoff)
        return self._recommend(scope, analysis, load)

    def trial_coverage(self, scope, analysis, *, cutoff, parameters, query_group, load=None):
        """Read per-parameter trial progress across SQLs in the same dataset and load."""
        policies = self.policies
        attempts = self.local_attempts
        if not self.frozen and cutoff < self.sequence:
            historical = object.__new__(StrategyPolicy)
            historical.store, historical.policies = self.store, {}
            historical.sequence, historical.boundary_ids = 0, set()
            historical.local_attempts = {}
            historical._consume(self.store.strategy_observations(since=0, cutoff=cutoff), persist=False)
            policies = historical.policies
            attempts = historical.local_attempts
        family = learning_family(scope, analysis)
        family_key = digest(family)
        dataset = dataset_identity(scope, analysis)
        bucket = query_features(scope, analysis, load)['load_bucket']
        coverage = {}
        missing_attempts = set()
        for params in parameters:
            strategy_key = digest(params)
            policy = policies.get((family_key, strategy_key))
            count = query_count = 0
            observed_ms = native_ms = 0.0
            query_groups = set()
            for group in policy['groups'].values() if policy is not None else ():
                if group['dataset'] != dataset:
                    continue
                samples = [sample for sample in group['samples']
                           if sample['sequence'] <= cutoff and sample['features']['load_bucket'] == bucket]
                if not samples:
                    continue
                count += len(samples)
                observed_ms += sum(sample['observed_ms'] for sample in samples)
                native_ms += sum(sample['native_ms'] for sample in samples)
                query_groups.add(group['query_group'])
                if group['query_group'] == query_group:
                    query_count += len(samples)
            attempt = attempts.get(digest([family, dataset, bucket, params]))
            coverage[strategy_key] = {'paired_samples': count,
                                      'query_group_count': len(query_groups), 'query_samples': query_count,
                                      'observed_ms': observed_ms, 'native_ms': native_ms,
                                      'total_relative_latency': observed_ms / native_ms if count else None,
                                      'attempted_without_pair': attempt is not None
                                      and attempt['sequence'] <= cutoff}
            if count == 0 and attempt is None:
                missing_attempts.add(strategy_key)
        legacy_attempt = attempts.get(digest([family, dataset, bucket]))
        if missing_attempts and legacy_attempt is not None:
            # Older snapshots only remember the first family-level attempt.
            record = self.store.observations(cutoff=max(self.sequence, cutoff),
                                             execution_ids=[legacy_attempt])[0]
            if (record['sequence'] <= cutoff and record.get('plan_parameters')
                    and not _successful_pair_skip(record)
                    and paired_native_comparison(record) is None):
                key = digest({name: record['plan_parameters'][name] for name in PARAMETERS})
                if key in missing_attempts:
                    coverage[key]['attempted_without_pair'] = True
        return coverage

    def _recommend(self, scope, analysis, load):
        family = learning_family(scope, analysis)
        family_key = digest(family)
        dataset = dataset_identity(scope, analysis)
        dataset_key = digest(dataset)
        features = query_features(scope, analysis, load)
        local_trial_execution_id = self.local_attempts.get(
            digest([family, dataset, features['load_bucket']]))
        recommendations = []
        for (family, strategy), policy in self.policies.items():
            if family != family_key:
                continue
            index, conditions = 0, []
            while policy['nodes'][index]['left'] != -1:
                node = policy['nodes'][index]
                name = FEATURES[node['feature']]
                left = features[name] <= node['threshold']
                conditions.append({'feature': name, 'operator': '<=' if left else '>',
                                   'threshold': node['threshold'], 'value': features[name]})
                index = node['left'] if left else node['right']
            leaf = policy['nodes'][index]
            local = leaf['dataset_estimates'].get(dataset_key)
            if leaf['query_group_count'] < 2 or leaf['paired_samples'] < 3:
                if local is None:
                    continue
                groups = policy['groups'].values()
                if (len({(digest(group['dataset']), group['query_group']) for group in groups}) < 2
                        or sum(len(group['samples']) for group in groups) < 3):
                    continue
            # Once a strategy has cross-SQL support, current-dataset measurements
            # remain usable after a split and take precedence, including the first loss.
            estimate = local if local is not None else leaf
            recommendations.append({
                'family_key': family, 'strategy_key': strategy, 'parameters': dict(policy['parameters']),
                'updated_sequence': policy['updated_sequence'], 'feature_values': features,
                'conditions': conditions,
                'experience_source': 'dataset' if local is not None else 'shared',
                'target_dataset': dataset,
                'local_trial_seen': local_trial_execution_id is not None,
                'local_trial_execution_id': local_trial_execution_id,
                **{key: estimate[key] for key in ('predicted_ratio', 'ratio_dispersion', 'selection_ratio',
                                                 'evidence_ids', 'query_group_count', 'paired_samples',
                                                 'source_datasets')},
            })
        return sorted(recommendations, key=lambda item: (item['selection_ratio'], item['strategy_key']))
