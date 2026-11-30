"""Independent SQLite observations and immutable, versioned rule events.

This store does not modify the existing KM execution facts. Observation IDs are
supplied by the caller after execution; duplicate identical submissions are
idempotent, conflicting duplicates and future evidence fail explicitly.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import sqlite3
import statistics
import threading

from .protocol import (
    DATANODE_SCOPE_KEYS, PERFORMANCE_EXECUTION_TIMING, SCALE_BUCKETS, SCOPE_VERSION,
    canonical, digest, has_current_execution_timing, scope_of, strings,
)


PAIRED_NATIVE_REGRESSION_TOLERANCE = 0.05
_CURRENT_EVIDENCE_SQL = """(
    COALESCE(json_extract(payload, '$.execution_timing'),
             json_extract(payload, '$.reference.execution_timing'))=?
    OR json_extract(payload, '$.execution_status') IN ('failed', 'timeout')
    OR json_extract(payload, '$.fallback')=1
    OR json_extract(payload, '$.equivalent')=0
)"""


def paired_native_comparison(record):
    """Derived comparison only; ordinary historical effect labels are not pairs."""
    ref, latency = record.get('reference'), record.get('latency_ms')
    if (record.get('execution_status') != 'success' or record.get('fallback')
            or record.get('equivalent') is not True
            or record.get('plan_id') == 'baseline_single_df'
            or not isinstance(ref, dict) or ref.get('plan_id') != 'baseline_single_df'
            or ref.get('comparable') is not True
            or not has_current_execution_timing(record)
            or ref.get('execution_timing') != PERFORMANCE_EXECUTION_TIMING):
        return None
    native, count = ref.get('response_time_ms'), ref.get('count')
    if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0
           for v in (latency, native, count)):
        return None
    if count < 1:
        return None
    return {'observed_ms': latency, 'native_ms': native, 'speedup': native/latency,
            'latency_ratio': latency/native,
            'degraded': latency > native*(1+PAIRED_NATIVE_REGRESSION_TOLERANCE)}


def paired_latency_totals(comparisons):
    """Aggregate the measured milliseconds, without weighting short queries equally."""
    observed = sum(c['observed_ms'] for c in comparisons)
    native = sum(c['native_ms'] for c in comparisons)
    return {'paired_observed_ms': observed, 'paired_native_ms': native,
            'total_relative_latency': observed/native if native else None,
            'net_execution_savings_ms': native-observed}


def paired_regression_evidence(records, *, min_query_groups=2):
    """Qualified negative evidence for one template, including every valid pair."""
    pairs = [(record, comparison) for record in records
             if (comparison := paired_native_comparison(record)) is not None]
    degraded = [(record, comparison) for record, comparison in pairs if comparison['degraded']]
    groups = {record.get('query_group') or record['query_id'] for record, _ in degraded}
    if len(degraded) < 3 or len(groups) < min_query_groups:
        return None
    ratio = statistics.median(comparison['latency_ratio'] for _, comparison in pairs)
    totals = paired_latency_totals([comparison for _, comparison in pairs])
    if (ratio <= 1 + PAIRED_NATIVE_REGRESSION_TOLERANCE
            or totals['total_relative_latency'] <= 1 + PAIRED_NATIVE_REGRESSION_TOLERANCE):
        return None
    return {'matched_facts': len(pairs), 'degraded_facts': len(degraded),
            'distinct_query_groups': len(groups), 'median_relative_latency': ratio, **totals}


def paired_improvement_evidence(records, *, min_query_groups=2):
    """Positive support must cover the entire visible template cohort, not selected wins."""
    pairs = [(r, c) for r in records if (c := paired_native_comparison(r)) is not None]
    groups = {r.get('query_group') or r['query_id'] for r, _ in pairs}
    if len(pairs) < 3 or len(groups) < min_query_groups:
        return None
    if any(r.get('execution_status') != 'success' or r.get('fallback')
           or r.get('equivalent') is False for r in records):
        return None
    ratios = [c['latency_ratio'] for _, c in pairs]
    totals = paired_latency_totals([c for _, c in pairs])
    if (any(c['degraded'] for _, c in pairs) or statistics.median(ratios) >= 1
            or totals['total_relative_latency'] >= 1):
        return None
    return {'matched_facts': len(pairs), 'distinct_query_groups': len(groups),
            'median_relative_latency': statistics.median(ratios), **totals}


class RuleStore:
    def __init__(self, path=None, *, wal=False):
        self.path = str(path) if path is not None else ':memory:'
        if path is not None:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        if wal:
            self._conn.execute('PRAGMA journal_mode=WAL')
        self._conn.execute('PRAGMA synchronous=FULL')
        self._conn.executescript('''
            CREATE TABLE IF NOT EXISTS observations (
                execution_id TEXT PRIMARY KEY, sequence INTEGER NOT NULL,
                scope_key TEXT NOT NULL, payload TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS observation_scope ON observations(scope_key,sequence);
            CREATE INDEX IF NOT EXISTS observation_template_window ON observations(
                scope_key, json_extract(payload, '$.template_key'), sequence DESC, execution_id DESC);
            CREATE INDEX IF NOT EXISTS observation_query_template_window ON observations(
                scope_key, json_extract(payload, '$.query_group'),
                json_extract(payload, '$.template_key'), sequence DESC, execution_id DESC);
            CREATE TABLE IF NOT EXISTS rule_events (
                event_id TEXT PRIMARY KEY, knowledge_version INTEGER UNIQUE NOT NULL,
                rule_id TEXT NOT NULL, rule_version INTEGER NOT NULL,
                effective_after_sequence INTEGER NOT NULL, payload TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS rules_version ON rule_events(rule_id,knowledge_version);
            CREATE TABLE IF NOT EXISTS strategy_policies (
                family_key TEXT NOT NULL, strategy_key TEXT NOT NULL, payload TEXT NOT NULL,
                PRIMARY KEY (family_key, strategy_key));
            CREATE INDEX IF NOT EXISTS observation_sequence ON observations(sequence);
        ''')
        self._conn.commit()

    def close(self):
        with self._lock:
            self._conn.close()

    def load_strategy_policies(self):
        with self._lock:
            rows = self._conn.execute('SELECT family_key, strategy_key, payload FROM strategy_policies').fetchall()
        return {(family, strategy): json.loads(payload) for family, strategy, payload in rows}

    def save_strategy_policies(self, policies):
        with self._lock:
            self._conn.executemany('INSERT OR REPLACE INTO strategy_policies VALUES (?,?,?)',
                                  [(family, strategy, canonical(payload))
                                   for (family, strategy), payload in policies.items()])
            self._conn.commit()

    def clear_strategy_policies(self):
        with self._lock:
            self._conn.execute('DELETE FROM strategy_policies')
            self._conn.commit()

    def strategy_observations(self, *, since, cutoff):
        """Include the boundary sequence: a query can have multiple attempts."""
        with self._lock:
            rows = self._conn.execute('SELECT payload FROM observations WHERE sequence>=? AND sequence<=? '
                                      'ORDER BY sequence, execution_id', (since, cutoff)).fetchall()
        return [json.loads(payload) for payload, in rows]

    @property
    def version(self):
        with self._lock:
            return self._conn.execute('SELECT COALESCE(MAX(knowledge_version),0) FROM rule_events').fetchone()[0]

    @property
    def max_sequence(self):
        with self._lock:
            return self._conn.execute('SELECT COALESCE(MAX(sequence),0) FROM observations').fetchone()[0]

    def add_observation(self, observation):
        obj = copy.deepcopy(observation)
        execution_id = obj.get('execution_id')
        sequence = obj.get('sequence')
        if (not isinstance(execution_id, str) or not execution_id
                or type(sequence) is not int or sequence < 1
                or not isinstance(obj.get('scope'), dict)):
            raise ValueError('Observation requires execution_id, positive sequence and scope')
        for key in ('latency_ms',):
            value = obj.get(key)
            if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
                raise ValueError('Invalid observed latency')
        payload = canonical(obj)
        with self._lock:
            old = self._conn.execute('SELECT payload FROM observations WHERE execution_id=?', (execution_id,)).fetchone()
            if old:
                if old[0] != payload:
                    raise ValueError('Conflicting duplicate execution identity')
                return False
            try:
                self._conn.execute('INSERT INTO observations VALUES (?,?,?,?)',
                                   (execution_id, sequence, digest(obj['scope']), payload))
                self._conn.commit()
            except sqlite3.DatabaseError:
                self._conn.rollback()
                raise
        return True

    def observations(self, scope=None, *, cutoff, execution_ids=None, limit=64):
        if type(cutoff) is not int or cutoff < 0:
            raise ValueError('Invalid observation cutoff')
        if type(limit) is not int or not 1 <= limit <= 256:
            raise ValueError('Invalid observation limit')
        where, args = ['sequence<=?'], [cutoff]
        if scope is not None:
            where.append('scope_key=?')
            args.append(digest(scope))
        if execution_ids is not None:
            execution_ids = strings(execution_ids, maximum=256)
            if not execution_ids:
                return []
            where.append('execution_id IN ('+','.join('?' for _ in execution_ids)+')')
            args.extend(execution_ids)
        sql = 'SELECT payload FROM observations WHERE '+' AND '.join(where)+' ORDER BY sequence DESC,execution_id LIMIT ?'
        with self._lock:
            rows = self._conn.execute(sql, (*args, limit)).fetchall()
        result = [json.loads(r[0]) for r in reversed(rows)]
        if execution_ids is not None and {r['execution_id'] for r in result} != set(execution_ids):
            raise ValueError('Evidence missing, outside scope, or after cutoff')
        return result

    def recent_template_observations(self, scope, *, cutoff, query_group=None):
        """Use one per-template window for decisions, learning and publication."""
        where = ['scope_key=?', 'sequence<=?']
        args = [digest(scope), cutoff]
        index = 'observation_template_window'
        if query_group is not None:
            where.append("json_extract(payload, '$.query_group')=?")
            args.append(query_group)
            index = 'observation_query_template_window'
        source = ' FROM observations INDEXED BY '+index+' WHERE '+' AND '.join(where)
        with self._lock:
            templates = self._conn.execute(
                "SELECT DISTINCT json_extract(payload, '$.template_key')"+source, args).fetchall()
            rows = []
            for template, in templates:
                rows.extend(self._conn.execute(
                    'SELECT payload'+source+" AND json_extract(payload, '$.template_key') IS ? AND "
                    +_CURRENT_EVIDENCE_SQL+' ORDER BY sequence DESC, execution_id DESC LIMIT 16',
                    (*args, template, PERFORMANCE_EXECUTION_TIMING)).fetchall())
        return sorted((json.loads(payload) for payload, in rows),
                      key=lambda record: (record['sequence'], record['execution_id']))

    def recent_query_observations(self, scope, query_group, *, cutoff):
        return self.recent_template_observations(scope, cutoff=cutoff, query_group=query_group)

    def recent_paired_observations(self, scope, *, cutoff):
        return [record for record in self.recent_template_observations(scope, cutoff=cutoff)
                if paired_native_comparison(record) is not None]

    def latest_native_decision(self, scope, query_group, *, cutoff):
        """Safety fallbacks do not supersede an explicit model choice of Native."""
        with self._lock:
            rows = self._conn.execute("""
                SELECT payload FROM observations WHERE scope_key=? AND sequence<=?
                    AND json_extract(payload, '$.query_group')=?
                    AND json_extract(payload, '$.plan_id')='baseline_single_df'
                    AND json_extract(payload, '$.decision_source') IN ('llm_plan', 'query_native_reuse')
                    AND json_extract(payload, '$.execution_status')='success'
                    AND COALESCE(json_extract(payload, '$.fallback'), 0)=0
                    AND COALESCE(json_extract(payload, '$.execution_timing'),
                                 json_extract(payload, '$.reference.execution_timing'))=?
                ORDER BY sequence DESC, execution_id DESC LIMIT 1
            """, (digest(scope), cutoff, query_group, PERFORMANCE_EXECUTION_TIMING)).fetchall()
        return json.loads(rows[0][0]) if rows else None

    def reference_cases(self, current_scope, *, cutoff, limit=3):
        """Summarize past scope/template groups for exploration, without exposing evidence IDs."""
        current_features = current_scope.get('query_features') or {}
        if current_features.get('parse_status') != 'parsed':
            return []
        environment_keys = ('database_state', 'dataset_fingerprint', 'environment_fingerprint',
                            'output_contract', 'compiler_version')

        def structure(scope):
            return {key: value for key, value in (scope.get('query_features') or {}).items()
                    if key not in SCALE_BUCKETS}

        def load_scope(scope):
            state = scope.get('system_state') or {}
            return {key: state[key] for key in DATANODE_SCOPE_KEYS if key in state}

        def environment_state(scope):
            return {key: value for key, value in (scope.get('system_state') or {}).items()
                    if key not in DATANODE_SCOPE_KEYS}

        current_structure = structure(current_scope)
        current_load = load_scope(current_scope)
        current_environment = environment_state(current_scope)
        current_key = digest(current_scope)
        with self._lock:
            rows = self._conn.execute('''
                SELECT scope_key, payload FROM observations
                WHERE sequence<=? AND scope_key<>?
                  AND json_extract(payload, '$.scope.query_shape') IS ?
                  AND json_extract(payload, '$.scope.query_features.query_type') IS ?
                  AND json_extract(payload, '$.plan_id') <> 'baseline_single_df'
                  AND json_extract(payload, '$.template_key') IS NOT NULL
                  AND '''+_CURRENT_EVIDENCE_SQL+'''
                ORDER BY sequence DESC, execution_id DESC
                ''', (cutoff, current_key, current_scope.get('query_shape'), current_features['query_type'],
                      PERFORMANCE_EXECUTION_TIMING))
            scopes, groups, legacy_scopes = {}, {}, {}
            for key, payload in rows:
                record = json.loads(payload)
                original = record['scope']
                if any(original.get(field) != current_scope.get(field) for field in environment_keys):
                    continue
                if environment_state(original) != current_environment:
                    continue
                scope = original
                if original.get('scope_version') != SCOPE_VERSION:
                    # A legacy scope can contain different SQL structures.
                    analysis = record.get('analysis') or {}
                    legacy_key = (key, analysis.get('query'))
                    if legacy_key not in legacy_scopes:
                        legacy_scopes[legacy_key] = scope_of({**original, 'scope_version': SCOPE_VERSION}, analysis)
                    scope = legacy_scopes[legacy_key]
                    key = (key, digest(scope))
                if key not in scopes:
                    scopes[key] = scope if structure(scope) == current_structure else None
                if scopes[key] is not None:
                    group = groups.setdefault((key, record['template_key']), [])
                    if len(group) < 16:
                        group.append(record)

        cases = []
        for (key, template), records in groups.items():
            history_scope = scopes[key]
            history_load = load_scope(history_scope)
            dimensions = {name: history_scope['query_features'].get(name) for name in SCALE_BUCKETS}
            differences = {name: (abs(value-current_features[name]) if value is not None
                                  and current_features.get(name) is not None else None)
                           for name, value in dimensions.items()}
            unknown = sum(distance is None for name, distance in differences.items()
                          if name in SCALE_BUCKETS[:3] or
                          (name == 'window_interval_bucket' and current_features.get('has_window')) or
                          (name == 'window_step_bucket' and current_features.get('sliding_window')))
            distance = sum(value for value in differences.values() if value is not None)
            bucket = history_load.get('datanode_load_bucket', 'unknown')
            current_bucket = current_load.get('datanode_load_bucket', 'unknown')
            same_bucket = bucket == current_bucket if bucket != 'unknown' and current_bucket != 'unknown' else None
            same_threshold = (history_load.get('datanode_high_cpu_percent') ==
                              current_load.get('datanode_high_cpu_percent'))
            pairs = [pair for record in records if (pair := paired_native_comparison(record)) is not None]
            summary = self.statistics(records)
            rank = (0 if same_bucket and same_threshold else 2 if bucket == 'unknown' else 1,
                    unknown, distance, -records[0]['sequence'], template)
            cases.append((rank, {
                'template_key': template, 'historical_scale': dimensions,
                'historical_scope': digest(history_scope)[:12],
                'historical_load': {'node_id': history_load.get('datanode_id'), 'bucket': bucket,
                                    'high_cpu_percent': history_load.get('datanode_high_cpu_percent')},
                'differences': {'scale_buckets': differences, 'known_scale_distance': distance,
                                'same_load_bucket': same_bucket,
                                'same_node': history_load.get('datanode_id') == current_load.get('datanode_id')
                                if history_load.get('datanode_id') and current_load.get('datanode_id') else None},
                'statistics': {'observations': summary['execution_count'],
                               'distinct_query_groups': summary['query_group_count'],
                               'paired_samples': len(pairs),
                               'median_relative_latency': statistics.median(pair['latency_ratio'] for pair in pairs)
                               if pairs else None,
                               'total_relative_latency': summary['total_relative_latency'],
                               'faster_pairs': sum(pair['latency_ratio'] < 1 for pair in pairs),
                               'regressions': summary['paired_native_degraded_count'],
                               'failed_or_timeout': sum(r.get('execution_status') in ('failed', 'timeout') for r in records),
                               'fallbacks': sum(bool(r.get('fallback')) for r in records),
                               'value_mismatches': sum(r.get('equivalent') is False for r in records)},
                'plan_parameters': next((r['plan_parameters'] for r in records if r.get('plan_parameters')), None),
            }))
        return [case for _, case in sorted(cases, key=lambda item: item[0])[:limit]]

    def rules(self, scope, *, version=None, cutoff=None):
        version = self.version if version is None else version
        cutoff = self.max_sequence if cutoff is None else cutoff
        if type(version) is not int or not 0 <= version <= self.version:
            raise ValueError('Invalid knowledge version')
        with self._lock:
            rows = self._conn.execute('SELECT payload FROM rule_events WHERE knowledge_version<=? AND effective_after_sequence<=? ORDER BY knowledge_version',
                                      (version, cutoff)).fetchall()
        latest = {}
        for row in rows:
            rule = json.loads(row[0])
            latest[rule['rule_id']] = rule
        return [r for r in latest.values() if r['scope'] == scope and r['status'] in ('active', 'proposed', 'contested')]

    def rule(self, rule_id):
        with self._lock:
            row = self._conn.execute('SELECT payload FROM rule_events WHERE rule_id=? ORDER BY knowledge_version DESC LIMIT 1', (rule_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def statistics(self, records):
        groups, qualified_groups, latencies, references, speedups = set(), set(), [], [], []
        for r in records:
            groups.add(r.get('query_group') or r['query_id'])
            if (r.get('execution_status') == 'success' and not r.get('fallback')
                    and r.get('equivalent') is True and has_current_execution_timing(r)):
                if r.get('latency_ms') is not None:
                    latencies.append(r['latency_ms'])
                    qualified_groups.add(r.get('query_group') or r['query_id'])
                comparison = paired_native_comparison(r)
                if comparison is not None:
                    references.append(comparison['native_ms'])
                    speedups.append(comparison['speedup'])
        paired = [c for r in records if (c := paired_native_comparison(r)) is not None]
        return {'execution_timing': PERFORMANCE_EXECUTION_TIMING,
                'execution_count': len(records), 'query_group_count': len(groups),
                'qualified_query_group_count': len(qualified_groups),
                'qualified_count': len(latencies), 'native_reference_count': len(references),
                'median_latency_ms': statistics.median(latencies) if latencies else None,
                'median_native_reference_ms': statistics.median(references) if references else None,
                'median_paired_native_speedup': statistics.median(speedups) if speedups else None,
                'paired_native_degraded_count': sum(c['degraded'] for c in paired),
                'paired_native_regression_tolerance': PAIRED_NATIVE_REGRESSION_TOLERANCE,
                'counterevidence_policy': 'paired_native_median_and_total_v2',
                **paired_latency_totals(paired)}

    def publish(self, *, operation, scope, evidence_ids, cutoff, preferred_template_keys=(),
                avoided_template_keys=(), rule_id=None, parent_version=None, reason='', event_id=None):
        if operation not in ('propose_rule', 'revise_rule', 'retire_rule'):
            raise ValueError('Unknown rule operation')
        if rule_id is not None and (not isinstance(rule_id, str) or not rule_id or len(rule_id) > 128):
            raise ValueError('Invalid rule identity')
        if event_id is not None and (not isinstance(event_id, str) or not event_id or len(event_id) > 128):
            raise ValueError('Invalid event identity')
        evidence_ids = strings(list(evidence_ids))
        preferred = strings(list(preferred_template_keys), maximum=12)
        avoided = strings(list(avoided_template_keys), maximum=12)
        if set(preferred) & set(avoided):
            raise ValueError('A template cannot be both preferred and avoided')
        if not evidence_ids:
            raise ValueError('Rules require real past evidence')
        records = self.observations(scope, cutoff=cutoff, execution_ids=evidence_ids)
        known_templates = {r.get('template_key') for r in records}
        if not (set(preferred) | set(avoided)) <= known_templates:
            raise ValueError('Rule preference has no evidence in scope')
        for key in avoided:
            if not any(r.get('template_key') == key and
                       bool((paired_native_comparison(r) or {}).get('degraded')) for r in records):
                raise ValueError('Avoidance requires a real degraded Native pair for each template')
        if operation != 'retire_rule' and not (preferred or avoided):
            raise ValueError('Preference or avoidance required')
        if not isinstance(reason, str) or len(reason) > 500:
            raise ValueError('Invalid rule reason')
        proposal = {'operation': operation, 'scope': scope, 'evidence_ids': evidence_ids,
                    'preferred_template_keys': preferred, 'rule_id': rule_id,
                    'parent_version': parent_version, 'cutoff': cutoff, 'reason': reason}
        # Preserve the event identity of existing positive-only publications.
        if avoided:
            proposal['avoided_template_keys'] = avoided
        event_id = event_id or digest(proposal)
        with self._lock:
            old_event = self._conn.execute('SELECT payload FROM rule_events WHERE event_id=?', (event_id,)).fetchone()
            if old_event:
                old = json.loads(old_event[0])
                if old['proposal_hash'] != digest(proposal):
                    raise ValueError('Conflicting rule event identity')
                return old
            parent = self.rule(rule_id) if rule_id else None
            if operation == 'propose_rule':
                if parent is not None or parent_version is not None:
                    raise ValueError('Proposals cannot overwrite existing rules')
                rule_identity = {'scope': scope, 'preferred': preferred}
                if avoided:
                    rule_identity['avoided'] = avoided
                rule_id = rule_id or digest(rule_identity)[:24]
                if self.rule(rule_id):
                    raise ValueError('Rule exists; revise its current version')
            elif (parent is None or parent['scope'] != scope
                    or type(parent_version) is not int or parent_version != parent['rule_version']):
                raise ValueError('Rule parent/version conflict')
            if (operation == 'revise_rule' and set(preferred+avoided) != set(
                    parent['preferred_template_keys']+parent.get('avoided_template_keys', []))):
                raise ValueError('Rule revision must retain its template targets; propose a separate rule for another template')
            stats = self.statistics(records)
            by_template = {key: self.statistics([r for r in records if r.get('template_key') == key])
                           for key in preferred}
            recent = self.recent_template_observations(scope, cutoff=cutoff) if preferred or avoided else []
            recent_preferred = {key: paired_improvement_evidence(
                [r for r in recent if r.get('template_key') == key]) for key in preferred}
            by_avoided = {key: {
                'cited': paired_regression_evidence([r for r in records if r.get('template_key') == key]),
                'recent': paired_regression_evidence([r for r in recent if r.get('template_key') == key]),
            } for key in avoided}
            active = bool(preferred or avoided) and all(
                s['qualified_count'] >= 3 and s['qualified_query_group_count'] >= 2
                and s['native_reference_count'] >= 3
                and (s['median_paired_native_speedup'] or 0) > 1
                and s['total_relative_latency'] < 1 and not s['paired_native_degraded_count']
                for s in by_template.values()) and all(
                    support is not None for support in recent_preferred.values()) and all(
                    value['cited'] is not None and value['recent'] is not None
                    for value in by_avoided.values())
            target_templates = set((parent or {}).get('preferred_template_keys', [])) if operation == 'retire_rule' else set(preferred)
            counterevidence = [r['execution_id'] for r in records if
                r.get('template_key') in target_templates and (
                    r.get('execution_status') in ('failed', 'timeout') or r.get('fallback')
                    or r.get('equivalent') is False
                    or bool((paired_native_comparison(r) or {}).get('degraded')))]
            avoided_targets = set((parent or {}).get('avoided_template_keys', []))
            if operation != 'retire_rule':
                avoided_targets &= set(avoided)
            # The pairs that support avoiding a template cannot also refute that
            # rule. Only subsequently observed recovery is negative-rule counterevidence.
            counterevidence.extend(r['execution_id'] for r in records if
                r.get('template_key') in avoided_targets
                and (r['sequence'] > parent['effective_after_sequence']
                     or r['execution_id'] in parent['counterevidence_ids'])
                and (comparison := paired_native_comparison(r)) is not None
                and comparison['latency_ratio'] <= 1)
            if operation == 'retire_rule' and not counterevidence:
                raise ValueError('Retirement requires observed counterevidence')
            status = ('retired' if operation == 'retire_rule' else
                      ('contested' if counterevidence else ('active' if active else 'proposed')))
            version = self.version+1
            rule = {'rule_id': rule_id, 'rule_version': 1 if parent is None else parent['rule_version']+1,
                    'parent_version': parent_version, 'knowledge_version': version, 'scope': scope,
                    'preferred_template_keys': preferred, 'avoided_template_keys': avoided,
                    'supporting_execution_ids': evidence_ids,
                    'counterevidence_ids': counterevidence,
                    'computed_statistics': {**stats, 'by_preferred_template': by_template,
                                            'recent_by_preferred_template': recent_preferred,
                                            'by_avoided_template': by_avoided},
                    'uncertainty': 'empirical_limited_scope' if active else 'insufficient_comparison_evidence',
                    'status': status, 'effective_after_sequence': cutoff, 'expiry': None,
                    'reason': reason, 'proposal_hash': digest(proposal)}
            try:
                self._conn.execute('INSERT INTO rule_events VALUES (?,?,?,?,?,?)',
                                   (event_id, version, rule_id, rule['rule_version'], cutoff, canonical(rule)))
                self._conn.commit()
            except sqlite3.DatabaseError:
                self._conn.rollback()
                raise
            return rule
