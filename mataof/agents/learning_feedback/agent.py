"""Agent 2 controls execution assessment, durable experience and rule learning."""
from __future__ import annotations

import time
import copy
import statistics
import threading
from collections import Counter
import sqlite3

from mataof.llm import chat_result
from mataof.runtime import ToolRegistry
from mataof.agents.optimization_decision.plans.descriptor import action_key, template_key
from mataof.agents.optimization_decision.plans.generator import resource_plan_parameters
from mataof.tools.propose_improvement import (
    _is_counterevidence, _is_measured_native, _query_regressions, _improvement_options,
)
from mataof.prompts.learning_feedback import (
    CACHE_COUNTEREVIDENCE_INSTRUCTION, COUNTEREVIDENCE_INSTRUCTION, DRAFT_REVISION_INSTRUCTION,
    PAIRED_SUPPORT_INSTRUCTION, PREFERENCE_REPAIR_INSTRUCTION,
    build_execution_review_payload, build_learning_payload, build_review_payload, evidence_catalog, template_statistics,
)
from mataof.prompts.model_messages import ENGINE_CONTRACT, build_action_messages
from mataof.prompts.plan_decision import candidate_calibration, candidate_observations, candidate_rules
from mataof.tools.compare_cases import compare_cases
from mataof.tools.inspect_counterevidence import inspect_counterevidence
from .action_schema import action_schema
from .protocol import (arguments, canonical, compact_observation, compact_rule,
                       compact_scope, digest, parse_action, strings, scope_of, SCOPE_VERSION)
from .store import (paired_native_comparison, paired_regression_evidence,
                    paired_improvement_evidence, paired_latency_totals)


class _LearningIds:
    """Append-only aliases for facts, templates, and rules shown during one job."""

    def __init__(self):
        self._aliases = {prefix: {} for prefix in ('E', 'T', 'R')}
        self._canonical = {prefix: {} for prefix in self._aliases}
        self._rule_versions = {}

    def alias(self, prefix, value):
        if value is None:
            return None
        aliases = self._aliases[prefix]
        if value not in aliases:
            short = f'{prefix}{len(aliases)+1:02d}'
            aliases[value] = short
            self._canonical[prefix][short] = value
        return aliases[value]

    def _resolve(self, prefix, short):
        if not isinstance(short, str) or short not in self._canonical[prefix]:
            raise ValueError('Unknown learning '+prefix+' identifier')
        return self._canonical[prefix][short]

    def observation(self, record, scope_label):
        item = compact_observation(record, scope_label)
        item['execution_id'] = self.alias('E', item['execution_id'])
        item['template_key'] = self.alias('T', item['template_key'])
        return item

    def rule(self, rule, scope_label):
        item = compact_rule(rule, scope_label)
        item['rule_id'] = self.alias('R', item['rule_id'])
        self._rule_versions[item['rule_id']] = item['rule_version']
        for direction in ('preferred', 'avoided'):
            field = direction+'_template_keys'
            item[field] = [self.alias('T', key) for key in item[field]]
        for stats in item['avoidance_statistics']:
            stats['template_key'] = self.alias('T', stats['template_key'])
        return item

    def resolve_action(self, action, *, versioned_rules=False):
        args = dict(action['arguments'])
        for field, prefix, limit in (('execution_ids', 'E', 3), ('preferred_template_keys', 'T', 12),
                                     ('avoided_template_keys', 'T', 12)):
            if field in args:
                args[field] = [self._resolve(prefix, short) for short in strings(args[field], maximum=limit)]
        if 'source_execution_id' in args:
            args['source_execution_id'] = self._resolve('E', args['source_execution_id'])
        if 'rule_id' in args:
            rule = self._resolve('R', args['rule_id'])
            args['rule_id'] = rule.rsplit('@', 1)[0] if versioned_rules else rule
        return {**action, 'arguments': args,
                'evidence_ids': [self._resolve('E', short)
                                 for short in strings(action['evidence_ids'], maximum=3)],
                'rule_ids': [self._resolve('R', short) if versioned_rules else
                             f"{self._resolve('R', short)}@{self._rule_versions[short]}"
                             for short in action['rule_ids']]}

    def audit(self):
        return {label: dict(self._canonical[prefix])
                for label, prefix in (('evidence', 'E'), ('templates', 'T'), ('rules', 'R'))}


def _compact_action_input(payload, ids):
    """Render the request's fact and versioned rule references for the model."""
    def compact(value):
        if isinstance(value, list):
            return [compact(item) for item in value]
        if not isinstance(value, dict):
            return value
        row = {}
        for key, item in value.items():
            if key in ('execution_id', 'source_execution_id'):
                row[key] = ids.alias('E', item)
            elif key in ('evidence_ids', 'execution_ids'):
                row[key] = [ids.alias('E', ref) for ref in item]
            elif key in ('rule_ids', 'required_rule_ids', 'active_avoid_rule_ids'):
                row[key] = [ids.alias('R', ref) for ref in item]
            elif key == 'rule_reference':
                row[key] = ids.alias('R', item)
            else:
                row[key] = compact(item)
        if 'rule_id' in value and 'rule_version' in value:
            row['rule_id'] = ids.alias('R', f"{value['rule_id']}@{value['rule_version']}")
        return row

    result = compact({key: value for key, value in payload.items() if key != 'action_arguments'})
    if 'action_arguments' in payload:
        action_arguments = dict(payload['action_arguments'])
        if 'propose_improvement' in action_arguments:
            action_arguments['propose_improvement'] = {
                **action_arguments['propose_improvement'],
                'source_execution_id': result['execution']['execution_id'],
            }
        result['action_arguments'] = action_arguments
    result['compact_action_ids'] = True
    return result


def model_call(llm, role, identity, payload, *, max_tokens, timeout_s, compact_action_ids=False):
    structured = getattr(llm, 'supports_json_schema', False)
    # The request context owns query/hash/version identity. The model still
    # supplies every action, argument and citation, bound by a short request key.
    ids = _LearningIds() if structured and compact_action_ids else None
    wire_payload = _compact_action_input(payload, ids) if ids else payload
    context = [role, identity, payload]
    if ids:
        aliases = ids.audit()
        context.append(aliases)
    context_hash = digest(context) if structured else None
    wire_identity = ({'request_token': context_hash[:16]}
                     if structured else identity)
    schema = action_schema(role, wire_identity, wire_payload) if structured else None
    messages = build_action_messages(role, identity, wire_payload, wire_identity, structured=structured)
    result = chat_result(llm, messages, max_tokens=max_tokens, timeout_s=timeout_s, response_schema=schema)
    if ids:
        result['compact_id_map'] = aliases
    if structured:
        result['wire_protocol'] = {'version': 'request_bound_action_v1',
                                  **wire_identity, 'context_sha256': context_hash,
                                  'bound_identity': dict(identity)}
        result['wire_text'] = result['text']
        if result['text'] is not None:
            try:
                action = parse_action(result['text'], wire_identity, set(payload['allowed_actions']))
                del action['request_token']
                if ids:
                    action = ids.resolve_action(action, versioned_rules=True)
                result['text'] = canonical({**identity, **action})
            except (ValueError, TypeError, KeyError) as exc:
                result.update(text=None, status='failed', error='wire_action_invalid:'+str(exc),
                              action_error=str(exc))
    result['role'] = role
    return result


def model_call_failure(call):
    """A missing transport response cannot be repaired by asking for new JSON."""
    if call['status'] == 'failed' and not call.get('action_error'):
        call['action_status'] = 'failed'
        return call.get('error_code') or call.get('error') or 'llm_call_failed'
    return None


class LearningFeedbackAgent:
    def __init__(self, llm, store, config=None, *, mode='learning'):
        self.llm, self.store, self.config = llm, store, dict(config or {})
        self.mode = mode
        self._feedback_disabled = self.config.get('disabled_agent') == 'learning_feedback'
        self._learning_lock = threading.RLock()
        self._template_decision_reuse = self.config.get('template_decision_reuse') is True
        self._scoped_evidence_learning = self.config.get('scoped_evidence_learning') is True
        self._lightweight_plan_runtime = self.config.get('lightweight_plan_runtime') is True
        self._strategy_learning = mode == 'learning' and self.config.get('require_paired_evidence') is True
        self._strategy_policy = None
        self._pending = []
        self._cache_counterevidence = {}
        self._learning_jobs = []
        self._learning_watermarks = {}
        self._failed_learning_inputs = {}
        self._learning_gate_statuses = Counter(executed=0, deferred=0, disabled=0)
        self._learning_gate_reasons = Counter()
        self._last_learning_flush_cutoff = None
        self._batch_size = int(self.config.get('learning_batch_size', 16))
        if not 1 <= self._batch_size <= 256:
            raise ValueError('Invalid learning batch size')
        self.confirm_decision = None
        self.invalidate_decision = None
        self.tools = ToolRegistry()
        self.tools.register('persist_execution', self._store_observation, side_effect='write')
        self.tools.register('compare_native', paired_native_comparison)
        self.tools.register('review_execution', self.review_execution, cost='high')
        self.tools.register('learn_rules', self.learn, side_effect='write', cost='high')
        self.tools.register('update_experience', self.observe_attempts, side_effect='write')
        self.tools.register('update_strategy', self._update_strategy, side_effect='write')
        self.tools.register('recommend_strategy', self._recommend_strategy)
        self.tools.register('trial_coverage', self._trial_coverage)

    def _policy(self):
        if self._strategy_policy is None:
            from .strategy_policy import StrategyPolicy
            self._strategy_policy = StrategyPolicy(self.store, frozen=self._feedback_disabled)
        return self._strategy_policy

    def _update_strategy(self, record):
        return self._policy().update(record)

    def _recommend_strategy(self, scope, analysis, *, cutoff, load=None):
        return self._policy().recommend(scope, analysis, cutoff=cutoff, load=load)

    def recommend_strategy(self, scope, analysis, *, cutoff, load=None, meta=None):
        """Recommend learned parameters for a new SQL without a model request."""
        enabled = self._strategy_learning or (
            self._feedback_disabled and self.config.get('require_paired_evidence') is True)
        if not enabled or scope.get('scope_version') != SCOPE_VERSION:
            return []
        with self._learning_lock:
            return self._call_tool('recommend_strategy', meta, scope=scope, analysis=analysis,
                                   cutoff=cutoff, load=load)

    def _trial_coverage(self, scope, analysis, *, cutoff, parameters, query_group, load=None):
        return self._policy().trial_coverage(scope, analysis, cutoff=cutoff, parameters=parameters,
                                             query_group=query_group, load=load)

    def trial_coverage(self, scope, analysis, *, cutoff, parameters, query_group, load=None, meta=None):
        with self._learning_lock:
            return self._call_tool('trial_coverage', meta, scope=scope, analysis=analysis,
                                   cutoff=cutoff, parameters=parameters, query_group=query_group, load=load)

    def _call_tool(self, name, meta=None, **kwargs):
        started = time.perf_counter()
        value = self.tools.call(name, **kwargs)
        if meta is not None:
            snapshot = self._feedback_disabled and name in ('recommend_strategy', 'trial_coverage')
            meta.setdefault('feedback_tool_calls', []).append({
                'agent': ('runtime' if snapshot else 'execution_facts')
                         if self._feedback_disabled else 'learning_feedback',
                'tool': name,
                'decision_source': ('snapshot' if snapshot else 'runtime')
                                   if self._feedback_disabled else 'policy',
                'elapsed_ms': (time.perf_counter()-started)*1000})
        return value

    def complete_query(self, write_knowledge, observations, *, recorded=(), meta):
        """Own final-query persistence and batch learning after all attempts are complete."""
        self.tools.register('store_query', write_knowledge, side_effect='write')
        knowledge = self._call_tool('store_query', meta)
        facts_written = time.perf_counter()
        observed = self._call_tool('update_experience', meta, observations=observations,
                                   recorded=recorded, trace_meta=meta)
        meta['feedback_tool_calls'][-1]['reason'] = (observed.get('learning_gate') or {}).get('reason')
        return knowledge, observed, facts_written

    def review(self, *, identity, scope, candidates, plan_keys_by_id, ids_by_template,
               calibration, rules, records, timeout_s, question=''):
        payload = build_review_payload(scope, candidates, ids_by_template, calibration, rules,
                                       records, self.store.statistics(records), question)
        call = model_call(self.llm, 'learning_feedback_review', identity, payload,
                          max_tokens=int(self.config.get('review_max_tokens', 256)), timeout_s=timeout_s)
        failure = model_call_failure(call)
        if failure is not None:
            return {'ok': False, 'error': failure, 'calls': [call]}
        try:
            if call.get('action_error'):
                raise ValueError(call['action_error'])
            action = parse_action(call['text'], identity, {'return_review'})
            args = arguments(action['arguments'], (), ('supported_candidate_ids', 'avoid_candidate_ids', 'unknowns'))
            supported = strings(args.get('supported_candidate_ids', []), maximum=12)
            avoid = strings(args.get('avoid_candidate_ids', []), maximum=12)
            if not set(supported+avoid) <= plan_keys_by_id.keys() or set(supported) & set(avoid):
                raise ValueError('Review references invalid/conflicting candidate identities')
            if not set(action['evidence_ids']) <= {r['execution_id'] for r in records}:
                raise ValueError('Review cites unavailable/future evidence')
            if not set(action['rule_ids']) <= {r['rule_id']+'@'+str(r['rule_version']) for r in rules}:
                raise ValueError('Review cites unavailable rule version')
            unknowns = strings(args.get('unknowns', []), maximum=12)
            resolved = {'supported_plan_keys': [plan_keys_by_id[c] for c in supported],
                        'avoid_plan_keys': [plan_keys_by_id[c] for c in avoid], 'unknowns': unknowns}
            action['arguments'] = resolved
            call['action_status'] = 'accepted'
            return {'ok': True, 'review': {**resolved, 'evidence_ids': action['evidence_ids'],
                    'rule_ids': action['rule_ids'], 'reason': action.get('reason', ''),
                    'knowledge_version': identity['knowledge_version']}, 'calls': [call], 'action': action}
        except (ValueError, TypeError, KeyError) as exc:
            call['action_status'] = 'rejected'
            return {'ok': False, 'error': str(exc), 'calls': [call],
                    'review': {'unknowns': ['insufficient_or_invalid_review']}}

    def review_execution(self, record, options, remaining_rounds, *, previous=None):
        scope, sequence = record['scope'], record['sequence']
        version = self.store.version
        history = self.store.recent_template_observations(scope, cutoff=sequence-1)[-8:]
        if previous is not None and previous['scope'] == scope:
            history.append(previous)
        visible = {r['execution_id']: r for r in [*history, record]}
        rules = self.store.rules(scope, version=version, cutoff=sequence-1)[-4:]
        current = {**compact_observation(record, 'current_scope'),
                   'parameters': record.get('plan_parameters'), 'failure_reason': record.get('failure_reason'),
                   'execution_profile': record.get('execution_profile', {}),
                   'datanode_load': record.get('datanode_load'), 'native_comparison': paired_native_comparison(record)}
        payload = build_execution_review_payload(scope, current, visible.values(), rules, options, remaining_rounds)
        identity = {'schema_version': 1, 'query_id': record['query_id'],
                    'candidate_set_hash': digest([record['execution_id'], options]), 'knowledge_version': version}
        action_arguments = payload['action_arguments']
        calls, actions = [], []
        deadline = time.monotonic() + float(self.config.get('learning_deadline_ms', 10000))/1000
        error = None
        for step in range(3):
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                error = 'execution_review_deadline'
                break
            allowed = {'abstain'}
            if remaining_rounds and options:
                allowed.add('propose_improvement')
            if step < 2:
                allowed.add('compare_cases')
                if rules:
                    allowed.add('inspect_counterevidence')
            payload['allowed_actions'] = sorted(allowed)
            payload['action_arguments'] = {name: action_arguments[name] for name in sorted(allowed)}
            call = model_call(self.llm, 'learning_feedback_execution', identity, payload,
                              max_tokens=int(self.config.get('learning_max_tokens', 512)), timeout_s=remaining,
                              compact_action_ids=self.config.get('compact_learning_ids') is True)
            calls.append(call)
            error = model_call_failure(call)
            if error is not None:
                break
            if time.monotonic() > deadline:
                call['action_status'] = 'deadline'
                error = 'execution_review_deadline'
                break
            try:
                if call.get('action_error'):
                    raise ValueError(call['action_error'])
                action = parse_action(call['text'], identity, allowed)
                name, args = action['action'], action['arguments']
                improvement = None
                if not set(action['evidence_ids']) <= visible.keys():
                    raise ValueError('Review cites unavailable execution evidence')
                if not set(action['rule_ids']) <= {r['rule_id']+'@'+str(r['rule_version']) for r in rules}:
                    raise ValueError('Review cites unavailable rule version')
                if name == 'compare_cases':
                    payload['tool_observation'] = compare_cases(
                        self.store, args, cutoff=sequence, visible_records=visible,
                        labels={digest(scope): 'current_scope'}, compact_ids=None)
                elif name == 'inspect_counterevidence':
                    rule, facts = inspect_counterevidence(self.store, args, cutoff=sequence-1, rules=rules,
                                                          target=None, paired_template=None)
                    visible.update((fact['execution_id'], fact) for fact in facts)
                    payload['observations'] = [compact_observation(fact, 'current_scope') for fact in visible.values()]
                    payload['tool_observation'] = {'rule': compact_rule(rule, 'current_scope'),
                        'observations': [compact_observation(fact, 'current_scope') for fact in facts]}
                elif name == 'propose_improvement':
                    arguments(args, ('source_execution_id', 'parameters'))
                    parameters = arguments(args['parameters'],
                                           ('partition', 'time_parts', 'device_parts', 'parallelism', 'fetch_size'))
                    if (args['source_execution_id'] != record['execution_id'] or not action['evidence_ids']
                            or any(type(parameters[key]) is not int for key in (
                                'time_parts', 'device_parts', 'parallelism', 'fetch_size'))
                            or parameters == record.get('plan_parameters') or not any(
                                all(parameters[key] == option[key] for key in ('partition', 'time_parts', 'device_parts'))
                                and all(parameters[key] in option[key] for key in ('parallelism', 'fetch_size'))
                                for option in options)):
                        raise ValueError('Propose different legal parameters and cite visible execution evidence')
                    improvement = {**args, 'evidence_ids': action['evidence_ids'], 'reason': action['reason']}
                else:
                    arguments(args)
                call['action_status'] = 'accepted'
                actions.append({'role': 'learning_feedback_execution', **action})
                payload.pop('repair_error', None)
                if name in ('abstain', 'propose_improvement'):
                    return {'calls': calls, 'actions': actions, 'improvement': improvement}
            except (ValueError, TypeError, KeyError) as exc:
                call['action_status'] = 'rejected'
                call['action_error'] = str(exc)
                error = payload['repair_error'] = call.get('error') or call['action_error']
        return {'calls': calls, 'actions': actions, 'improvement': None,
                'error': error or 'no_completed_execution_review'}

    def learn(self, *, cutoff, records, trigger=None):
        started = time.monotonic()
        if not records or any(r['sequence'] > cutoff for r in records):
            raise ValueError('Learning requires nonempty past evidence at the cutoff')
        input_count = len(records)
        cohorts = {}
        for record in records:
            cohorts.setdefault(digest(record['scope']), []).append(record)
        # Coverage determines the one learning task; measured speed never ranks cohorts.
        selected_scope = min(cohorts, key=lambda key: (
            -len({r.get('query_group') or r.get('query_id') or r['execution_id'] for r in cohorts[key]}),
            -len(cohorts[key]), min(r['sequence'] for r in cohorts[key]), key))
        records = sorted(cohorts[selected_scope], key=lambda r: (r['sequence'], r['execution_id']))
        cohort_ids = [r['execution_id'] for r in records]
        selection_policy = 'query_groups_desc_facts_desc_earliest_sequence_asc_scope_hash_v1'
        version = self.store.version
        identity = {'schema_version': 1, 'query_id': 'learning:'+str(cutoff),
                    'candidate_set_hash': digest([r['execution_id'] for r in records]),
                    'knowledge_version': version}
        by_digest = {digest(r['scope']): r['scope'] for r in records}
        labels = {key: 'scope_'+str(i) for i, key in enumerate(sorted(by_digest))}
        scopes = {labels[key]: value for key, value in by_digest.items()}
        paired_support = trigger is not None and trigger.get('reason') == 'new_paired_support'
        paired_template = (trigger['template_key'] if trigger and
                           trigger.get('reason') in ('new_paired_support', 'new_paired_regression') else None)
        rules = sorted([rule for scope in scopes.values() for rule in
                 self.store.rules(scope, version=version, cutoff=cutoff)
                 if paired_template is None or paired_template in (
                     rule['preferred_template_keys'] + rule.get('avoided_template_keys', []))],
                 key=lambda r: r['knowledge_version'])
        if paired_support:
            rules = [r for r in rules if set(r['preferred_template_keys'] +
                                           r.get('avoided_template_keys', [])) == {paired_template}]
        rules = rules[-4:]
        visible_records = {r['execution_id']: r for r in records}
        stat_keys = ('execution_count', 'qualified_count', 'qualified_query_group_count',
                     'native_reference_count', 'median_paired_native_speedup', 'paired_native_degraded_count')
        scope_statistics = {}
        for label, scope in scopes.items():
            grouped = [r for r in records if r['scope'] == scope]
            stats = self.store.statistics(grouped)
            scope_statistics[label] = {key: stats[key] for key in stat_keys}
        compact_ids = _LearningIds() if self.config.get('compact_learning_ids') is True else None
        render_observation = compact_ids.observation if compact_ids else compact_observation
        render_rule = compact_ids.rule if compact_ids else compact_rule

        displayed_observations = [render_observation(r, labels[digest(r['scope'])]) for r in records]
        template_stats, regressions = template_statistics(records, labels, compact_ids)
        learning_task = {'kind': 'paired_regression' if regressions else 'evidence_review',
                         'template_keys': regressions}
        if paired_support:
            shown_template = compact_ids.alias('T', paired_template) if compact_ids else paired_template
            learning_task = {'kind': 'paired_support', 'template_keys': [shown_template]}
        payload = build_learning_payload(
            {key: compact_scope(scope) for key, scope in scopes.items()}, displayed_observations,
            evidence_catalog(records, compact_ids), template_stats, learning_task,
            [render_rule(r, labels[digest(r['scope'])]) for r in rules], scope_statistics,
            compact_ids=compact_ids)
        target = None
        cache_target = trigger if trigger and trigger.get('reason') == 'new_cache_counterevidence' else None
        if cache_target is not None:
            template = cache_target['template_key']
            counter = visible_records[cache_target['counterevidence_execution_id']]
            source = self.store.observations(cutoff=cutoff,
                execution_ids=[cache_target['source_execution_id']], limit=1)[0]
            if (digest(counter['scope']) != cache_target['scope_sha256']
                    or source['scope'] != counter['scope'] or source['template_key'] != template
                    or counter['template_key'] != template or source['sequence'] >= counter['sequence']
                    or source['execution_status'] != 'success' or source['equivalent'] is not True
                    or source.get('fallback')):
                raise ValueError('Cache review requires its verified source and scoped counterexample')
            if any(template in r['preferred_template_keys'] + r.get('avoided_template_keys', []) for r in rules):
                raise ValueError('Cache review cannot replace an existing parent review')
            payload['cache_counterevidence_target'] = compact_ids.alias('T', template) if compact_ids else template
            payload['counterevidence_execution_id'] = (compact_ids.alias('E', counter['execution_id'])
                if compact_ids else counter['execution_id'])
            payload['instruction'] += CACHE_COUNTEREVIDENCE_INSTRUCTION
        elif trigger is not None and 'rule_id' in trigger:
            target = next(r for r in rules if r['rule_id'] == trigger['rule_id']
                          and r['rule_version'] == trigger['rule_version'])
            if digest(target['scope']) != trigger['scope_sha256']:
                raise ValueError('Counterevidence scope mismatch')
            if trigger['counterevidence_execution_id'] not in visible_records:
                raise ValueError('Counterevidence is not visible')
            shown = render_rule(target, labels[digest(target['scope'])])
            payload['counterevidence_target'] = shown['rule_id']
            payload['counterevidence_execution_id'] = (compact_ids.alias('E', trigger['counterevidence_execution_id'])
                if compact_ids else trigger['counterevidence_execution_id'])
            payload['learning_task'] = {'kind': 'counterevidence_review', 'template_keys': [
                compact_ids.alias('T', trigger['template_key']) if compact_ids else trigger['template_key']]}
            payload['instruction'] += COUNTEREVIDENCE_INSTRUCTION
        calls, actions = [], []
        failure, published = None, None
        draft = None
        deadline = started+float(self.config.get('learning_deadline_ms', 10000))/1000
        action_arguments = payload['action_arguments']
        generations = 3 if self.config.get('require_paired_evidence') is True else 2
        rule_actions = {'propose_rule', 'abstain'}
        if paired_support:
            operation = 'revise_rule' if rules else 'propose_rule'
            rule_actions = {operation, 'abstain'}
            for name in ('propose_rule', 'revise_rule'):
                action_arguments[name]['preferred_template_keys'] = [shown_template]
                del action_arguments[name]['avoided_template_keys']
            payload['instruction'] += PAIRED_SUPPORT_INSTRUCTION
        elif rules and cache_target is None:
            rule_actions |= {'revise_rule', 'retire_rule'}
        if target is not None:
            rule_actions.discard('propose_rule')

        def return_tool_observation(observation):
            previous = payload.get('tool_observation')
            if previous is not None:
                payload.setdefault('tool_history', []).append(previous)
            payload['tool_observation'] = observation

        for step in range(generations):
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                failure = 'learning_deadline'
                break
            allowed = rule_actions.copy()
            if step < generations-1:
                allowed.add('compare_cases')
                if rules and cache_target is None:
                    allowed.add('inspect_counterevidence')
            if draft is not None:
                allowed = {'revise_rule', 'abstain'}
            payload['allowed_actions'] = sorted(allowed)
            payload['action_arguments'] = {name: spec for name, spec in action_arguments.items()
                                           if name in allowed}
            call = model_call(self.llm, 'learning_feedback_update', identity, payload,
                              max_tokens=int(self.config.get('learning_max_tokens', 512)), timeout_s=remaining)
            calls.append(call)
            failure = model_call_failure(call)
            if failure is not None:
                break
            if time.monotonic() > deadline:
                call['action_status'] = 'deadline'
                failure = 'learning_deadline'
                break
            try:
                if call.get('action_error'):
                    raise ValueError(call['action_error'])
                action = parse_action(call['text'], identity, allowed)
                if compact_ids:
                    action = compact_ids.resolve_action(action)
                else:
                    actions.append(action)
                call['action_status'] = 'accepted'
                failure = None
                payload.pop('repair_error', None)
                name, args = action['action'], action['arguments']
                if name == 'abstain':
                    arguments(args)
                    if compact_ids:
                        actions.append(action)
                    break
                if name == 'compare_cases':
                    return_tool_observation(compare_cases(
                        self.store, args, cutoff=cutoff, visible_records=visible_records,
                        labels=labels, compact_ids=compact_ids))
                    if compact_ids:
                        actions.append(action)
                    continue
                if name == 'inspect_counterevidence':
                    rule, selected = inspect_counterevidence(
                        self.store, args, cutoff=cutoff, rules=rules, target=target, paired_template=paired_template)
                    visible_records.update({r['execution_id']: r for r in selected})
                    payload['template_evidence_catalog'] = evidence_catalog(visible_records.values(), compact_ids)
                    payload['template_statistics'], regressions = template_statistics(selected, labels, compact_ids)
                    if not paired_support and target is None:
                        payload['learning_task'] = {'kind': 'paired_regression' if regressions else 'evidence_review',
                                                    'template_keys': regressions}
                    payload['observations'] = []
                    label = labels[digest(rule['scope'])]
                    payload['scopes'] = {label: compact_scope(rule['scope'])}
                    payload['rules'] = [render_rule(rule, label)]
                    payload['scope_statistics'] = {key: value for key, value in scope_statistics.items() if key == label}
                    return_tool_observation({'rule': render_rule(rule, label),
                        'observations': [render_observation(r, label) for r in selected]})
                    if compact_ids:
                        actions.append(action)
                    continue
                required = (('scope_key',) if name == 'propose_rule' else
                            ('scope_key', 'rule_id', 'parent_version'))
                directions = () if name == 'retire_rule' else ('preferred_template_keys', 'avoided_template_keys')
                arguments(args, required, directions)
                scope = scopes.get(args['scope_key'])
                if scope is None:
                    raise ValueError('Unknown scope or model-generated scope broadening')
                if not set(action['evidence_ids']) <= set(visible_records):
                    raise ValueError('Rule cites undisclosed evidence')
                if paired_support:
                    if (args.get('preferred_template_keys') != [paired_template]
                            or args.get('avoided_template_keys')):
                        raise ValueError('Paired support requires preference for its target template')
                    if name == 'revise_rule' and draft is None and not any(
                            (args['rule_id'], args['parent_version']) == (r['rule_id'], r['rule_version'])
                            for r in rules):
                        raise ValueError('Paired support revision requires a visible rule and version')
                if payload['learning_task']['kind'] == 'paired_regression' and args.get('avoided_template_keys'):
                    cited = self.store.observations(scope, cutoff=cutoff, execution_ids=action['evidence_ids'])
                    for template in strings(args['avoided_template_keys'], maximum=12):
                        matches = [r for r in cited if r.get('template_key') == template]
                        if paired_regression_evidence(matches) is None:
                            degraded = [r for r in matches if
                                (comparison := paired_native_comparison(r)) is not None and comparison['degraded']]
                            groups = {r.get('query_group') or r['query_id'] for r in degraded}
                            label = compact_ids.alias('T', template) if compact_ids else template
                            raise ValueError(f'Avoidance evidence for {label} contains {len(degraded)} degraded facts '
                                f'across {len(groups)} query groups; cite three degraded evidence_ids across at least '
                                'two groups from template_statistics.degraded_evidence_ids. Do not cite neutral or improved facts.')
                if compact_ids:
                    actions.append(action)
                if draft is not None and (args.get('rule_id'), args.get('parent_version')) != (
                        draft['rule_id'], draft['rule_version']):
                    raise ValueError('Revision must address the newly published draft')
                if target is not None and draft is None and (name not in ('revise_rule', 'retire_rule')
                        or args.get('rule_id') != target['rule_id']
                        or args.get('parent_version') != target['rule_version']
                        or trigger['counterevidence_execution_id'] not in action['evidence_ids']):
                    raise ValueError('Counterevidence operation must address its parent and triggering evidence')
                if cache_target is not None and draft is None and (name != 'propose_rule'
                        or digest(scope) != cache_target['scope_sha256']
                        or args.get('preferred_template_keys', []) + args.get('avoided_template_keys', [])
                           != [cache_target['template_key']]
                        or cache_target['counterevidence_execution_id'] not in action['evidence_ids']):
                    raise ValueError('Cache review must address its template and triggering evidence')
                published = self.store.publish(operation=name, scope=scope,
                    evidence_ids=action['evidence_ids'], cutoff=cutoff,
                    preferred_template_keys=args.get('preferred_template_keys', []),
                    avoided_template_keys=args.get('avoided_template_keys', []),
                    rule_id=args.get('rule_id'), parent_version=args.get('parent_version'),
                    reason=action.get('reason', ''))
                if (self.config.get('closed_loop') is True and step < generations-1
                        and published['status'] == 'proposed'):
                    if draft is None:
                        payload['instruction'] += DRAFT_REVISION_INSTRUCTION
                    draft = published
                    identity = {**identity, 'knowledge_version': draft['knowledge_version']}
                    rendered = render_rule(draft, args['scope_key'])
                    payload['rules'] = [rendered]
                    return_tool_observation({'publication': rendered})
                    continue
                break
            except (ValueError, TypeError, KeyError) as exc:
                call['action_status'] = 'rejected'
                failure = str(exc)
                payload['repair_error'] = failure
                if failure == 'Rule preference has no evidence in scope':
                    payload['repair_error'] += PREFERENCE_REPAIR_INSTRUCTION
            except sqlite3.DatabaseError as exc:
                call['action_status'] = 'persistence_failed'
                failure = 'rule_persistence_failed:'+type(exc).__name__
                break
        if time.monotonic() > deadline:
            failure = failure or 'learning_deadline'
        result = {'published': published, 'failure': failure, 'calls': calls, 'actions': actions,
                'knowledge_version': self.store.version, 'learning_cost_ms': (time.monotonic()-started)*1000,
                'scope_selection_policy': selection_policy, 'selected_scope_fingerprint': selected_scope,
                'input_execution_count': input_count, 'omitted_input_execution_count': input_count-len(cohort_ids),
                'selected_cohort_execution_ids': cohort_ids,
                'visible_execution_ids': sorted(visible_records,
                    key=lambda key: (visible_records[key]['sequence'], key))}
        if target is not None:
            result['counterevidence_resolved'] = published is not None and published['status'] in ('contested', 'retired')
        if cache_target is not None:
            result['cache_counterevidence_resolved'] = (published is not None
                and published['status'] == 'active'
                and published.get('avoided_template_keys') == [cache_target['template_key']])
        if compact_ids:
            result['compact_id_map'] = compact_ids.audit()
        return result


    def _visible_rules(self, scope, version, cutoff, *, limit=4, diagnostics=None, recent=None):
        # Proposed rules remain available to learning, but cannot guide a
        # decision or invalidate its successfully executed template cache.
        rules = self.store.rules(scope, version=version, cutoff=cutoff)
        if recent is None:
            recent = (self.store.recent_template_observations(scope, cutoff=cutoff)
                      if any(rule['status'] == 'active' for rule in rules) else [])
        eligible = []
        for rule in rules:
            supported = rule['status'] == 'active' and self._current_rule_support(rule, recent)
            if supported or rule['status'] == 'contested':
                eligible.append(rule)
            if diagnostics is not None:
                diagnostics.append({
                    'rule_id': f"{rule['rule_id']}@{rule['rule_version']}", 'status': rule['status'],
                    'direct_eligible': supported,
                    'reason': ('qualified_recent_evidence' if supported else
                               'counterevidence_requires_review' if rule['status'] == 'contested' else
                               'recent_evidence_not_qualified' if rule['status'] == 'active' else 'not_published')})
        rules = sorted(eligible, key=lambda r: r['knowledge_version'])
        return rules if limit is None else rules[-limit:]

    @staticmethod
    def _current_rule_support(rule, records):
        return all(paired_improvement_evidence([r for r in records if r['template_key'] == key])
                   is not None for key in rule['preferred_template_keys']) and all(
            paired_regression_evidence([r for r in records if r['template_key'] == key])
            is not None for key in rule.get('avoided_template_keys', []))

    def handle_execution(self, result, record, request, *, step):
        started = time.perf_counter()
        comparison = self._call_tool('compare_native', result['meta'], record=record)
        skip_reason = None
        option_gate = {}
        preference_comparison = None
        improvement = None
        if step == 2:
            skip_reason = 'execution_round_limit'
        elif record['execution_status'] != 'success':
            skip_reason = 'execution_failed'
        elif not request['paired_native_remaining']:
            skip_reason = 'native_pair_budget_exhausted'
        elif comparison is None and not _is_measured_native(record):
            skip_reason = 'no_valid_native_evidence'
        elif result['meta']['decision_source'] == 'policy_coverage_trial':
            skip_reason = 'policy_coverage_recorded'
        elif (result['meta']['decision_source'] in (
                'historical_native_direct', 'query_native_reuse', 'query_measured_native',
                'learned_policy_native')
              and record['scope'] == scope_of(request['context'], request['analysis'])):
            skip_reason = 'historical_native_retained'
        elif self.config.get('max_candidates', 12) <= 1:
            skip_reason = 'no_parameter_options'
        else:
            scope, cutoff = record['scope'], record['sequence']
            recent = self.store.recent_template_observations(scope, cutoff=cutoff)
            rules = self._visible_rules(scope, self.store.version, cutoff, limit=None, recent=recent)
            cohorts = {}
            for fact in recent:
                pair = paired_native_comparison(fact)
                if pair is not None:
                    cohorts.setdefault(fact['template_key'], []).append((fact, pair))
            blocked = {key for rule in rules if rule['status'] == 'active'
                       for key in rule.get('avoided_template_keys', [])}
            blocked.update(r['template_key'] for r in recent
                           if _is_counterevidence(r, include_performance=False))
            blocked.update(key for key, pairs in cohorts.items()
                           if paired_regression_evidence([r for r, _ in pairs]) is not None)
            query_cohorts = {}
            query_facts = self.store.recent_query_observations(scope, record['query_group'], cutoff=cutoff)
            for fact in query_facts:
                pair = paired_native_comparison(fact)
                if pair is not None:
                    query_cohorts.setdefault(fact['template_key'], []).append((fact, pair))
            local_regressions = _query_regressions(query_cohorts, record['query_group'])
            blocked.update(local_regressions)
            best_ratio = min(1.0, comparison['latency_ratio']) if comparison is not None else 1.0
            degraded = comparison is not None and comparison['degraded']
            recommendations = self.recommend_strategy(
                scope, request['analysis'], cutoff=cutoff,
                load=(record.get('datanode_load') or {}).get('plan_before'), meta=result['meta'])
            preference_comparison = {'current_template_key': record['template_key'],
                                     'best_measured_ratio': best_ratio, 'evidence_cutoff': cutoff,
                                     'ranking': []}
            option_gate = {'blocked_query_regressions': local_regressions}
            prepare_proposals = request.get('prepare_proposals')
            options, compile_proposal = [], None
            candidates = result.get('candidates', request.get('candidates', []))
            known_parameters = [record.get('plan_parameters'),
                                *(resource_plan_parameters(p) for p in candidates)]
            policy_covered = any(r['parameters'] in known_parameters for r in recommendations)
            for recommendation in recommendations:
                item = dict(recommendation)
                preference_comparison['ranking'].append(item)
                parameters = recommendation['parameters']
                if parameters == record.get('plan_parameters'):
                    item['excluded_reason'] = 'already_executed'
                    continue
                if recommendation['selection_ratio'] >= best_ratio and policy_covered:
                    item['excluded_reason'] = 'no_expected_improvement'
                    continue
                candidate = next((p for p in candidates if resource_plan_parameters(p) == parameters), None)
                if candidate is None and prepare_proposals is not None:
                    if compile_proposal is None:
                        options, compile_proposal = prepare_proposals()
                    candidate = compile_proposal(parameters)
                if candidate is None:
                    item['excluded_reason'] = 'not_executable'
                    continue
                policy_covered = True
                item['plan_key'] = candidate['plan_key']
                if recommendation['selection_ratio'] >= best_ratio:
                    item['excluded_reason'] = 'no_expected_improvement'
                    continue
                item['blocked'] = candidate['template_key'] in blocked
                current_pairs = [pair for pairs in query_cohorts.values() for fact, pair in pairs
                                 if fact['plan_key'] == candidate['plan_key']]
                if current_pairs:
                    item['query_measured_ratio'] = paired_latency_totals(current_pairs)['total_relative_latency']
                    item['blocked'] |= item['query_measured_ratio'] >= best_ratio
                if item['blocked'] or candidate['plan_key'] == record['plan_key']:
                    continue
                improvement = {'source': 'learned_policy', 'source_execution_id': record['execution_id'],
                               'parameters': parameters, 'evidence_ids': recommendation['evidence_ids'],
                               'selection_ratio': recommendation['selection_ratio'],
                               'evidence_cutoff': cutoff, 'recommendation': recommendation,
                               'reason': 'Updated learned strategy improves on the best measured result'}
                preference_comparison['selected_strategy_key'] = recommendation['strategy_key']
                break
            if improvement is None:
                if policy_covered or not degraded:
                    skip_reason = ('measured_native_retained' if best_ratio == 1.0 else
                                   'learned_policy_retained' if policy_covered else 'verified_candidate_retained')
                else:
                    # Only an unexplained regression needs model-driven exploration.
                    if prepare_proposals is not None and compile_proposal is None:
                        options, compile_proposal = prepare_proposals()
                    if not options:
                        skip_reason = 'no_parameter_options'
                    else:
                        options, alternatives = _improvement_options(
                            options, compile_proposal, blocked=blocked,
                            executed_plan_keys={record['plan_key']},
                            executed_parameters=record.get('plan_parameters'))
                        option_gate['candidate_parameter_options'] = options
                        contested = {key for rule in rules if rule['status'] == 'contested'
                                     for key in rule['preferred_template_keys']}
                        better = {}
                        for key in sorted(alternatives - contested - {record['template_key']}):
                            stats = paired_improvement_evidence(
                                [r for r in recent if r['template_key'] == key])
                            if stats is not None and stats['total_relative_latency'] < best_ratio:
                                better[key] = stats
                        preference_comparison['better_alternatives'] = better
                        if not options:
                            skip_reason = 'no_improvement_options'
                        elif not better:
                            new_regression = False
                            previous_pairs = [(fact, pair) for pairs in query_cohorts.values() for fact, pair in pairs
                                              if fact['sequence'] < cutoff]
                            repeated = any(fact['template_key'] == record['template_key']
                                           and pair['degraded'] for fact, pair in previous_pairs)
                            if not repeated:
                                tested_templates = {fact['template_key'] for fact, _ in previous_pairs}
                                options, _ = _improvement_options(
                                    options, compile_proposal, blocked=blocked | tested_templates)
                                option_gate['candidate_parameter_options'] = options
                                new_regression = bool(options)
                            if not new_regression:
                                skip_reason = 'measured_native_retained'
        if skip_reason is not None:
            review = {'status': 'skipped', 'skip_reason': skip_reason, 'calls': [], 'actions': [],
                      'improvement': None}
        elif improvement is not None:
            review = {'status': 'completed', 'source': 'learned_policy', 'calls': [], 'actions': [],
                      'improvement': improvement}
        else:
            review = self._call_tool('review_execution', result['meta'], record=record,
                                     options=options, remaining_rounds=1)
            review['status'] = 'failed' if review.get('error') else 'completed'
        meta = result['meta']
        meta.setdefault('execution_reviews', []).append({
            'execution_id': record['execution_id'], 'plan_key': record['plan_key'], 'plan_id': record['plan_id'],
            'execution_status': record['execution_status'], 'latency_ms': record['latency_ms'],
            'equivalent': record['equivalent'], 'reference': record['reference'],
            'parameters': record.get('plan_parameters'),
            'execution_profile': record.get('execution_profile', {}),
            'paired_native': comparison, 'cost_ms': (time.perf_counter()-started)*1000,
            **option_gate,
            **({'preference_comparison': preference_comparison} if preference_comparison is not None else {}),
            **review,
        })
        if review.get('improvement') is not None:
            return {'suggestion': review['improvement'], 'execution': {
                'execution_id': record['execution_id'], 'sequence': record['sequence'],
                'plan_id': record['plan_id'], 'plan_key': record['plan_key'],
                'parameters': record.get('plan_parameters'),
                'execution_profile': record.get('execution_profile', {}), 'paired_native': comparison,
                'scope': compact_scope(record['scope'])}, 'attempted_template': record['template_key']}
        return None

    def record_attempt(self, observation, *, meta=None):
        """Persist a completed attempt before it becomes visible to execution review."""
        with self._learning_lock:
            return self._call_tool('persist_execution', meta, observation=observation,
                                   learn=self.mode == 'learning', trace_meta=meta)

    def observe_attempts(self, observations, *, learn=True, recorded=(), trace_meta=None):
        with self._learning_lock:
            return self._observe_attempts(observations, learn=learn, recorded=recorded,
                                          trace_meta=trace_meta)

    def _store_observation(self, observation, *, learn, trace_meta=None):
        if self._lightweight_plan_runtime:
            # Learning consumes exact scope and completed execution facts; it
            # never reads the calibration profiles. Keep their artifact identity
            # instead of copying and persisting the entire calibration per fact.
            obj = {key: value for key, value in observation.items() if key != 'selected_plan'}
            context = dict(obj.get('context') or {})
            evidence = context.pop('calibration_evidence', None)
            if isinstance(evidence, dict):
                context['calibration_reference'] = {key: evidence.get(key) for key in (
                    'calibration_artifact_sha256', 'environment_fingerprints',
                    'absolute_latency_transfer', 'future_evaluation_oracle_used')}
            if 'context' in obj:
                obj['context'] = context
            obj = copy.deepcopy(obj)
            plan = observation.get('selected_plan')
        else:
            obj = copy.deepcopy(observation)
            plan = obj.pop('selected_plan', None)
        obj.setdefault('query_id', obj.get('execution_id'))
        obj.setdefault('query_group', obj.get('query_id'))
        obj.setdefault('scope', scope_of(obj.get('context') or {}, obj.get('analysis')))
        if isinstance(plan, dict):
            obj.setdefault('plan_id', plan.get('plan_id'))
            obj.setdefault('plan_key', plan['plan_key'] if 'plan_key' in plan else action_key(plan))
            obj.setdefault('template_key', plan['template_key'] if 'template_key' in plan else template_key(plan))
            if (self.config.get('require_paired_evidence') is True
                    or obj['scope'].get('scope_version') == SCOPE_VERSION):
                parameters = resource_plan_parameters(plan)
                if parameters is not None:
                    obj['plan_parameters'] = parameters
        obj.setdefault('actual_plan_key', obj.get('plan_key'))
        if obj.get('actual_plan_key') != obj.get('plan_key'):
            obj['fallback'] = True
        obj.setdefault('fallback', False)
        obj.setdefault('equivalent', None)
        stored = self.store.add_observation(obj)
        if (stored and learn and self._strategy_learning
                and obj['scope'].get('scope_version') == SCOPE_VERSION
                and paired_native_comparison(obj) is not None):
            update = self._call_tool('update_strategy', trace_meta, record=obj)
            if trace_meta is not None:
                trace_meta.setdefault('strategy_updates', []).append(update)
        if stored and self._template_decision_reuse and self.confirm_decision is not None:
            self.confirm_decision(obj, capture_counterevidence=(
                self._scoped_evidence_learning and self.mode == 'learning' and learn))
        return stored, obj

    def _observe_attempts(self, observations, *, learn, recorded=(), trace_meta=None):
        stored = list(recorded)
        queue_for_learning = learn and self.mode == 'learning'
        for observation in observations:
            added, obj = self.tools.call('persist_execution', observation=observation, learn=learn,
                                         trace_meta=trace_meta)
            if added:
                stored.append(obj)
        if stored and queue_for_learning:
            self._pending.extend((obj['sequence'], obj['execution_id'], obj.get('plan_id')) for obj in stored)
            self._last_learning_flush_cutoff = None
        learning = None
        if self._scoped_evidence_learning:
            gate = self._gate_event('disabled', 'learning_feedback_disabled'
                                   if self._feedback_disabled else 'mode_disables_learning')
            if self.mode == 'learning':
                if stored and learn:
                    cutoff = stored[-1]['sequence']
                    if len({entry[0] for entry in self._pending if entry[0] <= cutoff}) >= self._batch_size:
                        learning, gate = self._scoped_learn_pending(cutoff)
                    else:
                        gate = self._gate_event('deferred', 'awaiting_batch')
                else:
                    gate = self._gate_event('disabled', 'learning_disabled_for_observation'
                                            if stored else 'observation_not_new')
            self._record_gate(gate)
            return {'stored': bool(stored), 'knowledge_version': self.store.version, 'learning': learning,
                    'learning_gate': gate}
        if stored and queue_for_learning and len({entry[0] for entry in self._pending}) >= self._batch_size:
            learning = self._learn_pending()
        return {'stored': bool(stored), 'knowledge_version': self.store.version, 'learning': learning}

    @staticmethod
    def _gate_event(status, reason, **details):
        return {'enabled': True, 'status': status, 'reason': reason, **details}

    def _record_gate(self, gate):
        self._learning_gate_statuses[gate['status']] += 1
        self._learning_gate_reasons[gate['reason']] += 1

    def _learning_job_for_scope(self, pending, cutoff, version, *, deferred=()):
        scope = pending[0]['scope']
        rules = sorted(self.store.rules(scope, version=version, cutoff=cutoff),
                       key=lambda r: r['knowledge_version'])
        return next((job for job in self._learning_jobs_for_scope(pending, cutoff, rules)
                     if (job[1]['scope_sha256'], job[1]['template_key']) not in deferred), None)

    def _learning_jobs_for_scope(self, pending, cutoff, scoped_rules, *, recent=None):
        scope = pending[0]['scope']
        scope_hash = digest(scope)
        rules = scoped_rules[-4:]
        if recent is None:
            recent = self.store.recent_template_observations(scope, cutoff=cutoff)
        for rule in rules:
            known = set(rule['counterevidence_ids']) | set(rule['supporting_execution_ids'])
            for record in reversed(pending):
                template = record.get('template_key')
                comparison = paired_native_comparison(record)
                contradicted = (template in rule['preferred_template_keys'] and _is_counterevidence(record)) or (
                    template in rule.get('avoided_template_keys', []) and comparison is not None
                    and comparison['latency_ratio'] <= 1.0 and record['sequence'] > rule['effective_after_sequence'])
                if record['execution_id'] in known or not contradicted:
                    continue
                if rule['status'] == 'contested' and comparison is not None:
                    # More of the acknowledged performance counterevidence is
                    # handled by qualified cohorts below. A new execution or
                    # correctness failure must still reach the learning agent.
                    continue
                watermark = (scope_hash, 'counterevidence', rule['rule_id'], rule['rule_version'], template)
                group = record.get('query_group') or record['query_id']
                if group in self._learning_watermarks.get(watermark, set()):
                    continue
                # An early observation can fall outside the bounded recent window.
                # Keep that authentic counterexample in the model's exact scope.
                records = [r for r in recent if r['template_key'] == template]
                if all(r['execution_id'] != record['execution_id'] for r in records):
                    records = [record, *records[-15:]]
                gate = self._gate_event('executed', 'new_rule_counterevidence', scope_sha256=scope_hash,
                    template_key=template, rule_id=rule['rule_id'], rule_version=rule['rule_version'],
                    counterevidence_execution_id=record['execution_id'])
                yield records, gate, watermark, {group}

        pending_ids = {r['execution_id'] for r in pending}
        current_rules = [rule for rule in rules if rule['status'] == 'active'
                         and self._current_rule_support(rule, recent)]
        active = {template for rule in current_rules
                  for template in rule['preferred_template_keys']}
        avoided = {template for rule in current_rules
                   for template in rule.get('avoided_template_keys', [])}
        matched = {}
        regressions = set()
        for record in recent:
            template = record.get('template_key')
            comparison = paired_native_comparison(record)
            if comparison is not None:
                matched.setdefault(template, []).append((record, comparison['speedup']))
            if _is_counterevidence(record):
                regressions.add(template)
        for template in matched:
            if template in avoided:
                continue
            facts = [r for r in recent if r.get('template_key') == template]
            support = paired_regression_evidence(facts)
            watermark = (scope_hash, 'paired_regression', template)
            prompted = self._learning_watermarks.get(watermark, set())
            new_facts = [r for r in facts if r['execution_id'] not in prompted
                         and (paired_native_comparison(r) or {}).get('degraded')]
            if (support is None or paired_regression_evidence(new_facts) is None
                    or not any(r['execution_id'] in pending_ids for r in new_facts)):
                continue
            evidence_ids = {r['execution_id'] for r in facts
                            if (paired_native_comparison(r) or {}).get('degraded')}
            gate = self._gate_event('executed', 'new_paired_regression', scope_sha256=scope_hash,
                template_key=template, **support)
            yield recent, gate, watermark, evidence_ids
        for (watermark, group), event in reversed(list(self._cache_counterevidence.items())):
            if event['sequence'] > cutoff or event['execution_id'] not in pending_ids:
                continue
            template = event['template_key']
            if any(template in r['preferred_template_keys'] + r.get('avoided_template_keys', [])
                   for r in scoped_rules):
                continue
            record = next(r for r in pending if r['execution_id'] == event['execution_id'])
            records = [r for r in recent if r['template_key'] == template]
            if all(r['execution_id'] != record['execution_id'] for r in records):
                records = [record, *records[-15:]]
            gate = self._gate_event('executed', 'new_cache_counterevidence', scope_sha256=scope_hash,
                template_key=template, source_execution_id=event['source_execution_id'],
                counterevidence_execution_id=event['execution_id'],
                eligible_template_keys=list(event['base'][1]), calibration_artifact_sha256=event['base'][2])
            yield records, gate, watermark, {group}
        for template, pairs in matched.items():
            if template in active or template in regressions or len(pairs) < 3:
                continue
            groups = {r.get('query_group') or r['query_id'] for r, _ in pairs}
            if len(groups) < 2 or not any(r['execution_id'] in pending_ids for r, _ in pairs):
                continue
            support = paired_improvement_evidence([r for r in recent if r.get('template_key') == template])
            speedup = statistics.median(value for _, value in pairs)
            watermark = (scope_hash, 'paired_support', template)
            if support is None or groups <= self._learning_watermarks.get(watermark, set()):
                continue
            gate = self._gate_event('executed', 'new_paired_support', scope_sha256=scope_hash,
                template_key=template, matched_facts=len(pairs), distinct_query_groups=len(groups),
                median_paired_native_speedup=speedup, **paired_latency_totals(
                    [paired_native_comparison(r) for r, _ in pairs]))
            yield recent, gate, watermark, groups

    def _scoped_learn_pending(self, cutoff):
        pending = [entry for entry in self._pending if entry[0] <= cutoff]
        future = [entry for entry in self._pending if entry[0] > cutoff]
        version = self.store.version
        # Native has no paired performance comparison against itself. With no
        # published rules, these facts cannot supply either kind of learning
        # trigger; every fact is already durable before it enters this queue.
        if (self._lightweight_plan_runtime and version == 0
                and not self._cache_counterevidence
                and not self._failed_learning_inputs
                and all(entry[2] == 'baseline_single_df' for entry in pending)):
            self._pending = future
            return None, self._gate_event('deferred', 'no_new_qualified_scope')
        ids = list(dict.fromkeys([entry[1] for entry in pending] + [
            e['execution_id'] for (key, _), e in self._cache_counterevidence.items()
            if e['sequence'] <= cutoff and key not in self._failed_learning_inputs]))
        scopes = {}
        for offset in range(0, len(ids), 256):
            chunk = ids[offset:offset+256]
            for record in self.store.observations(cutoff=cutoff, execution_ids=chunk, limit=len(chunk)):
                scopes.setdefault(digest(record['scope']), []).append(record)
        # Failed tasks sleep outside the ordinary batch. Only related new facts
        # or a changed rule can make their retained trigger useful again.
        rules_by_scope = {}
        awakened = set()
        for key, failed in self._failed_learning_inputs.items():
            record = failed['record']
            if record['sequence'] > cutoff:
                continue
            scope_hash, template = digest(record['scope']), record['template_key']
            changed = any(r['template_key'] == template and r['execution_id'] not in failed['evidence_ids']
                          for r in scopes.get(scope_hash, []))
            if not changed and version != failed['checked_version']:
                if scope_hash not in rules_by_scope:
                    rules_by_scope[scope_hash] = sorted(
                        self.store.rules(record['scope'], version=version, cutoff=cutoff),
                        key=lambda r: r['knowledge_version'])
                rule_versions = frozenset((r['rule_id'], r['rule_version'])
                    for r in rules_by_scope[scope_hash]
                    if template in r['preferred_template_keys'] + r.get('avoided_template_keys', []))
                changed = rule_versions != failed['rule_versions']
                # Do not cache a future rule version as already inspected at an
                # earlier historical cutoff.
                if cutoff >= self.store.max_sequence:
                    failed['checked_version'] = version
            if changed:
                scope_pending = scopes.setdefault(scope_hash, [])
                if all(r['execution_id'] != record['execution_id'] for r in scope_pending):
                    scope_pending.append(record)
                awakened.add(key)

        candidates = []
        unchanged = set()
        retained = []
        for scope_hash, scope_pending in scopes.items():
            scope = scope_pending[0]['scope']
            rules = rules_by_scope.get(scope_hash)
            if rules is None:
                rules = sorted(self.store.rules(scope, version=version, cutoff=cutoff),
                               key=lambda r: r['knowledge_version'])
            recent = self.store.recent_template_observations(scope, cutoff=cutoff)
            for records, gate, watermark, covered in self._learning_jobs_for_scope(
                    scope_pending, cutoff, rules, recent=recent):
                template, reason = gate['template_key'], gate['reason']
                template_records = [r for r in records if r['template_key'] == template]
                job_key = watermark
                # Switching an old trigger is not new evidence, including when
                # that trigger is attached outside the current template window.
                evidence_ids = frozenset(r['execution_id'] for r in recent
                                         if r['template_key'] == template)
                rule_versions = frozenset((r['rule_id'], r['rule_version']) for r in rules
                    if template in r['preferred_template_keys'] + r.get('avoided_template_keys', []))
                failed_input = self._failed_learning_inputs.get(job_key)
                if failed_input is not None:
                    failed_evidence, failed_rules = failed_input['evidence_ids'], failed_input['rule_versions']
                    if rule_versions == failed_rules and evidence_ids <= failed_evidence:
                        unchanged.add(job_key)
                        continue
                if reason in ('new_paired_support', 'new_paired_regression'):
                    records = [r for r in template_records if paired_native_comparison(r) is not None]
                candidates.append((records, gate, watermark, covered, scope_pending,
                                   job_key, evidence_ids, rule_versions))
                # The generator stops at this candidate; other tasks in this
                # scope have not been evaluated yet.
                retained.extend((r['sequence'], r['execution_id'], r.get('plan_id')) for r in scope_pending)
                break
        self._pending = future + retained
        for key in awakened - unchanged:
            del self._failed_learning_inputs[key]
        if not candidates:
            if self._failed_learning_inputs:
                return None, self._gate_event('deferred', 'learning_retry_pending')
            # Observations remain available when the template is measured again.
            return None, self._gate_event('deferred', 'no_new_qualified_scope')
        priorities = {'new_rule_counterevidence': 0, 'new_cache_counterevidence': 1,
                      'new_paired_regression': 2, 'new_paired_support': 3}
        records, gate, watermark, covered, scope_pending, job_key, evidence_ids, rule_versions = min(
            candidates, key=lambda item: priorities[item[1]['reason']])
        result = self.tools.call('learn_rules', cutoff=cutoff, records=records, trigger=gate)
        result['trigger_execution_ids'] = [r['execution_id'] for r in scope_pending]
        result['gate'] = gate
        self._learning_jobs.append(result)
        if result.get('failure'):
            published = result.get('published')
            if published and gate['template_key'] in (
                    published['preferred_template_keys'] + published.get('avoided_template_keys', [])):
                # A draft written by this job does not make the same evidence new.
                rule_versions = {ref for ref in rule_versions if ref[0] != published['rule_id']}
                if published['status'] != 'retired':
                    rule_versions.add((published['rule_id'], published['rule_version']))
            counterexample = gate.get('counterevidence_execution_id')
            triggers = [r for r in scope_pending if r['template_key'] == gate['template_key']
                        and (r['execution_id'] == counterexample if counterexample is not None
                             else r['execution_id'] in evidence_ids and paired_native_comparison(r) is not None)
                        and (gate['reason'] != 'new_paired_regression' or r['execution_id'] in covered)]
            self._failed_learning_inputs[job_key] = {
                'evidence_ids': evidence_ids, 'rule_versions': rule_versions,
                'checked_version': self.store.version,
                'record': max(triggers, key=lambda r: (r['sequence'], r['execution_id'])),
            }
            processed = {r['execution_id'] for r in scope_pending if r['template_key'] == gate['template_key']
                         and (counterexample is None or r['execution_id'] == counterexample)}
            self._pending = [entry for entry in self._pending if entry[1] not in processed]
            return result, gate

        self._failed_learning_inputs.pop(job_key, None)
        self._learning_watermarks.setdefault(watermark, set()).update(covered)
        counterexample = gate.get('counterevidence_execution_id')
        processed = {r['execution_id'] for r in scope_pending if r['template_key'] == gate['template_key']
                     and (counterexample is None or r['execution_id'] == counterexample)}
        self._pending = [entry for entry in self._pending if entry[1] not in processed]
        if gate['reason'] != 'new_paired_support':
            evaluated = {r['execution_id'] for r in records if r['template_key'] == gate['template_key']}
            for key, event in list(self._cache_counterevidence.items()):
                if event['execution_id'] in evaluated:
                    self.invalidate_decision(event['base'])
                    self._learning_watermarks.setdefault(key[0], set()).add(key[1])
                    del self._cache_counterevidence[key]
        return result, gate

    def _learn_pending(self):
        if not self._pending:
            return None
        ids = [entry[1] for entry in self._pending]
        cutoff = self.store.max_sequence
        records = self.store.observations(cutoff=cutoff, limit=16)
        result = self.tools.call('learn_rules', cutoff=cutoff, records=records)
        result['trigger_execution_ids'] = ids
        if not result.get('failure'):
            self._pending.clear()
        self._learning_jobs.append(result)
        return result

    def flush_learning(self, *, closing=False):
        with self._learning_lock:
            cutoff = self.store.max_sequence
            gate = None
            update, updates = None, []
            if closing and self._last_learning_flush_cutoff == cutoff:
                if self._pending or self._cache_counterevidence or self._failed_learning_inputs:
                    gate = self._gate_event('deferred', 'learning_retry_pending')
            elif self._scoped_evidence_learning:
                for _ in range(len(self._pending) + len(self._cache_counterevidence) + len(self._failed_learning_inputs)):
                    if self.mode != 'learning' or not (self._pending or self._cache_counterevidence
                                                       or self._failed_learning_inputs):
                        break
                    current, gate = self._scoped_learn_pending(cutoff)
                    self._record_gate(gate)
                    if current is None:
                        if updates:
                            gate = updates[-1]['gate']
                        break
                    update = current
                    updates.append(update)
            else:
                update = self._learn_pending() if self.mode == 'learning' else None
            self._last_learning_flush_cutoff = cutoff
            result = {'update': update, 'jobs': len(self._learning_jobs),
                    'pending': len(self._pending) + len(self._failed_learning_inputs),
                    'pending_cache_reviews': len(self._cache_counterevidence),
                    'knowledge_version': self.store.version,
                    'learning_cost_ms': sum(j['learning_cost_ms'] for j in self._learning_jobs),
                    'llm_calls': sum(len(j['calls']) for j in self._learning_jobs)}
            if self._scoped_evidence_learning:
                result['updates'] = updates
                result['learning_gate'] = gate
                result['learning_gate_counts'] = {'by_status': dict(self._learning_gate_statuses),
                                                  'by_reason': dict(self._learning_gate_reasons)}
            return result
