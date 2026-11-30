"""Agent 1 controls query tools and coordinates feedback from Agent 2.

Compiler and execution tools retain their existing implementations. Decisions
use measured experience when applicable and model actions for uncertain choices.
"""
from __future__ import annotations

import copy
import hashlib
import math
import statistics
import time

from mataof.runtime import Act, AgentRuntime, Finish, Goal, ToolRegistry

from mataof.agents.optimization_decision.plans.descriptor import (
    action_key, template_key, validate_plan_dict,
)
from mataof.agents.optimization_decision.plans.generator import resource_plan_parameters
from mataof.agents.optimization_decision.plans.integration import plan_summary
from mataof.agents.learning_feedback import RuleStore
from mataof.agents.learning_feedback.agent import LearningFeedbackAgent, model_call, model_call_failure
from mataof.prompts.plan_decision import (
    CALIBRATION_PREFERENCE, REFERENCE_CASES_INSTRUCTION, REPLAN_INSTRUCTION,
    build_decision_payload, build_rule_instruction, candidate_calibration, candidate_ids_by_template,
    candidate_observations, candidate_rules,
)
from mataof.tools.inspect_plan import inspect_plan
from mataof.tools.propose_candidates import add_candidate, propose_candidates
from mataof.tools.propose_improvement import (
    deliver_execution, _is_counterevidence, _is_measured_native, _query_regressions, _improvement_options,
)
from mataof.tools.request_review import request_review
from mataof.tools.retrieve_cases import retrieve_cases
from mataof.agents.learning_feedback.protocol import (
    PERFORMANCE_EXECUTION_TIMING, SCOPE_VERSION, arguments, compact_calibration,
    compact_datanode_load, compact_scope, digest,
    parse_action, scope_of, scope_with_datanode_load, strings,
)
from mataof.agents.learning_feedback.store import (
    paired_native_comparison, paired_regression_evidence, paired_improvement_evidence,
    paired_latency_totals,
)


_MIN_CALIBRATION_SAMPLES = 5
_DECISION_CACHE_LIMIT = 256


def _qualified_profile(profile):
    ratio, samples = profile['relative_latency'], profile['samples']
    return (type(ratio) in (int, float) and math.isfinite(ratio) and ratio > 0
            and type(samples) is int and samples >= _MIN_CALIBRATION_SAMPLES)


def evidence_shortlist(candidates, context):
    """Keep Native and exact candidates supported by matching relative calibration."""
    plans = list(candidates)
    context = context or {}
    evidence = context.get('calibration_evidence')
    database = context.get('database_state') or {}
    fingerprint = context.get('environment_fingerprint') or database.get('cost_environment_fingerprint')
    audit = {'applied': False, 'reason': 'no_matching_calibration',
             'input_candidate_count': len(plans), 'eligible_candidate_count': len(plans)}
    if not isinstance(evidence, dict):
        return plans, audit
    artifact = evidence.get('calibration_artifact_sha256')
    fingerprints = evidence.get('environment_fingerprints')
    if (not context.get('query_family') or not database.get('data_scale_level')
            or not isinstance(artifact, str) or not artifact or not fingerprint
            or not isinstance(fingerprints, (tuple, list)) or fingerprint not in fingerprints):
        return plans, audit

    templates = {p['template_key'] for p in plans if p.get('equivalence') == 'exact'}
    profiles = compact_calibration(evidence, context, templates)['profiles']
    ratios = {}
    for profile in profiles:
        if _qualified_profile(profile):
            key, ratio = profile['template_key'], profile['relative_latency']
            ratios[key] = max(ratio, ratios.get(key, ratio))
    if not ratios:
        return plans, audit
    eligible = [p for p in plans if p.get('equivalence') == 'exact'
                and (p.get('plan_id') == 'baseline_single_df'
                     or ratios.get(p['template_key'], math.inf) <= 1.0)]
    audit.update(applied=True, reason='independent_calibration_at_or_below_native',
                 calibration_artifact_sha256=artifact, environment_fingerprint=fingerprint,
                 eligible_candidate_count=len(eligible), relative_latency_by_template=ratios)
    return eligible, audit


def _remember(cache, key, value):
    if key not in cache and len(cache) == _DECISION_CACHE_LIMIT:
        del cache[next(iter(cache))]
    cache[key] = value


def _optimization_outcome(native, attempts):
    """Select a measured plan for the latest execution scope."""
    scope = attempts[-1]['scope']
    outcome = {'status': 'unverified', 'scope': compact_scope(scope)}
    native_key = native.get('plan_key') or action_key(native)
    for record in attempts:
        if record['scope'] != scope:
            continue
        comparison = paired_native_comparison(record)
        if comparison is not None and comparison['latency_ratio'] < 1:
            source, plan_id, plan_key = 'candidate_execution', record['plan_id'], record['plan_key']
            latency, native_ms = comparison['observed_ms'], comparison['native_ms']
        elif comparison is not None:
            source, plan_id, plan_key = 'paired_native', native['plan_id'], native_key
            latency = native_ms = comparison['native_ms']
        elif _is_measured_native(record):
            source, plan_id, plan_key = 'native_execution', native['plan_id'], native_key
            latency = native_ms = record['latency_ms']
        else:
            continue
        ratio = latency / native_ms
        if ratio < outcome.get('latency_ratio', math.inf):
            outcome.update(status='verified', source=source, source_execution_id=record['execution_id'],
                           plan_id=plan_id, plan_key=plan_key, response_time_ms=latency,
                           native_ms=native_ms, latency_ratio=ratio)
    return outcome


def _trace_catalog(plans, ids_by_key):
    return [{**plan_summary(plan), 'plan_key': plan['plan_key'], 'template_key': plan['template_key'],
             'candidate_id': ids_by_key.get(plan['plan_key'])} for plan in plans]


def _decision_arguments(action, plan_keys_by_id):
    name, args = action['action'], action['arguments']
    if name in ('abstain', 'finish_optimization'):
        return arguments(args)
    if name in ('commit_plan', 'inspect_plan'):
        arguments(args, ('candidate_id',))
        candidate_id = args['candidate_id']
        if not isinstance(candidate_id, str) or candidate_id not in plan_keys_by_id:
            raise ValueError('Candidate ID outside the current catalog')
        return {'plan_key': plan_keys_by_id[candidate_id]}
    if name == 'propose_candidates':
        arguments(args, ('proposals',))
        proposals = args['proposals']
        if not isinstance(proposals, list) or not 1 <= len(proposals) <= 2:
            raise ValueError('Propose one or two resource combinations')
        return args

    option = 'limit' if name == 'retrieve_cases' else 'question'
    arguments(args, (), ('candidate_ids', option))
    ids = strings(args.get('candidate_ids', list(plan_keys_by_id)), maximum=12)
    if not set(ids) <= plan_keys_by_id.keys() or (name == 'request_review' and not ids):
        raise ValueError('Unknown candidate ID for '+name)
    if name == 'retrieve_cases':
        limit = args.get('limit', 8)
        if type(limit) is not int or not 1 <= limit <= 8:
            raise ValueError('Retrieval limit outside budget')
    else:
        question = args.get('question', '')
        if not isinstance(question, str) or len(question) > 300:
            raise ValueError('Invalid review question')
    resolved = {'plan_keys': [plan_keys_by_id[candidate_id] for candidate_id in ids]}
    if option in args:
        resolved[option] = args[option]
    return resolved


class DualAgentSession:
    def __init__(self, llm, rule_store=None, config=None, mode='dual_learning'):
        if llm is None or not callable(getattr(llm, 'chat', None)):
            raise ValueError('llm_plan_primary requires an available LLM client')
        self.config = dict(config or {})
        aliases = {'single': 'single', 'single_llm': 'single',
                   'frozen': 'frozen', 'dual_frozen': 'frozen',
                   'learning': 'learning', 'dual_learning': 'learning'}
        if mode not in aliases:
            raise ValueError('Unknown dual-agent mode')
        self.mode, self.llm = aliases[mode], llm
        self.disabled_agent = self.config.get('disabled_agent', 'none')
        self._fixed_selector = self.disabled_agent == 'optimization_decision'
        self._feedback_enabled = self.disabled_agent != 'learning_feedback'
        self._decision_generations = (3 if self.mode == 'single' or
                                      self.config.get('require_paired_evidence') is True else 2)
        self.store = rule_store or RuleStore(self.config.get('rules_path'))
        self.feedback = LearningFeedbackAgent(
            llm, self.store, self.config, mode=self.mode if self._feedback_enabled else 'frozen')
        self.feedback.confirm_decision = self._confirm_template_decision
        self.feedback.invalidate_decision = self._invalidate_template_cache
        self._learning_lock = self.feedback._learning_lock
        self._template_decision_reuse = (self.config.get('template_decision_reuse') is True
                                         and not self._fixed_selector)
        self._learned_rule_direct = self._fixed_selector or self.config.get('learned_rule_direct') is True
        self._rotate_unstable_templates = self.config.get('rotate_unstable_templates') is True
        self._scoped_evidence_learning = self.config.get('scoped_evidence_learning') is True
        self._native_only_direct = self.config.get('native_only_direct') is True
        self._lightweight_plan_runtime = self.config.get('lightweight_plan_runtime') is True
        self._template_decisions = {}
        self._latest_template_keys = {}
        self._decisions_awaiting_execution = {}
        self._verified_native_pair_conditions = set()

    def close(self):
        self.store.close()

    def run_task(self, inputs, *, load_queries, execute_query, progress_fn=None, batch_fn=None):
        """Agent 1 owns the input queue; adapters implement tools and presentation."""
        tools = ToolRegistry()
        tools.register('load_queries', load_queries, side_effect='read')
        traces = []
        for item in inputs:
            started = time.perf_counter()
            queries = tools.call('load_queries', item=item)
            input_action = {'agent': 'fixed_selector' if self._fixed_selector else 'optimization_decision',
                            'tool': 'load_queries',
                            'decision_source': 'fixed_selector' if self._fixed_selector else 'policy',
                            'reason': '读取任务输入并取得查询列表',
                            'input_kind': item['kind'], 'query_count': len(queries),
                            'elapsed_ms': (time.perf_counter()-started)*1000}
            batch = []
            for query in queries:
                trace = execute_query(query, [input_action])
                batch.append(trace)
                if progress_fn is not None:
                    progress_fn()
            traces.extend(batch)
            if batch_fn is not None:
                batch_fn(item, batch, time.perf_counter()-started)
        return traces

    def run_query(self, request, tools, *, tool_calls):
        """Choose prerequisite tools; evidence/model actions control execution and stopping."""
        if self._fixed_selector:
            for name in ('analyze_query', 'generate_candidates', 'optimize_query'):
                started = time.perf_counter()
                outcome = tools.call(name)
                entry = {'agent': 'fixed_selector', 'tool': name, 'decision_source': 'fixed_selector',
                         'ok': True, 'elapsed_ms': (time.perf_counter()-started)*1000}
                if name in ('analyze_query', 'generate_candidates'):
                    entry['observation'] = outcome
                tool_calls.append(entry)
            return tools.call('complete_query', outcome=outcome)

        def policy(ctx, registry):
            observation = ctx.last_observation
            if observation is not None:
                entry = {'agent': 'optimization_decision', 'tool': observation.tool,
                         'decision_source': 'policy', 'ok': observation.ok,
                         'elapsed_ms': observation.elapsed_ms}
                if observation.ok and observation.tool in ('analyze_query', 'generate_candidates'):
                    entry['observation'] = observation.value
                tool_calls.append(entry)
                if not observation.ok:
                    raise RuntimeError(observation.error)
                if observation.tool == 'optimize_query':
                    return Finish(observation.value, reason='execution_and_feedback_complete')
            if 'analysis' not in request:
                return Act('analyze_query', reason='缺少查询分析，调用解析工具或复用解析结果')
            if 'candidates' not in request:
                return Act('generate_candidates', reason='根据解析结果取得可执行候选')
            return Act('optimize_query', reason='按有效经验或模型动作选案，执行并处理 Agent 2 反馈')

        runtime = AgentRuntime('optimization_decision', tools, policy)
        outcome = runtime.run(Goal('等价执行查询，以 Native 为基准选案并利用反馈决定是否继续', max_steps=4))
        return tools.call('complete_query', outcome=outcome.result)

    def _visible_rules(self, scope, version, cutoff, *, limit=4, diagnostics=None, recent=None):
        return self.feedback._visible_rules(scope, version, cutoff, limit=limit,
                                            diagnostics=diagnostics, recent=recent)

    @staticmethod
    def _current_rule_support(rule, records):
        return LearningFeedbackAgent._current_rule_support(rule, records)

    @staticmethod
    def _visible_rule_digest(rules):
        return digest([(rule['rule_id'], rule['rule_version']) for rule in rules])

    def _select_learned_plan(self, rules, scope, version, cutoff, catalog, *, support=None, recent=None):
        """Rank eligible active preferences by their current-scope paired totals."""
        preferred = {template: rule for rule in rules if rule['status'] == 'active'
                     for template in rule['preferred_template_keys']}
        blocked = {template for rule in rules if rule['status'] == 'active'
                   for template in rule.get('avoided_template_keys', [])}
        blocked.update(template for rule in rules if rule['status'] == 'contested'
                       for template in rule['preferred_template_keys'])
        records = (self.store.recent_template_observations(scope, cutoff=cutoff)
                   if recent is None else recent)
        matches = [plan for plan in catalog.values()
                   if plan['template_key'] in preferred and plan['template_key'] not in blocked
                   and not any(record['template_key'] == plan['template_key']
                               and record['sequence'] > preferred[plan['template_key']]['effective_after_sequence']
                               and _is_counterevidence(record) for record in records)]
        if support is None:
            cohorts = {}
            for record in records:
                cohorts.setdefault(record['template_key'], []).append(record)
            support = {key: stats for key, facts in cohorts.items()
                       if (stats := paired_improvement_evidence(facts)) is not None}
        matches = [plan for plan in matches if plan['template_key'] in support]
        if not matches or self.store.version != version:
            return None
        matches.sort(key=lambda plan: (
            support.get(plan['template_key'], {}).get('total_relative_latency', math.inf), plan['plan_key']))
        plan = matches[0]
        rule = preferred[plan['template_key']]
        ranking = [{'plan_key': p['plan_key'], 'template_key': p['template_key'],
                    'paired_statistics': support.get(p['template_key'])} for p in matches]
        return plan, f"{rule['rule_id']}@{rule['rule_version']}", ranking

    @staticmethod
    def _summary(plan, candidate_id):
        ep = plan.get('exec_params') or {}
        return {'candidate_id': candidate_id,
                'plan_id': plan.get('plan_id'), 'family': plan.get('family'),
                'parts': len(plan.get('subqueries') or []),
                'parallelism': ep.get('parallelism'), 'fetch_size': ep.get('fetch_size'),
                'merge_mode': (plan.get('merge') or {}).get('mode'),
                'partition_key': (plan.get('partition') or {}).get('key'),
                'partition_assignment': (plan.get('partition') or {}).get('assignment'),
                'aggregation_mode': (plan.get('aggregation') or {}).get('mode'),
                'equivalence': plan.get('equivalence'), 'risk': plan.get('risk')}

    def execute_with_replan(self, execute, *, read_datanode_load=None, record_attempt=None,
                            read_pair_budget=None, **request):
        deadline = time.monotonic() + float(self.config.get('decision_deadline_ms', 10000))/1000
        first = self.decide(**request, deadline=deadline)
        plan = first['selected_plan']
        info = execute(first, defer_fallback=plan['family'] != 'baseline')
        execution = info['execution']
        failed = execution['execution_status'] in ('failed', 'timeout')
        improvement = None
        if record_attempt is not None:
            native = next(p for p in request['candidates'] if p.get('plan_id') == 'baseline_single_df')
            first_record = record_attempt(first, info, 1)
            request['paired_native_remaining'] = read_pair_budget()
            improvement = self._review_attempt(first, first_record, request, step=1)
            first['meta']['optimization_outcome'] = _optimization_outcome(native, [first_record])
            if not failed and improvement is None:
                review = first['meta']['execution_reviews'][0]
                first['meta']['optimization_stop_reason'] = (
                    'execution_review_failed' if review.get('error') else
                    review.get('skip_reason', 'no_improvement_proposed'))
        if not failed and improvement is None:
            return first, info, None

        remaining = [p for p in first.get('candidates', request['candidates'])
                     if (p.get('plan_key') != plan['plan_key'] or p['family'] == 'baseline')
                     and p.get('plan_key') in first['meta']['candidate_plan_keys'].values()]
        if failed and first['meta']['decision_source'] in ('shared_policy_trial', 'policy_coverage_trial'):
            remaining = [p for p in remaining if p['family'] == 'baseline']
        if read_datanode_load is not None:
            request['context'] = scope_with_datanode_load(request['context'], read_datanode_load())
        request['candidates'] = remaining
        if improvement is not None:
            decision_started = time.perf_counter()
            measured_native_scope = (first_record['scope']
                                     if (paired_native_comparison(first_record) is not None
                                         or _is_measured_native(first_record)) else None)
            final = self.decide(**request, improvement_context=improvement,
                                measured_native_scope=measured_native_scope)
            final_meta = final['meta']
            if (final_meta.get('optimization_stop_reason') or not final_meta['decision_valid']
                    or final['selected_plan']['plan_key'] == plan['plan_key']):
                first['meta']['stopping_decision_ms'] = (time.perf_counter()-decision_started)*1000
                first['meta']['llm_calls'] += final_meta['llm_calls']
                first['meta']['actions'] += final_meta['actions']
                first['meta']['bus'] += final_meta['bus']
                if 'proposed_candidate_ids' in final_meta:
                    first['meta']['improvement_candidates'] = {
                        key: final_meta['candidate_plan_keys'][key] for key in final_meta['proposed_candidate_ids']}
                first['meta']['optimization_stop_reason'] = (final_meta.get('optimization_stop_reason')
                    or final_meta.get('failure') or 'proposal_not_executed')
                first['meta']['improvement_disposition'] = 'stopped'
                return first, info, None
            selected = final['selected_plan']
            final['meta']['improvement_disposition'] = (
                'native' if selected['family'] == 'baseline' else
                'adopted' if resource_plan_parameters(selected) == improvement['suggestion']['parameters'] else 'adjusted')
        else:
            metrics = execution['metrics']
            observation = {
                'plan_key': plan['plan_key'], 'execution_status': execution['execution_status'],
                'failure_reason': execution['failure_reason'],
                'failed_part': metrics.get('plan_failed_part'),
                'latency_ms': metrics.get('response_time_ms'),
            }
            if 'datanode_load' in metrics:
                observation['datanode_load'] = metrics['datanode_load']
            decision_started = time.perf_counter()
            final = self.decide(**request, execution_observation=observation)
            if plan['family'] == 'baseline' and (
                    not final['meta']['decision_valid']
                    or final['meta'].get('optimization_stop_reason')
                    or final['selected_plan']['plan_key'] == plan['plan_key']):
                meta = first['meta']
                meta['stopping_decision_ms'] = (time.perf_counter()-decision_started)*1000
                for key in ('llm_calls', 'actions', 'bus'):
                    meta[key] += final['meta'][key]
                meta['replan_observation'] = observation
                meta['optimization_stop_reason'] = (final['meta'].get('optimization_stop_reason')
                    or final['meta'].get('failure') or 'no_alternative_after_native_failure')
                return first, info, None
        # Native has already exhausted its recovery; an alternative must not fall back to it again.
        if failed and plan['family'] == 'baseline':
            final['meta']['skip_native_pair'] = True
        final_info = execute(final, defer_fallback=failed and plan['family'] == 'baseline')
        if record_attempt is not None:
            record = record_attempt(final, final_info, 2)
            self._review_attempt(final, record, request, step=2)
            final['meta']['execution_reviews'] = first['meta']['execution_reviews'] + final['meta']['execution_reviews']
            final['meta']['optimization_stop_reason'] = 'execution_round_limit'
            final['meta']['optimization_outcome'] = _optimization_outcome(native, [first_record, record])
        final['meta']['llm_calls'] = first['meta']['llm_calls'] + final['meta']['llm_calls']
        final['meta']['actions'] = first['meta']['actions'] + final['meta']['actions']
        final['meta']['bus'] = first['meta']['bus'] + final['meta']['bus']
        final['meta']['feedback_tool_calls'] = (first['meta'].get('feedback_tool_calls', [])
                                                + final['meta'].get('feedback_tool_calls', []))
        if first['meta'].get('strategy_updates') or final['meta'].get('strategy_updates'):
            final['meta']['strategy_updates'] = (first['meta'].get('strategy_updates', [])
                                                + final['meta'].get('strategy_updates', []))
        if improvement is None:
            final['meta']['replan_observation'] = observation
        return final, final_info, (first, info)

    def _review_attempt(self, result, record, request, *, step):
        if not self._feedback_enabled:
            result['meta'].setdefault('execution_reviews', []).append({
                'execution_id': record['execution_id'], 'plan_key': record['plan_key'],
                'status': 'skipped', 'skip_reason': 'learning_feedback_disabled',
                'cost_ms': 0.0, 'calls': [], 'actions': [], 'improvement': None})
            return None
        improvement, bus = deliver_execution(self.feedback, result, record, request, step=step)
        result['meta']['bus'].extend(bus)
        return improvement

    def _native_pair_policy(self, selected, meta, scope):
        """Recheck a supported condition once per session, then reuse its evidence."""
        if selected['family'] == 'baseline' or meta.get('paired_trial'):
            return
        source = meta['decision_source']
        if source in ('learned_policy_direct', 'fixed_policy'):
            selection = meta['learned_policy_selection']
            recommendation = next(r for r in selection['ranking']
                                  if r['strategy_key'] == selection['selected_strategy_key'])
            if (recommendation['experience_source'] != 'dataset'
                    or recommendation['paired_samples'] < 3 or recommendation['query_group_count'] < 2
                    or recommendation['selection_ratio'] >= 1):
                return
            conditions = [{k: condition[k] for k in ('feature', 'operator', 'threshold')}
                          for condition in recommendation['conditions']]
            condition = [recommendation['family_key'], recommendation['target_dataset'],
                         recommendation['parameters'], recommendation['feature_values']['load_bucket'],
                         conditions]
        elif source in ('learned_rule_direct', 'fixed_rule'):
            statistics = next(r['paired_statistics'] for r in meta['learned_rule_selection']
                              if r['plan_key'] == selected['plan_key'])
            if statistics is None:
                return
            condition = [scope, meta['rule_ids'], selected['template_key']]
        elif source == 'query_evidence_direct':
            condition = [scope, meta['query_evidence_reuse']['plan_key']]
        else:
            return
        key = digest(condition)
        meta['native_pair_policy'] = {'condition_key': key, 'scope_sha256': digest(scope),
                                      'reason': 'condition_recheck'}
        if key in self._verified_native_pair_conditions:
            meta.update(skip_native_pair=True, paired_native_skip_reason='verified_policy_reuse')
            meta['native_pair_policy']['reason'] = 'verified_policy_reuse'

    def confirm_native_pair(self, meta, observation):
        policy = meta.get('native_pair_policy')
        if policy is None:
            return
        key = policy['condition_key']
        comparison = paired_native_comparison(observation)
        if (comparison is not None and comparison['latency_ratio'] < 1
                and digest(scope_of(observation['context'], observation['analysis'])) == policy['scope_sha256']):
            self._verified_native_pair_conditions.add(key)
        elif (comparison is not None or observation['execution_status'] != 'success'
                or observation.get('fallback') or observation.get('equivalent') is False):
            self._verified_native_pair_conditions.discard(key)

    def decide(self, *, query, analysis, candidates, context, sequence, query_id,
               deadline=None, execution_observation=None, paired_native_remaining=None,
               prepare_proposals=None, plan_trace=None, improvement_context=None,
               measured_native_scope=None):
        if type(sequence) is not int or sequence < 1:
            raise ValueError('Positive request sequence required')
        plans = []
        for candidate in candidates:
            plan = candidate
            valid, error = validate_plan_dict(plan)
            if valid is None:
                raise ValueError('Invalid compiler candidate: '+str(error))
            if plan.get('equivalence') != 'exact':
                continue
            # Resource identities were already checked by validate_plan_dict.
            # Legacy descriptors need identities added without mutating the caller.
            if 'plan_key' not in plan:
                plan = {**plan, 'plan_key': action_key(plan),
                        'template_key': plan.get('template_key', template_key(plan))}
            plans.append(plan)
        if not plans or len(plans) > 12 or len({p['plan_key'] for p in plans}) != len(plans):
            raise ValueError('Expected 1..12 distinct exact compiler candidates')
        baseline = next((p for p in plans if p.get('plan_id') == 'baseline_single_df'), None)
        if baseline is None:
            raise ValueError('A Native baseline candidate is required')
        fixed_order = [p['plan_key'] for p in plans] if self._fixed_selector else []
        executed_plan_keys = ({improvement_context['execution']['plan_key']}
                              if improvement_context is not None else set())
        if execution_observation is not None:
            executed_plan_keys.add(execution_observation['plan_key'])
        probe_id = (self.config.get('paired_sample_plan_id') if not self._fixed_selector
                    and execution_observation is None and improvement_context is None
                    and (paired_native_remaining is None or paired_native_remaining > 0) else None)
        probe = None
        if probe_id is not None:
            probe = next((p for p in plans if p['plan_id'] == probe_id and p is not baseline), None)
            if probe is None:
                raise ValueError('paired_sample_plan_id must name a compiled exact non-baseline plan')
        # Context is read-only throughout decision/review. The independent
        # calibration artifact may cover the whole corpus, so do not clone it
        # for every request when the lightweight path is enabled.
        context = (dict(context or {}) if self._lightweight_plan_runtime
                   else copy.deepcopy(context or {}))
        evidence_gate = {'applied': False, 'reason': 'disabled',
                         'input_candidate_count': len(plans), 'eligible_candidate_count': len(plans)}
        scope = scope_of(context, analysis)
        paired_native_measured = improvement_context is not None and measured_native_scope == scope
        if paired_native_measured:
            executed_plan_keys.add(baseline['plan_key'])
        learned_improvement = (improvement_context is not None
                               and improvement_context['suggestion'].get('source') == 'learned_policy')
        version, cutoff = self.store.version, sequence if learned_improvement else sequence-1
        require_evidence = self._fixed_selector or self.config.get('require_paired_evidence') is True
        paired_decision = (require_evidence and self.mode == 'learning' and execution_observation is None
                           and paired_native_remaining is not None)
        trial_enabled = paired_decision and paired_native_remaining > 0
        policy_reuse_only = (paired_decision and not trial_enabled and improvement_context is None
                             and scope.get('scope_version') == SCOPE_VERSION)
        if self._template_decision_reuse and not trial_enabled and not policy_reuse_only:
            calibration_input = plans
            plans, evidence_gate = evidence_shortlist(plans, context)
            if plan_trace is not None and evidence_gate['applied']:
                retained = {p['plan_key'] for p in plans}
                plan_trace.append({'stage': '独立校准筛选', 'evidence_gate': dict(evidence_gate),
                                   'removed': _trace_catalog(
                                       (p for p in calibration_input if p['plan_key'] not in retained), {})})
        rotate = self._rotate_unstable_templates and self.mode == 'learning'
        recent = (self.store.recent_template_observations(scope, cutoff=cutoff)
                  if require_evidence or rotate else [])
        rule_evaluation = []
        visible = (self._visible_rules(scope, version, cutoff, limit=None,
                                       diagnostics=rule_evaluation, recent=recent)
                   if require_evidence else None)
        protected = {key for rule in (visible or []) if rule['status'] == 'active'
                     for key in rule['preferred_template_keys']}
        candidate_limit = self.config.get('max_candidates', 12)
        proposal_options, compile_proposal = [], None
        if (visible and prepare_proposals and candidate_limit > 1 and self._learned_rule_direct
                and execution_observation is None and probe is None and improvement_context is None):
            missing = protected - {p['template_key'] for p in plans}
            for rule in visible or []:
                targets = missing.intersection(rule['preferred_template_keys'])
                if rule['status'] != 'active' or not targets:
                    continue
                evidence = self.store.observations(scope, cutoff=cutoff,
                                                   execution_ids=rule['supporting_execution_ids'])
                for record in evidence:
                    parameters = record.get('plan_parameters')
                    template = record['template_key']
                    if template not in targets or not parameters:
                        continue
                    if compile_proposal is None:
                        proposal_options, compile_proposal = prepare_proposals()
                    rebuilt = compile_proposal(parameters)
                    if (rebuilt is not None and rebuilt['template_key'] == template and
                            (not evidence_gate['applied'] or
                             evidence_gate['relative_latency_by_template'].get(template, math.inf) <= 1)):
                        before_rebuild = plans
                        plans = add_candidate(plans, rebuilt, candidate_limit, protected)
                        if plan_trace is not None:
                            retained = {p['plan_key'] for p in plans}
                            plan_trace.append({'stage': '偏好规则重编译',
                                               'rule_id': f"{rule['rule_id']}@{rule['rule_version']}",
                                               'candidate': _trace_catalog([rebuilt], {})[0],
                                               'admitted': rebuilt['plan_key'] in retained,
                                               'evicted_plan_keys': [p['plan_key'] for p in before_rebuild
                                                                     if p['plan_key'] not in retained]})
                        targets.remove(template)
                        missing.discard(template)
        before_filter = plans
        deferred_templates = []
        cohorts = {}
        for record in recent:
            comparison = paired_native_comparison(record)
            if comparison is not None:
                cohorts.setdefault(record['template_key'], []).append((record, comparison))
        if rotate:
            deferred_templates = sorted(
                template for template, pairs in cohorts.items()
                if len(pairs) >= 3
                and len({record.get('query_group') or record['query_id'] for record, _ in pairs}) >= 2
                and any(comparison['degraded'] for _, comparison in pairs)
            )
            if not trial_enabled and not policy_reuse_only:
                plans = [p for p in plans if p['plan_id'] == 'baseline_single_df'
                         or p['template_key'] not in deferred_templates]
                evidence_gate['eligible_candidate_count'] = len(plans)
        support, citations = {}, {}
        evidence_records = {}
        qualified_regressions = {}
        query_regressions = {}
        blocked, strict_blocked = set(), set()
        if require_evidence:
            blocked = {key for rule in visible if rule['status'] == 'active'
                       for key in rule.get('avoided_template_keys', [])}
            blocked.update(r['template_key'] for r in recent if _is_counterevidence(r, include_performance=False))
            if improvement_context is not None:
                blocked.add(improvement_context['attempted_template'])
            query_group = hashlib.sha256(query.encode()).hexdigest()
            query_facts = self.store.recent_query_observations(scope, query_group, cutoff=cutoff)
            query_cohorts = {}
            for fact in query_facts:
                pair = paired_native_comparison(fact)
                if pair is not None:
                    query_cohorts.setdefault(fact['template_key'], []).append((fact, pair))
            query_regressions = _query_regressions(query_cohorts, query_group)
            blocked.update(query_regressions)
            candidate_templates = {p['template_key'] for p in plans}
            for template, pairs in cohorts.items():
                if template not in candidate_templates and not (trial_enabled or policy_reuse_only):
                    continue
                records = [r for r in recent if r['template_key'] == template]
                if ((trial_enabled or policy_reuse_only)
                        and (regression := paired_regression_evidence(records)) is not None):
                    qualified_regressions[template] = regression
                    continue
                stats = paired_improvement_evidence(records)
                if stats is not None:
                    support[template] = stats
                    evidence = [r for r, c in pairs if c['latency_ratio'] < 1][:3]
                    citations[template] = {r['execution_id'] for r in evidence}
                    evidence_records[template] = evidence
            blocked.update(qualified_regressions)
            if policy_reuse_only:
                blocked.update(key for rule in visible if rule['status'] == 'contested'
                               for key in rule['preferred_template_keys'])
            strict_blocked = blocked | set(deferred_templates)
            strict_blocked.update(r['template_key'] for r in recent if _is_counterevidence(r))
            strict_blocked.update(key for rule in visible if rule['status'] == 'contested'
                                  for key in rule['preferred_template_keys'])
            plans = [p for p in plans if p is baseline or (
                p['template_key'] not in blocked if trial_enabled or policy_reuse_only else
                p['template_key'] in support and p['template_key'] not in strict_blocked)]
            evidence_gate.update(runtime_paired_evidence=True, paired_trial_enabled=trial_enabled,
                                 eligible_candidate_count=len(plans))
            if qualified_regressions:
                evidence_gate['blocked_paired_regressions'] = qualified_regressions
            if query_regressions:
                evidence_gate['blocked_query_regressions'] = query_regressions
        if probe is not None and all(p['plan_key'] != probe['plan_key'] for p in plans):
            plans.append(probe)
        # Only the admitted catalog reaches tools/the model. Snapshot it here,
        # after validating every input, instead of copying all rejected plans.
        plans = [copy.deepcopy(plan) for plan in plans]
        baseline = next(p for p in plans if p.get('plan_id') == 'baseline_single_df')
        catalog = {p['plan_key']: p for p in plans}
        ids_by_key = {key: f'P{index:02d}' for index, key in enumerate(catalog, start=1)}
        plan_keys_by_id = {candidate_id: key for key, candidate_id in ids_by_key.items()}
        ids_by_template = candidate_ids_by_template(plans, ids_by_key)
        if plan_trace is not None:
            screened = _trace_catalog(before_filter, ids_by_key)
            for row in screened:
                template = row['template_key']
                rules_for_plan = [
                    {'rule_id': f"{rule['rule_id']}@{rule['rule_version']}", 'status': rule['status'],
                     'direction': 'avoid' if template in rule.get('avoided_template_keys', []) else 'prefer'}
                    for rule in visible or []
                    if template in rule['preferred_template_keys'] + rule.get('avoided_template_keys', [])]
                pairs = cohorts.get(template, [])
                comparisons = [comparison for _, comparison in pairs]
                evidence = {
                    'matched_facts': len(pairs),
                    'distinct_query_groups': len({r.get('query_group') or r['query_id'] for r, _ in pairs}),
                    'degraded_count': sum(c['degraded'] for c in comparisons),
                    'median_relative_latency': statistics.median(c['latency_ratio'] for c in comparisons)
                    if comparisons else None,
                    **paired_latency_totals(comparisons),
                    'evidence_ids': sorted(citations.get(template, ())),
                }
                counterevidence = [r['execution_id'] for r in recent
                                   if r['template_key'] == template and _is_counterevidence(r)]
                limits = []
                if any(r['status'] == 'active' and r['direction'] == 'avoid' for r in rules_for_plan):
                    limits.append('活跃规避规则')
                if counterevidence:
                    limits.append('近期反证')
                if template in qualified_regressions:
                    limits.append('已达配对退化门槛')
                elif template in deferred_templates:
                    limits.append('近期配对退化')
                if template in query_regressions:
                    limits.append('同一 SQL 重复配对退化')
                if any(r['status'] == 'contested' and r['direction'] == 'prefer' for r in rules_for_plan):
                    limits.append('偏好规则存在争议')
                if require_evidence and row['family'] != 'baseline' and template not in support:
                    limits.append('正向配对证据未达门槛')
                if row['candidate_id'] is None:
                    disposition = '淘汰'
                elif row['family'] == 'baseline':
                    disposition = '保留 Native'
                elif probe is not None and row['plan_key'] == probe['plan_key']:
                    disposition = '定向配对'
                elif template in support and template not in strict_blocked:
                    disposition = '合格正向证据'
                elif trial_enabled:
                    disposition = '可配对试跑'
                else:
                    disposition = '保留'
                row.update(disposition=disposition, evidence_limits=limits, rules=rules_for_plan,
                           paired_native=evidence, counterevidence_ids=counterevidence)
            plan_trace.append({'stage': '候选筛选', 'scope': compact_scope(scope), 'knowledge_version': version,
                               'evidence_cutoff': cutoff, 'paired_native_remaining': paired_native_remaining,
                               'evidence_gate': dict(evidence_gate), 'replan_observation': execution_observation,
                               'candidates': screened})
        identity = {'schema_version': 1, 'query_id': str(query_id),
                    'candidate_set_hash': digest(plan_keys_by_id), 'knowledge_version': version}
        started = time.monotonic()
        if deadline is None:
            deadline = started+float(self.config.get('decision_deadline_ms', 10000))/1000
        meta = {'llm_success': False, 'decision_valid': False, 'fresh_llm_action': False,
                'decision_source': 'safety_fallback',
                'proposed_plan_key': None, 'executed_plan_key': None,
                'knowledge_version': version, 'visible_execution_sequence': cutoff,
                'candidate_set_hash': identity['candidate_set_hash'],
                'candidate_plan_keys': plan_keys_by_id, 'llm_calls': [],
                'learning_cost_ms': 0.0, 'actions': [], 'rule_ids': [], 'failure': None,
                'bus': [], 'mode': self.mode, 'disabled_agent': self.disabled_agent,
                'candidate_evidence_gate': evidence_gate,
                'rule_evaluation': rule_evaluation,
                'template_decision_reuse': {'enabled': self._template_decision_reuse, 'hit': False}}
        if 'datanode_load' in context:
            meta['decision_load'] = context['datanode_load']
        native_failed = execution_observation is not None and baseline['plan_key'] in executed_plan_keys
        if native_failed and (len(plans) == 1 or self._fixed_selector):
            meta.update(decision_valid=True, decision_source='replan_stopped',
                        optimization_stop_reason='no_alternative_after_native_failure',
                        decision_cost_ms=(time.monotonic()-started)*1000)
            return {'selected_plan': baseline, 'meta': meta, 'decision_status': 'success'}
        if self._fixed_selector and execution_observation is not None:
            meta.update(decision_valid=True, decision_source='fixed_failure_native',
                        proposed_plan_key=baseline['plan_key'],
                        decision_cost_ms=(time.monotonic()-started)*1000)
            return {'selected_plan': baseline, 'meta': meta, 'decision_status': 'success'}
        if probe is not None:
            meta.update(decision_valid=True, decision_source='paired_sample',
                        proposed_plan_key=probe['plan_key'],
                        decision_cost_ms=(time.monotonic()-started)*1000)
            return {'selected_plan': catalog[probe['plan_key']], 'meta': meta, 'decision_status': 'success'}
        if deferred_templates and not trial_enabled and not policy_reuse_only:
            meta['deferred_template_keys'] = deferred_templates
            if len(plans) == 1 and improvement_context is None:
                meta.update(decision_valid=True, decision_source=(
                    'fixed_native' if self._fixed_selector else 'exploration_native_direct'),
                            proposed_plan_key=baseline['plan_key'],
                            decision_cost_ms=(time.monotonic()-started)*1000)
                return {'selected_plan': baseline, 'meta': meta, 'decision_status': 'success'}
        request_key = (sequence, str(query_id))
        reuse_key = None
        rules = None
        direct_rules = None
        if self._learned_rule_direct and execution_observation is None and improvement_context is None:
            direct_rules = visible if require_evidence else self._visible_rules(scope, version, cutoff, limit=None)
            rules = direct_rules[-4:]
        if self._scoped_evidence_learning:
            if rules is None:
                rules = self._visible_rules(scope, version, cutoff)
            meta['visible_rule_digest'] = self._visible_rule_digest(rules)
            meta['template_decision_reuse']['visible_rule_digest'] = meta['visible_rule_digest']
        if evidence_gate['applied'] and execution_observation is None and not require_evidence and improvement_context is None:
            eligible = tuple(sorted(ids_by_template))
            scope_hash = digest(scope)
            artifact = evidence_gate['calibration_artifact_sha256']
            reuse_key = (scope_hash, eligible, artifact, meta.get('visible_rule_digest', version))
            reuse = meta['template_decision_reuse']
            reuse.update(scope_sha256=scope_hash, eligible_template_keys=list(eligible),
                         calibration_artifact_sha256=artifact, knowledge_version=version)
            if self._native_only_direct and len(plans) == 1 and plans[0]['plan_key'] == baseline['plan_key']:
                meta.update(decision_valid=True, decision_source='calibration_native_direct',
                            proposed_plan_key=baseline['plan_key'],
                            decision_cost_ms=(time.monotonic()-started)*1000)
                return {'selected_plan': copy.deepcopy(baseline), 'meta': meta, 'decision_status': 'success'}
            with self._learning_lock:
                cached = self._template_decisions.get(reuse_key)
                if cached is None and self._scoped_evidence_learning:
                    old_key = self._latest_template_keys.get(reuse_key[:3])
                    old = self._template_decisions.get(old_key)
                    if old is not None:
                        previous = set(old.get('validated_rule_refs', ()))
                        current_refs = {(r['rule_id'], r['rule_version']) for r in rules}
                        added = [r for r in rules if (r['rule_id'], r['rule_version']) not in previous]
                        if (previous <= current_refs and added and self.store.version == version
                                and old['source_sequence'] <= cutoff
                                and len(ids_by_template.get(old['template_key'], [])) == 1 and
                                all(r['status'] == 'active' and r['rule_version'] == 1
                                    and r.get('parent_version') is None and not r.get('avoided_template_keys')
                                    and r['preferred_template_keys'] == [old['template_key']] for r in added)):
                            cached = {**old, 'validated_rule_refs': sorted(current_refs),
                                      'cache_revalidated': True, 'validated_knowledge_version': version}
                            _remember(self._template_decisions, reuse_key, cached)
                            _remember(self._latest_template_keys, reuse_key[:3], reuse_key)
                if cached is not None and cached['source_sequence'] <= cutoff and self.store.version == version:
                    matches = ids_by_template.get(cached['template_key'], [])
                    if len(matches) == 1:
                        selected = catalog[plan_keys_by_id[matches[0]]]
                        key = selected['plan_key']
                        source = 'llm_template_reuse'
                        _remember(self._decisions_awaiting_execution, request_key,
                                  (reuse_key, version, key, selected['template_key'], source, cached))
                        reuse.update(cached, hit=True, bound_plan_key=key)
                        meta.update(decision_valid=True, decision_source=source, proposed_plan_key=key,
                                    decision_cost_ms=(time.monotonic()-started)*1000)
                        return {'selected_plan': copy.deepcopy(selected), 'meta': meta,
                                'decision_status': 'success'}
        if direct_rules:
            qualified = ({key: plan for key, plan in catalog.items()
                          if plan['template_key'] in support and plan['template_key'] not in strict_blocked}
                         if trial_enabled or policy_reuse_only else catalog)
            direct = self._select_learned_plan(direct_rules, scope, version, cutoff, qualified,
                                               support=support if require_evidence else None,
                                               recent=recent if require_evidence or rotate else None)
            if direct is not None:
                selected, rule_ref, ranking = direct
                meta.update(decision_valid=True, decision_source=(
                    'fixed_rule' if self._fixed_selector else 'learned_rule_direct'),
                            proposed_plan_key=selected['plan_key'], rule_ids=[rule_ref],
                            learned_rule_selection=ranking,
                            decision_cost_ms=(time.monotonic()-started)*1000)
                if plan_trace is not None:
                    plan_trace.append({'stage': '偏好规则择优', 'rule_id': rule_ref,
                                       'selected_plan_key': selected['plan_key'], 'ranking': ranking})
                self._native_pair_policy(selected, meta, scope)
                return {'selected_plan': copy.deepcopy(selected), 'meta': meta, 'candidates': plans,
                        'decision_status': 'success'}
        def bind_parameters(parameters):
            nonlocal proposal_options, compile_proposal
            candidate = next((p for p in plans if resource_plan_parameters(p) == parameters), None)
            if candidate is None and prepare_proposals is not None and candidate_limit > 1:
                if compile_proposal is None:
                    proposal_options, compile_proposal = prepare_proposals()
                candidate = compile_proposal(parameters)
            return candidate

        def direct_choice(selected, **selection_meta):
            nonlocal plans
            if selected['plan_key'] not in {p['plan_key'] for p in plans}:
                admitted = add_candidate(plans, selected, candidate_limit, protected)
                if not any(p['plan_key'] == selected['plan_key'] for p in admitted):
                    return None
                plans = admitted
            bindings = {f'P{index:02d}': p['plan_key'] for index, p in enumerate(plans, start=1)}
            evidence_gate['eligible_candidate_count'] = len(plans)
            meta.update(decision_valid=True, proposed_plan_key=selected['plan_key'],
                        candidate_set_hash=digest(bindings), candidate_plan_keys=bindings,
                        decision_cost_ms=(time.monotonic()-started)*1000, **selection_meta)
            self._native_pair_policy(selected, meta, scope)
            return {'selected_plan': copy.deepcopy(selected), 'meta': meta,
                    'candidates': plans, 'decision_status': 'success'}

        if self._fixed_selector and improvement_context is not None:
            suggestion = improvement_context['suggestion']
            candidate = bind_parameters(suggestion['parameters']) if trial_enabled else None
            if (candidate is not None and candidate['family'] != 'baseline'
                    and candidate['template_key'] not in blocked
                    and candidate['plan_key'] not in executed_plan_keys):
                result = direct_choice(candidate, decision_source='fixed_feedback_proposal', paired_trial=True,
                    improvement_candidate_origin=('existing' if candidate['plan_key'] in catalog else 'new_compiled'))
                if result is not None:
                    return result
            return direct_choice(baseline, decision_source='fixed_native',
                                 optimization_stop_reason='no_executable_feedback_proposal')

        if learned_improvement:
            suggestion = improvement_context['suggestion']
            if scope != measured_native_scope:
                return direct_choice(baseline, decision_source='learned_policy_retained',
                                     optimization_stop_reason='learned_improvement_scope_changed')
            candidate = bind_parameters(suggestion['parameters']) if trial_enabled else None
            best_ratio = min(1.0, (improvement_context['execution']['paired_native'] or {}).get(
                'latency_ratio', 1.0))
            eligible = (candidate is not None and candidate['template_key'] not in blocked
                        and candidate['plan_key'] not in executed_plan_keys
                        and suggestion['selection_ratio'] < best_ratio)
            if eligible:
                current_pairs = [pair for pairs in query_cohorts.values() for fact, pair in pairs
                                 if fact['plan_key'] == candidate['plan_key']]
                eligible = (not current_pairs
                            or paired_latency_totals(current_pairs)['total_relative_latency'] < best_ratio)
            if eligible:
                result = direct_choice(
                    candidate, decision_source='learned_policy_direct', paired_trial=True,
                    improvement_candidate_origin=('existing' if candidate['plan_key'] in catalog else 'new_compiled'),
                    learned_policy_selection={'native_ratio': 1.0, 'evidence_cutoff': cutoff,
                                              'source': 'execution_feedback',
                                              'selected_strategy_key': suggestion['recommendation']['strategy_key'],
                                              'ranking': [suggestion['recommendation']]})
                if result is not None:
                    if plan_trace is not None:
                        plan_trace.append({'stage': '同类学习改进直达', 'parameters': suggestion['parameters'],
                                           'source_execution_id': suggestion['source_execution_id'],
                                           'selected_plan_key': candidate['plan_key']})
                    return result
            return direct_choice(baseline, decision_source='learned_policy_retained',
                                 optimization_stop_reason='no_learned_improvement')

        measured_native = None
        measured_pairs, measured_stats = {}, {}
        if (not self._fixed_selector and trial_enabled
                and execution_observation is None and improvement_context is None):
            for pairs in query_cohorts.values():
                for fact, pair in pairs:
                    measured_pairs.setdefault(fact['plan_key'], []).append((fact, pair))
            measured_stats = {key: paired_latency_totals([pair for _, pair in pairs])
                              for key, pairs in measured_pairs.items()}
            local_support = {key: stats for key, pairs in query_cohorts.items()
                             if (stats := paired_improvement_evidence(
                                 [fact for fact, _ in pairs], min_query_groups=1)) is not None}
            for key in sorted(measured_stats, key=lambda key: (measured_stats[key]['total_relative_latency'], key)):
                if measured_stats[key]['total_relative_latency'] >= 1:
                    break
                fact = measured_pairs[key][-1][0]
                if fact['template_key'] in blocked:
                    continue
                candidate = catalog.get(key)
                if candidate is None and fact.get('plan_parameters'):
                    candidate = bind_parameters(fact['plan_parameters'])
                if candidate is None or candidate['template_key'] in blocked:
                    continue
                supported = candidate['template_key'] in local_support
                result = direct_choice(
                    candidate, decision_source='query_evidence_direct' if supported else 'query_trial_reuse',
                    paired_trial=not supported, reused_execution_id=fact['execution_id'],
                    query_evidence_reuse={'plan_key': key, 'statistics': measured_stats[key],
                                          'evidence_ids': [r['execution_id'] for r, _ in measured_pairs[key]]})
                if result is not None:
                    return result
            if measured_stats:
                best_key = min(measured_stats, key=lambda key: (measured_stats[key]['total_relative_latency'], key))
                measured_native = {
                    'decision_source': 'query_measured_native',
                    'reused_execution_id': measured_pairs[best_key][-1][0]['execution_id'],
                    'query_evidence_reuse': {'plan_key': best_key, 'statistics': measured_stats[best_key],
                                             'evidence_ids': [r['execution_id'] for r, _ in measured_pairs[best_key]]},
                }
                if not (self.mode == 'learning' and self._feedback_enabled
                        and scope.get('scope_version') == SCOPE_VERSION):
                    return direct_choice(baseline, **measured_native)

        recommendations, policy_native = [], None
        if (self.mode == 'learning' and require_evidence and scope.get('scope_version') == SCOPE_VERSION
                and execution_observation is None and improvement_context is None and candidate_limit > 1):
            recommendations = self.feedback.recommend_strategy(
                scope, analysis, cutoff=cutoff, load=context.get('datanode_load'), meta=meta)
            ranking = []
            covered = any(resource_plan_parameters(plan) == recommendation['parameters']
                          for plan in before_filter for recommendation in recommendations)
            shared_negative = any(r['experience_source'] == 'shared' and r['selection_ratio'] >= 1.0
                                  for r in recommendations)
            for recommendation in recommendations:
                parameters = recommendation['parameters']
                shared_trial = (not self._fixed_selector and trial_enabled
                                and recommendation['experience_source'] == 'shared'
                                and recommendation['selection_ratio'] >= 1.0
                                and not recommendation['local_trial_seen'])
                candidate = next((p for p in plans if resource_plan_parameters(p) == parameters), None)
                known = candidate or next((p for p in before_filter if resource_plan_parameters(p) == parameters), None)
                item = {**recommendation, 'blocked': known is not None and known['template_key'] in blocked}
                ranking.append(item)
                if item['blocked']:
                    item['binding_status'] = 'blocked_in_current_scope'
                    continue
                if covered and recommendation['selection_ratio'] >= 1.0 and not shared_trial:
                    item['binding_status'] = 'no_predicted_gain'
                    continue
                candidate = candidate or bind_parameters(parameters)
                if candidate is None:
                    item['binding_status'] = 'unavailable'
                    continue
                covered = True
                item.update(plan_key=candidate['plan_key'], binding_status='bound',
                            blocked=candidate['template_key'] in blocked)
                current_pairs = [pair for pairs in query_cohorts.values() for fact, pair in pairs
                                 if fact['plan_key'] == candidate['plan_key']]
                if current_pairs:
                    item['query_measured_ratio'] = paired_latency_totals(current_pairs)['total_relative_latency']
                    item['blocked'] |= item['query_measured_ratio'] >= 1.0
                if item['blocked'] or (recommendation['selection_ratio'] >= 1.0 and not shared_trial):
                    continue
                selection = {'native_ratio': 1.0, 'selected_strategy_key': recommendation['strategy_key'],
                             'evidence_cutoff': cutoff, 'ranking': ranking}
                result = direct_choice(candidate, decision_source=(
                    'fixed_policy' if self._fixed_selector else
                    'shared_policy_trial' if shared_trial else 'learned_policy_direct'),
                    learned_policy_selection=selection, **({'paired_trial': True} if shared_trial else {}))
                if result is not None:
                    if plan_trace is not None:
                        plan_trace.append({'stage': '共享经验本地验证' if shared_trial else '同类学习策略择优',
                                           **selection,
                                           'selected_plan_key': candidate['plan_key']})
                    return result
                item['binding_status'] = 'not_in_candidate_limit'
            if (covered or shared_negative) and not self._fixed_selector:
                selection = {'native_ratio': 1.0, 'selected_strategy_key': None,
                             'evidence_cutoff': cutoff, 'ranking': ranking}
                if plan_trace is not None:
                    plan_trace.append({'stage': '同类学习策略择优', **selection,
                                       'selected_plan_key': baseline['plan_key']})
                policy_native = {'decision_source': 'learned_policy_native',
                                 'learned_policy_selection': selection}

        if measured_native is not None or policy_native is not None:
            native_choice = {**(policy_native or {}), **(measured_native or {})}
            if trial_enabled and candidate_limit > 1 and self._feedback_enabled and not self._fixed_selector:
                # A losing measured parameter does not cover other compiled parameters.
                losses = {digest(r['parameters']) for r in recommendations
                          if r['experience_source'] == 'dataset' and r['selection_ratio'] >= 1.0}
                losses.update(digest(fact['plan_parameters'])
                              for key, pairs in measured_pairs.items()
                              if measured_stats[key]['total_relative_latency'] >= 1.0
                              for fact, _ in pairs if fact.get('plan_parameters'))
                trials = [(plan, resource_plan_parameters(plan)) for plan in plans
                          if plan['family'] != 'baseline' and plan['template_key'] not in blocked
                          and measured_stats.get(plan['plan_key'], {}).get('total_relative_latency', 0) < 1.0]
                trials = [(plan, parameters) for plan, parameters in trials if digest(parameters) not in losses]
                if trials:
                    coverage = self.feedback.trial_coverage(
                        scope, analysis, cutoff=cutoff, load=context.get('datanode_load'),
                        parameters=[parameters for _, parameters in trials], query_group=query_group, meta=meta)
                    meta['candidate_trial_coverage'] = {'evidence_cutoff': cutoff, 'strategies': coverage}
                    for candidate, parameters in trials:
                        progress = coverage[digest(parameters)]
                        if (progress.get('attempted_without_pair') or progress['query_samples'] >= 3
                                or (progress['total_relative_latency'] is not None
                                    and progress['total_relative_latency'] >= 1)
                                or (progress['paired_samples'] >= 3 and progress['query_group_count'] >= 2)):
                            continue
                        meta['candidate_trial_coverage']['selected_strategy_key'] = digest(parameters)
                        if plan_trace is not None:
                            plan_trace.append({'stage': '未覆盖候选配对', 'parameters': parameters,
                                               'coverage': progress, 'selected_plan_key': candidate['plan_key']})
                        trial_choice = {**native_choice, 'decision_source': 'policy_coverage_trial',
                                        'paired_trial': True}
                        if policy_native is not None:
                            trial_choice['learned_policy_selection'] = {
                                **policy_native['learned_policy_selection'],
                                'selected_strategy_key': digest(parameters), 'source': 'candidate_coverage'}
                        return direct_choice(candidate, **trial_choice)
            return direct_choice(baseline, **native_choice)

        if self._fixed_selector:
            trials = []
            for key in fixed_order:
                candidate = catalog.get(key)
                if candidate is None or candidate['family'] == 'baseline':
                    continue
                template = candidate['template_key']
                pairs = cohorts.get(template, [])
                groups = {fact.get('query_group') or fact['query_id'] for fact, _ in pairs}
                # Reuse the evidence sample floor without treating repeated
                # measurements of one SQL as coverage of a query family.
                sampled = (len(query_cohorts.get(template, [])) >= 3
                           or (len(pairs) >= 3 and len(groups) >= 2))
                if sampled or template in support or template in blocked:
                    continue
                trials.append(candidate)
            meta['fixed_candidate_order'] = fixed_order
            if trial_enabled and trials:
                return direct_choice(trials[0], decision_source='fixed_trial', paired_trial=True)
            return direct_choice(baseline, decision_source='fixed_native')

        if policy_reuse_only:
            # An exhausted pairing budget stops trials, not measured policy reuse.
            return direct_choice(baseline, decision_source='learned_policy_native',
                                 optimization_stop_reason='native_pair_budget_exhausted')

        if trial_enabled and prepare_proposals and candidate_limit > 1 and compile_proposal is None:
            proposal_options, compile_proposal = prepare_proposals()
        if proposal_options and (blocked or executed_plan_keys):
            proposal_options, _ = _improvement_options(
                proposal_options, compile_proposal, blocked=blocked, executed_plan_keys=executed_plan_keys,
                executed_parameters=(improvement_context['execution']['parameters']
                                     if improvement_context is not None else None))
        reference_cases = []
        if trial_enabled and scope.get('scope_version') == SCOPE_VERSION:
            reference_cases = self.store.reference_cases(scope, cutoff=cutoff)
            reference_templates = protected.copy()
            for case in reference_cases:
                template = case['template_key']
                parameters = case['plan_parameters']
                if template in blocked:
                    case.update(candidate_template_key=None, binding_status='blocked_in_current_scope')
                    continue
                candidate = next((p for p in plans if p['template_key'] == template), None)
                if candidate is None and parameters and compile_proposal is not None:
                    candidate = compile_proposal(parameters)
                if candidate is None:
                    if parameters is None:
                        reason = 'no_parameters_or_matching_template'
                    elif compile_proposal is None:
                        reason = 'no_candidate_slot'
                    elif any(option['partition'] == parameters['partition']
                             and option['time_parts'] == parameters['time_parts']
                             and option['device_parts'] == parameters['device_parts'] for option in proposal_options):
                        reason = 'parallelism_or_fetch_not_available'
                    else:
                        reason = 'partition_or_shard_count_not_available'
                    case.update(candidate_template_key=None, binding_status=reason)
                    continue
                if candidate['template_key'] in blocked:
                    case.update(candidate_template_key=None, binding_status='blocked_in_current_scope')
                    continue
                plans = add_candidate(plans, candidate, candidate_limit, reference_templates)
                reference_templates.add(candidate['template_key'])
                case.update(candidate_template_key=candidate['template_key'], binding_status='bound')
            if reference_cases:
                catalog = {p['plan_key']: p for p in plans}
                ids_by_key = {key: f'P{index:02d}' for index, key in enumerate(catalog, start=1)}
                plan_keys_by_id = {candidate_id: key for key, candidate_id in ids_by_key.items()}
                ids_by_template = candidate_ids_by_template(plans, ids_by_key)
                identity['candidate_set_hash'] = digest(plan_keys_by_id)
                evidence_gate['eligible_candidate_count'] = len(plans)
                meta.update(candidate_set_hash=identity['candidate_set_hash'], candidate_plan_keys=plan_keys_by_id)

        if improvement_context is not None:
            initial_plan_keys = set(catalog)
            parameters = improvement_context['suggestion']['parameters']
            if (trial_enabled and compile_proposal is not None
                    and not any(resource_plan_parameters(plan) == parameters for plan in plans)):
                plans, catalog, ids_by_key, observation = propose_candidates(
                    [parameters], plans=plans, ids_by_key=ids_by_key, compile_proposal=compile_proposal,
                    candidate_limit=candidate_limit, protected=protected, blocked=blocked)
                plan_keys_by_id = {ids_by_key[key]: key for key in catalog}
                ids_by_template = candidate_ids_by_template(plans, ids_by_key)
                identity['candidate_set_hash'] = digest(plan_keys_by_id)
                evidence_gate['eligible_candidate_count'] = len(plans)
                meta.update(candidate_set_hash=identity['candidate_set_hash'], candidate_plan_keys=plan_keys_by_id,
                            proposed_candidate_ids=observation['compiled_candidate_ids'])
                if plan_trace is not None:
                    plan_trace.append({'stage': '改进建议编译',
                                       'source_execution_id': improvement_context['execution']['execution_id'],
                                       'parameters': parameters, **observation,
                                       'candidates': _trace_catalog(plans, ids_by_key)})

        def bind_reference_cases():
            return [{**{key: value for key, value in case.items() if key != 'candidate_template_key'},
                     'candidate_ids': ids_by_template.get(case['candidate_template_key'], []),
                     'binding_status': ('not_in_candidate_limit' if case['binding_status'] == 'bound'
                                        and case['candidate_template_key'] not in ids_by_template
                                        else case['binding_status'])} for case in reference_cases]

        def executable_reference_cases():
            return [case for case in bind_reference_cases()
                    if case['binding_status'] == 'bound' and case['candidate_ids']]

        if plan_trace is not None and reference_cases:
            plan_trace.append({'stage': '历史参考绑定', 'reference_cases': bind_reference_cases(),
                               'candidate_limit': candidate_limit, 'candidates': _trace_catalog(plans, ids_by_key)})

        if trial_enabled and execution_observation is None and improvement_context is None:
            # Native observations do not change this evidence signature. New
            # comparable measurements, rules or candidates require a new choice.
            decision_context = {
                'scope': digest(scope),
                'execution_timing': PERFORMANCE_EXECUTION_TIMING,
                'candidates': sorted(catalog),
                'rules': self._visible_rule_digest(visible),
                'paired_evidence': sorted(r['execution_id'] for pairs in query_cohorts.values()
                                          for r, _ in pairs),
                'reference_cases': digest(executable_reference_cases()),
                'parameter_options': digest(proposal_options),
            }
            meta['native_decision_context'] = decision_context
            previous = self.store.latest_native_decision(
                scope, query_group, cutoff=cutoff)
            if previous is not None:
                previous_context = previous.get('native_decision_context') or {}
                meta['native_reuse_changed_fields'] = sorted(
                    key for key in decision_context if decision_context[key] != previous_context.get(key))
            if (previous is not None and _is_measured_native(previous)
                    and previous.get('native_decision_context') == decision_context):
                meta.update(decision_valid=True, decision_source='query_native_reuse',
                            proposed_plan_key=baseline['plan_key'],
                            reused_execution_id=previous['execution_id'],
                            decision_cost_ms=(time.monotonic()-started)*1000)
                return {'selected_plan': baseline, 'meta': meta, 'candidates': plans,
                        'decision_status': 'success'}

        if (improvement_context is not None and not proposal_options
                and not any(key not in executed_plan_keys for key in catalog)):
            meta.update(decision_valid=True, optimization_stop_reason='no_improvement_options',
                        decision_cost_ms=(time.monotonic()-started)*1000)
            return {'selected_plan': baseline, 'meta': meta, 'decision_status': 'success'}
        if require_evidence and not trial_enabled and (
                len(plans) == 1 or (execution_observation is None and not paired_decision)):
            meta.update(decision_valid=True, decision_source=(
                'replan_native_direct' if execution_observation is not None else 'evidence_native_direct'),
                proposed_plan_key=baseline['plan_key'], decision_cost_ms=(time.monotonic()-started)*1000)
            return {'selected_plan': baseline, 'meta': meta, 'decision_status': 'success'}
        screened_alternatives = {p['template_key'] for p in before_filter if p['family'] != 'baseline'}
        historical_native = bool(screened_alternatives) and screened_alternatives <= blocked
        if (trial_enabled and len(plans) == 1 and improvement_context is None
                and (historical_native or not proposal_options)):
            if reference_cases:
                meta['reference_cases'] = bind_reference_cases()
            meta.update(decision_valid=True, decision_source=(
                'historical_native_direct' if historical_native else 'exploration_native_direct'),
                        proposed_plan_key=baseline['plan_key'], decision_cost_ms=(time.monotonic()-started)*1000)
            return {'selected_plan': baseline, 'meta': meta, 'decision_status': 'success'}
        if rules is None:
            rules = self._visible_rules(scope, version, cutoff)
        active_avoidance = {}
        for rule in rules:
            if rule['status'] == 'active':
                for template in rule.get('avoided_template_keys', []):
                    active_avoidance.setdefault(template, []).append(rule['rule_id']+'@'+str(rule['rule_version']))
        meta['applicable_avoid_rule_ids'] = sorted({rule_id for template, rule_ids in active_avoidance.items()
                                                  if template in ids_by_template for rule_id in rule_ids})
        displayed_rules = candidate_rules(rules, ids_by_template)
        rule_instruction = build_rule_instruction(meta['applicable_avoid_rule_ids'], displayed_rules)
        eligible_templates = set(ids_by_template)
        if trial_enabled:
            records = recent[-8:]
        elif require_evidence:
            records = [r for key in ids_by_template for r in evidence_records.get(key, [])]
        else:
            records = self.store.observations(scope, cutoff=cutoff, limit=16)
        summaries = [self._summary(p, ids_by_key[p['plan_key']]) for p in plans]
        for summary, plan in zip(summaries, plans):
            if plan['template_key'] in active_avoidance:
                summary['active_avoid_rule_ids'] = active_avoidance[plan['template_key']]
        evidence = context.get('calibration_evidence')
        if self._template_decision_reuse and not evidence_gate['applied']:
            evidence = None
        calibration = compact_calibration(evidence, context, set(ids_by_template))
        if self._template_decision_reuse:
            calibration['profiles'] = [p for p in calibration['profiles'] if _qualified_profile(p)]
        displayed_calibration = candidate_calibration(calibration, ids_by_template)
        preference = ''
        if evidence_gate['applied'] and len(summaries) > 1 and not require_evidence:
            ratios = evidence_gate['relative_latency_by_template']
            samples = {}
            for profile in calibration['profiles']:
                key = profile['template_key']
                samples[key] = min(profile['samples'], samples.get(key, profile['samples']))
            recent_pairs = {}
            for record in records:
                comparison = paired_native_comparison(record)
                if comparison is not None:
                    recent_pairs.setdefault(record['template_key'], []).append((record, comparison))
            for summary, plan in zip(summaries, plans):
                summary['independent_relative_latency'] = (
                    1.0 if plan['plan_id'] == 'baseline_single_df' else ratios[plan['template_key']])
                if plan['template_key'] in samples:
                    summary['calibration_samples'] = samples[plan['template_key']]
                pairs = recent_pairs.get(plan['template_key'])
                if pairs:
                    summary['recent_paired_native'] = {
                        'count': len(pairs),
                        'distinct_query_groups': len({r.get('query_group') or r['query_id'] for r, _ in pairs}),
                        'median_relative_latency': statistics.median(c['latency_ratio'] for _, c in pairs),
                        'degraded_count': sum(c['degraded'] for _, c in pairs),
                        **paired_latency_totals([c for _, c in pairs]),
                    }
            # Presentation order is separate from the immutable ID/plan binding.
            ranks = {ratio: index+1 for index, ratio in enumerate(sorted(
                {summary['independent_relative_latency'] for summary in summaries}))}
            summaries = [{**{key: value for key, value in summary.items()
                            if value is not None and key not in ('query_shape', 'absolute_cost_ms', 'cost_status')},
                          'calibration_rank': ranks[summary['independent_relative_latency']]}
                         for summary in summaries]
            summaries.sort(key=lambda summary: (bool(summary.get('active_avoid_rule_ids')),
                                                summary['calibration_rank'], summary['candidate_id']))
            displayed_calibration = {key: value for key, value in displayed_calibration.items() if key != 'profiles'}
            preference = CALIBRATION_PREFERENCE
        generations = 1 if execution_observation is not None else self._decision_generations
        payload = build_decision_payload(
            query, analysis, scope, summaries=summaries, displayed_rules=displayed_rules,
            observations=candidate_observations(records, ids_by_template),
            displayed_calibration=displayed_calibration, rule_instruction=rule_instruction,
            preference=preference, generations=generations,
            required_rule_ids=meta['applicable_avoid_rule_ids'], require_evidence=require_evidence,
            trial_enabled=trial_enabled, baseline_candidate_id=ids_by_key[baseline['plan_key']],
            proposal_options=proposal_options, improvement=improvement_context is not None)
        if require_evidence:
            def add_paired_evidence(summary, plan):
                template = plan['template_key']
                if plan['family'] == 'baseline':
                    return
                if template in support and template not in strict_blocked:
                    summary['recent_paired_native'] = {
                        **support[template], 'evidence_ids': [r['execution_id'] for r in evidence_records[template]]}
                elif trial_enabled:
                    summary['paired_trial'] = True
                    facts = cohorts.get(template, [])
                    if facts:
                        summary['recent_paired_native'] = {
                            'count': len(facts), 'degraded_count': sum(c['degraded'] for _, c in facts),
                            'median_relative_latency': statistics.median(c['latency_ratio'] for _, c in facts),
                            **paired_latency_totals([c for _, c in facts])}

            for summary, plan in zip(summaries, plans):
                add_paired_evidence(summary, plan)
        if reference_cases:
            meta['reference_cases'] = bind_reference_cases()
            payload['reference_cases'] = executable_reference_cases()
            if payload['reference_cases']:
                payload['instruction'] += REFERENCE_CASES_INSTRUCTION

        def bind_suggestion():
            parameters = improvement_context['suggestion']['parameters']
            return next((ids_by_key[plan['plan_key']] for plan in plans
                         if resource_plan_parameters(plan) == parameters), None)

        if improvement_context is not None:
            payload['improvement_feedback'] = {**improvement_context,
                                               'paired_native_measured': paired_native_measured,
                                               'suggested_candidate_id': bind_suggestion()}
        if native_failed:
            payload['action_arguments']['finish_optimization'] = {}
            payload['instruction'] += (
                ' Native has already failed; do not execute it again. '
                'Choose a remaining executable candidate or finish_optimization.')
        standard_action_arguments = dict(payload['action_arguments'])
        if 'datanode_load' in context:
            payload['datanode_load'] = compact_datanode_load(context['datanode_load'])
        if execution_observation is not None:
            payload['tool_observation'] = {'execution': execution_observation}
            if not native_failed:
                payload['instruction'] += REPLAN_INSTRUCTION
            if len(plans) == 1:
                meta.update(decision_source='replan_native_direct', decision_valid=True,
                            proposed_plan_key=baseline['plan_key'])
                return {'selected_plan': baseline, 'meta': meta, 'decision_status': 'success'}
        selected = baseline
        available_evidence = {r['execution_id']: r for r in records}
        if require_evidence:
            available_evidence.update((r['execution_id'], r) for key in eligible_templates
                                      if key not in strict_blocked for r in evidence_records.get(key, []))
        available_rules = {r['rule_id']+'@'+str(r['rule_version']) for r in rules}
        proposal_used = False
        review_used = False
        for step in range(generations):
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                meta['failure'] = 'decision_deadline'
                break
            executable_ids = [cid for cid, key in plan_keys_by_id.items() if key not in executed_plan_keys]
            payload['executable_candidate_ids'] = executable_ids
            allowed = {'commit_plan'} if executable_ids else set()
            if baseline['plan_key'] not in executed_plan_keys:
                allowed.add('abstain')
            if native_failed:
                allowed.add('finish_optimization')
            if improvement_context is not None:
                allowed.add('finish_optimization')
                if not executable_ids and (not proposal_options or proposal_used or step == generations-1):
                    meta.update(decision_valid=True, optimization_stop_reason='no_improvement_options', failure=None)
                    break
            if step < generations-1:
                allowed |= {'inspect_plan', 'retrieve_cases'}
                if self._feedback_enabled and self.mode != 'single' and not review_used:
                    allowed.add('request_review')
                if proposal_options and not proposal_used and trial_enabled:
                    allowed.add('propose_candidates')
            payload['allowed_actions'] = sorted(allowed)
            payload['action_arguments'] = {name: spec for name, spec in standard_action_arguments.items()
                                           if name in allowed}
            call = model_call(self.llm, 'optimization_decision', identity, payload,
                              max_tokens=int(self.config.get('decision_max_tokens', 256)), timeout_s=remaining,
                              compact_action_ids=self.config.get('compact_learning_ids') is True)
            meta['llm_calls'].append(call)
            action_trace = None
            if plan_trace is not None:
                action_trace = {'stage': '模型动作', 'step': step+1, 'allowed_actions': sorted(allowed),
                                'candidate_set_hash': identity['candidate_set_hash'],
                                'latency_ms': call.get('latency_ms')}
                plan_trace.append(action_trace)
            failure = model_call_failure(call)
            if failure is not None:
                meta['failure'] = failure
                if action_trace is not None:
                    action_trace.update(status='failed', error=failure, model_error=call.get('error'))
                break
            if time.monotonic() > deadline:
                call['action_status'] = 'deadline'
                meta['failure'] = 'decision_deadline'
                if action_trace is not None:
                    action_trace.update(status='deadline', error=meta['failure'])
                break
            try:
                if call.get('action_error'):
                    raise ValueError(call['action_error'])
                action = parse_action(call['text'], identity, allowed)
                if action_trace is not None:
                    action_trace.update(copy.deepcopy(action))
                if not set(action['evidence_ids']) <= available_evidence.keys():
                    raise ValueError('Unavailable or future execution evidence')
                if not set(action['rule_ids']) <= available_rules:
                    raise ValueError('Unavailable rule/version')
                name = action['action']
                args = action['arguments'] = _decision_arguments(action, plan_keys_by_id)
                if name in ('commit_plan', 'abstain'):
                    chosen = catalog[args.get('plan_key', baseline['plan_key'])]
                    if chosen['plan_key'] in executed_plan_keys:
                        raise ValueError('Plan already executed; choose a different plan or finish_optimization')
                    template = chosen['template_key']
                    trial = (trial_enabled and chosen['family'] != 'baseline'
                             and (template not in support or template in strict_blocked))
                    if require_evidence and chosen['family'] != 'baseline':
                        cited = set(action['evidence_ids'])
                        if trial and any(available_evidence[key].get('template_key') != template for key in cited):
                            raise ValueError('Trial citations must refer to its own template')
                        if not trial and (not cited or not cited <= citations[template]):
                            raise ValueError('Cite paired improvement evidence for the selected candidate')
                    required_rules = meta['applicable_avoid_rule_ids']
                    if (chosen['template_key'] in active_avoidance
                            or not set(required_rules) <= set(action['rule_ids'])):
                        forbidden = [ids_by_key[p['plan_key']] for p in plans if p['template_key'] in active_avoidance]
                        raise ValueError('Active learned avoidance forbids '+str(forbidden)+
                            '. Choose an admissible action and copy input.required_rule_ids to top-level rule_ids.')
                meta['actions'].append({'role': 'optimization_decision', **action})
                call['action_status'] = 'accepted'
                if name == 'finish_optimization':
                    meta.update(llm_success=True, decision_valid=True, fresh_llm_action=True,
                                optimization_stop_reason='agent_finished', failure=None)
                    break
                if name in ('commit_plan', 'abstain'):
                    key = args.get('plan_key', baseline['plan_key'])
                    selected = catalog[key]
                    meta.update(llm_success=True, decision_valid=True, fresh_llm_action=True,
                                decision_source=('llm_abstain' if name == 'abstain' else
                                                 'llm_paired_trial' if trial else 'llm_plan'),
                                proposed_plan_key=key, rule_ids=action['rule_ids'], failure=None)
                    if improvement_context is not None:
                        meta['improvement_candidate_origin'] = 'existing' if key in initial_plan_keys else 'new_compiled'
                    if trial:
                        meta['paired_trial'] = True
                    break
                previous_tool = payload.get('tool_observation')
                if previous_tool is not None:
                    payload.setdefault('tool_history', []).append(previous_tool)
                payload.pop('repair_error', None)
                if name == 'inspect_plan':
                    inspected = catalog[args['plan_key']]
                    # The subquery preview replaces the duplicate original-SQL preview.
                    payload['query'] = {'sha256': payload['query']['sha256'], 'preview_in_tool': True}
                    payload['tool_observation'] = inspect_plan(inspected, ids_by_key[inspected['plan_key']])
                elif name == 'retrieve_cases':
                    records, payload['tool_observation'] = retrieve_cases(
                        self.store, scope, cutoff=cutoff, plans=(catalog[k] for k in args['plan_keys']),
                        limit=args.get('limit', 8), ids_by_template=ids_by_template,
                        available_evidence=available_evidence)
                elif name == 'propose_candidates':
                    proposal_used = True
                    plans, catalog, ids_by_key, observation = propose_candidates(
                        args['proposals'], plans=plans, ids_by_key=ids_by_key, compile_proposal=compile_proposal,
                        candidate_limit=candidate_limit, protected=protected, blocked=blocked)
                    plan_keys_by_id = {ids_by_key[key]: key for key in catalog}
                    ids_by_template = candidate_ids_by_template(plans, ids_by_key)
                    identity = {**identity, 'candidate_set_hash': digest(plan_keys_by_id)}
                    evidence_gate['eligible_candidate_count'] = len(plans)
                    meta.update(candidate_set_hash=identity['candidate_set_hash'], candidate_plan_keys=plan_keys_by_id)
                    summaries = [self._summary(p, ids_by_key[p['plan_key']]) for p in plans]
                    for summary, plan in zip(summaries, plans):
                        add_paired_evidence(summary, plan)
                    extra = [r for key in ids_by_template for r in evidence_records.get(key, [])
                             if key not in strict_blocked]
                    available_evidence.update((r['execution_id'], r) for r in extra)
                    payload.update(candidates=summaries, rules=candidate_rules(rules, ids_by_template),
                                   observations=candidate_observations(records, ids_by_template),
                                   calibration_evidence=candidate_calibration(calibration, ids_by_template))
                    if reference_cases:
                        meta['reference_cases'] = bind_reference_cases()
                        payload['reference_cases'] = executable_reference_cases()
                    if improvement_context is not None:
                        payload['improvement_feedback']['suggested_candidate_id'] = bind_suggestion()
                    for prior in payload.get('tool_history', []):
                        if 'observations' in prior:
                            facts = [available_evidence[row['execution_id']] for row in prior['observations']]
                            prior['observations'] = candidate_observations(facts, ids_by_template)
                    payload['tool_observation'] = observation
                    meta['proposed_candidate_ids'] = observation['compiled_candidate_ids']
                    if action_trace is not None:
                        action_trace['candidates'] = _trace_catalog(plans, ids_by_key)
                else:
                    review_used = True
                    payload['tool_observation'] = request_review(
                        self.feedback, plan_keys=args['plan_keys'], question=args.get('question', ''),
                        identity=identity, scope=scope, summaries=summaries, catalog=catalog, ids_by_key=ids_by_key,
                        calibration=calibration, rules=rules, available_evidence=available_evidence,
                        deadline=deadline, step=step+1, meta=meta)
                if action_trace is not None:
                    action_trace['tool_observation'] = copy.deepcopy(payload['tool_observation'])
            except (ValueError, TypeError, KeyError) as exc:
                call['action_status'] = 'rejected'
                meta['failure'] = str(exc)
                payload['repair_error'] = str(exc)
                if action_trace is not None:
                    action_trace['error'] = meta['failure']
                    if call.get('error'):
                        action_trace['model_error'] = call['error']
            finally:
                if action_trace is not None:
                    action_trace['status'] = call.get('action_status')
        if not meta['llm_success'] and not meta.get('optimization_stop_reason') and meta['failure'] is None:
            meta['failure'] = 'no_committed_llm_plan'
        selected_template = selected['template_key']
        if reuse_key is not None and meta['llm_success'] and len(ids_by_template[selected_template]) == 1:
            with self._learning_lock:
                _remember(self._decisions_awaiting_execution, request_key,
                          (reuse_key, version, selected['plan_key'], selected_template,
                           meta['decision_source'], None))
        meta['decision_cost_ms'] = (time.monotonic()-started)*1000
        return {'selected_plan': copy.deepcopy(selected), 'meta': meta, 'candidates': plans,
                'decision_status': 'success' if meta['decision_valid'] else 'llm_failed'}

    def observe(self, observation, *, learn=True):
        return self.observe_attempts([observation], learn=learn)

    def record_attempt(self, observation, *, meta=None):
        return self.feedback.record_attempt(observation, meta=meta)

    def observe_attempts(self, observations, *, learn=True, recorded=()):
        return self.feedback.observe_attempts(observations, learn=learn, recorded=recorded)

    # Existing diagnostic callers inspect these; Agent 2 owns their state and policy.
    @property
    def _pending(self):
        return self.feedback._pending

    @property
    def _cache_counterevidence(self):
        return self.feedback._cache_counterevidence

    def _learning_job_for_scope(self, pending, cutoff, version, *, deferred=()):
        return self.feedback._learning_job_for_scope(pending, cutoff, version, deferred=deferred)

    def _scoped_learn_pending(self, cutoff):
        return self.feedback._scoped_learn_pending(cutoff)

    def _invalidate_template_cache(self, base):
        for key in list(self._template_decisions):
            if key[:3] == base:
                del self._template_decisions[key]
        self._latest_template_keys.pop(base, None)
        # Completions from decisions made before invalidation cannot reseed it.
        for key, pending in list(self._decisions_awaiting_execution.items()):
            if pending[0][:3] == base:
                del self._decisions_awaiting_execution[key]

    def _confirm_template_decision(self, observation, *, capture_counterevidence=False):
        sequence, query_id = observation['sequence'], str(observation['query_id'])
        pending = self._decisions_awaiting_execution.pop((sequence, query_id), None)
        if pending is None:
            return
        reuse_key, version, plan_key, template, decision_source, cached = pending
        if digest(observation['scope']) != reuse_key[0] or observation.get('plan_key') != plan_key:
            return
        qualified = (observation.get('execution_status') == 'success' and not observation['fallback']
                     and observation['equivalent'] is True and observation.get('actual_plan_key') == plan_key)
        current = self._template_decisions.get(reuse_key)
        if cached is not None:
            if capture_counterevidence and _is_counterevidence(observation):
                rules = self.store.rules(observation['scope'], cutoff=sequence)
                if not any(template in r['preferred_template_keys'] + r.get('avoided_template_keys', [])
                           for r in rules):
                    group = observation.get('query_group') or observation['query_id']
                    watermark = ('cache_counterevidence', reuse_key[:3], template, cached['source_execution_id'])
                    if group not in self.feedback._learning_watermarks.get(watermark, set()):
                        self.feedback._cache_counterevidence[(watermark, group)] = {
                            'sequence': sequence, 'execution_id': observation['execution_id'],
                            'base': reuse_key[:3], 'template_key': template,
                            'source_execution_id': cached['source_execution_id']}
            if (current is cached and (observation.get('execution_status') != 'success'
                    or observation['fallback'] or observation['equivalent'] is False
                    or observation.get('actual_plan_key') != plan_key)):
                self._invalidate_template_cache(reuse_key[:3])
            return
        if not qualified or (current is not None and current['source_sequence'] >= sequence):
            return
        current_version = self.store.version
        if self._scoped_evidence_learning:
            rules = self._visible_rules(observation['scope'], current_version, sequence - 1)
            if self._visible_rule_digest(rules) != reuse_key[-1]:
                return
        elif current_version != version:
            return
        entry = {'source_execution_id': observation['execution_id'], 'source_sequence': sequence,
                 'source_query_id': query_id, 'source_plan_key': plan_key,
                 'source_decision_source': decision_source, 'template_key': template,
                 'source_paired_native_comparison': paired_native_comparison(observation)}
        if self._scoped_evidence_learning:
            entry['source_knowledge_version'] = version
            entry['validated_rule_refs'] = sorted((r['rule_id'], r['rule_version']) for r in rules)
            entry['validated_knowledge_version'] = version
        _remember(self._template_decisions, reuse_key, entry)
        _remember(self._latest_template_keys, reuse_key[:3], reuse_key)


    def flush_learning(self, *, closing=False):
        return self.feedback.flush_learning(closing=closing)
