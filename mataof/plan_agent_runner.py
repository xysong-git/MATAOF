"""Plan-level LLM orchestration using the existing execution and fact services."""
from __future__ import annotations

import hashlib
import json
import random
import time
from copy import deepcopy
from dataclasses import replace
from functools import lru_cache, partial
from pathlib import Path

from mataof.agents.query_analysis import analyze
from mataof.agents.learning_feedback.protocol import (
    SCOPE_VERSION, digest, query_scope_features, scope_with_datanode_load,
)
from mataof.agents.optimization_decision.plans.descriptor import COMPILER_VERSION
from mataof.agents.optimization_decision.plans.generator import (
    build_resource_candidates, prepare_resource_proposals,
)
from mataof.agents.optimization_decision.plans.integration import (
    dimension_overrides, plan_equivalent_sql, plan_summary,
)
from mataof.executors.iotdb import IoTDBExecutor
from mataof.schemas import optimization_decision_output_template
from mataof.runtime import ToolRegistry


def decision_from_plan(plan, query_id, *, source, reason='', llm_success=False):
    """Assemble a chosen action without running another performance selector."""
    decision = optimization_decision_output_template()
    decision['query_id'] = query_id
    decision['decision'].update(dimension_overrides(plan, True, 0.0))
    decision['decision']['plan'] = {
        'strategy': plan['plan_id'], 'family': plan['family'], 'risk': plan.get('risk'),
        'reason': reason or source, 'confidence': 0.0,
        'predicted_ms': None, 'saving_ms': None, 'single_ms': None,
        'plan_key': plan.get('plan_key'), 'fallback': source == 'safety_fallback',
    }
    dimensions = '|'.join(f'{dim}={decision["decision"][dim]["strategy"]}'
                          for dim in ('alignment', 'fetch_size'))
    decision['selected_strategy'].update(
        strategy_id=f'{dimensions}|plan={plan["plan_id"]}', execution_plan=plan,
        equivalent_sql=plan_equivalent_sql(plan),
        strategy_parameters={'fetch_size': {'fetch_size': plan['exec_params']['fetch_size']},
                             'plan': plan_summary(plan)})
    decision['decision_status'] = 'success' if source != 'safety_fallback' else 'fallback'
    decision['plan_selection'] = {'decision_source': source, 'baseline_known': False,
                                  'baseline_measured_ms': None}
    decision['llm_analysis'].update(available=llm_success, llm_used_for_decision=llm_success)
    decision['notes'] = ['Plan-level selection; unknown absolute costs remain unknown.']
    return decision


def _datanode_load(config):
    unknown = {'node_id': config['node_id'], 'bucket': 'unknown', 'cpu_percent': None,
               'high_cpu_percent': config['high_cpu_percent']}
    try:
        sample = json.loads(Path(config['snapshot_path']).read_text())
    except (OSError, json.JSONDecodeError):
        return unknown
    if sample.get('node_id', config['node_id']) != config['node_id']:
        return unknown
    sampled_at, cpu = sample.get('sampled_at'), sample.get('cpu_percent')
    age = time.time() - sampled_at if type(sampled_at) in (int, float) else None
    fresh = (age is not None and 0 <= age <= config['max_age_s']
             and type(cpu) in (int, float) and 0 <= cpu <= 100)
    return {**unknown, **sample, 'node_id': config['node_id'], 'age_s': age,
            'high_cpu_percent': config['high_cpu_percent'],
            'bucket': ('high' if cpu >= config['high_cpu_percent'] else 'low')
            if fresh else 'unknown'}


def _with_execution_load(executor, query, query_id, strategy, read_load):
    """Keep sampling at the execution boundary for executor adapters as well."""
    if isinstance(executor, IoTDBExecutor):
        result = executor.execute(query, query_id, {**strategy, 'read_datanode_load': read_load})
        metrics = result.metrics
    else:
        before = read_load()
        result = executor.execute(query, query_id, strategy)
        metrics = {**result.metrics, 'datanode_load': {'plan_before': before, 'plan_after': read_load()}}
    reference = metrics.get('paired_native_reference')
    if reference is not None and 'native_after' not in (metrics.get('datanode_load') or {}):
        metrics = {**metrics, 'paired_native_reference': {**reference, 'comparable': False}}
    return result if metrics is result.metrics else replace(result, metrics=metrics)


def run_plan_task(runner, *, queries=(), files=(), items=None, per_file_limit=None,
                  sample_mode=None, sample_seed=None, progress_fn=None, batch_fn=None):
    """Expose raw inputs as Agent 1 tools, preserving the existing file sampling rules."""
    from mataof.runner import sample_items, split_sql_statements

    inputs = []
    if items is not None:
        inputs.append({'kind': 'items', 'items': items, 'source': ''})
    if queries:
        inputs.append({'kind': 'queries', 'queries': queries, 'source': '位置参数'})
    inputs.extend({'kind': 'file', 'path': path, 'source': Path(path).name, 'position': index}
                  for index, path in enumerate(files, 1))

    def load_queries(item):
        if item['kind'] == 'items':
            return item['items']
        if item['kind'] == 'queries':
            return [{'query': statement, 'query_id': '', 'source': '', 'sampling': None}
                    for query in item['queries'] for statement in split_sql_statements(query)]
        path = Path(item['path'])
        text = path.read_text(encoding='utf-8')
        rows = ([json.loads(line) for line in text.splitlines() if line.strip()]
                if path.suffix == '.jsonl' else [{'query': sql} for sql in split_sql_statements(text)])
        limit = per_file_limit if per_file_limit is not None else runner.config.per_file_limit
        mode = sample_mode if sample_mode is not None else runner.config.sample_mode
        seed = sample_seed if sample_seed is not None else runner.config.sample_seed
        picked, sampling = sample_items(rows, limit, mode, random.Random(seed), seed)
        return [{'query': str(row.get('query') or ''), 'query_id': str(row.get('query_id') or ''),
                 'source': item['source'], 'sampling': sampling} for row in picked]

    def execute_query(item, input_actions):
        return run_plan_query(runner, item['query'], item.get('query_id', ''),
                              item.get('source', ''), item.get('sampling'), input_actions=input_actions)

    return runner.dual_session.run_task(inputs, load_queries=load_queries, execute_query=execute_query,
                                        progress_fn=progress_fn, batch_fn=batch_fn)


def run_plan_query(runner, query, query_id, source, sampling, *, input_actions=()):
    """One ordered request; learning only sees facts completed before the next request."""
    entry = time.perf_counter()
    disabled_agent = runner.config.dual_agent.get('disabled_agent')
    selector = 'fixed_selector' if disabled_agent == 'optimization_decision' else 'optimization_decision'
    load_config = runner.config.dual_agent.get('datanode_load')
    read_load = partial(_datanode_load, load_config) if load_config else None
    versioned_scope = runner.config.dual_agent.get('scope_version') == SCOPE_VERSION
    with runner._seq_lock:
        runner._seq += 1
        sequence = runner._seq
    query_id = query_id or f'{runner.run_id}-{sequence:04d}'
    # Cache only pure preparation for this exact SQL and its compiler inputs.
    # Evidence, visible rules, decisions and execution facts stay request-local.
    lightweight = runner.config.dual_agent.get('lightweight_plan_runtime') is True
    generation = {} if runner.config.trace_plan else None
    cache_key = None
    prepared = None
    if lightweight:
        cache_key = (query, digest([runner.config.database_state, runner.device_inventory,
            runner.config.plan_max_parallelism, runner.config.dual_agent.get('max_candidates', 12),
            COMPILER_VERSION]))
        if generation is not None:
            cache_key += (True,)
        prepared = runner._plan_query_cache.get(cache_key)
    analysis = scope_features = None
    analyzed = retrieved = compiled = entry
    candidates = context = load = plan_trace = None
    request = {'query': query, 'sequence': sequence, 'query_id': query_id}
    tool_calls = [dict(action) for action in input_actions]

    def analyze_query():
        nonlocal analysis, scope_features, analyzed
        if prepared is None:
            analysis = analyze(query, query_id=query_id, database_state=runner.config.database_state)
            scope_features = query_scope_features(analysis) if versioned_scope else None
        else:
            analysis = deepcopy(prepared[0])
            analysis['query_id'] = query_id
            scope_features = prepared[2]
        analyzed = time.perf_counter()
        request['analysis'] = analysis
        return {'query_id': query_id, 'cache_hit': prepared is not None,
                'query_type': analysis['query_type']}

    retrieval = None

    def load_history(system_state):
        nonlocal retrieval
        retrieval = runner.km.retrieve(
            analysis, database_state=runner.config.database_state,
            system_state=system_state, query_id=query_id,
            llm_summary=False, max_records=runner.config.knowledge_max_records, summary=False)
        return retrieval.get('matched_records_for_decision')

    historical_records = None

    def generate_candidates():
        nonlocal historical_records, retrieved, candidates, compiled, generation, context, load, plan_trace
        historical_records = None if lightweight or read_load else load_history(runner.config.system_state)
        retrieved = time.perf_counter()
        if prepared is None:
            candidates = build_resource_candidates(
                query, analysis, runner.device_inventory,
                max_parallelism=min(4, runner.config.plan_max_parallelism),
                max_candidates=runner.config.dual_agent.get('max_candidates', 12),
                generation_trace=generation)
            if lightweight:
                if len(runner._plan_query_cache) >= 128:
                    runner._plan_query_cache.pop(next(iter(runner._plan_query_cache)))
                prepared_entry = (deepcopy(analysis), candidates, scope_features)
                if generation is not None:
                    prepared_entry += (generation,)
                runner._plan_query_cache[cache_key] = prepared_entry
        else:
            candidates = prepared[1]
            if generation is not None:
                generation = prepared[3]
        compiled = time.perf_counter()
        plan_trace = None
        if generation is not None:
            plan_trace = [{'stage': '候选生成', 'cache_hit': prepared is not None, **generation,
                           'candidates': [{**plan_summary(p), 'plan_key': p['plan_key'],
                                           'template_key': p['template_key']} for p in candidates]}]
        database_state = dict(runner.config.database_state or {})
        data_paths = (scope_features or {}).get('data_paths', [])
        scale_roots = {'root.small_scale': 'small', 'root.medium_scale': 'medium',
                       'root.large_scale': 'large'}
        if len(data_paths) == 1 and data_paths[0] in scale_roots:
            database_state['data_scale_level'] = scale_roots[data_paths[0]]
        context = {
            'database_state': database_state,
            'system_state': runner.config.system_state,
            'query_shape': candidates[0]['query_shape'],
            'output_contract': 'exact',
            'calibration_evidence': runner.config.dual_agent.get('calibration_evidence'),
        }
        if versioned_scope:
            context.update(scope_version=SCOPE_VERSION, query_scope_features=scope_features)
            if load_config:
                context['system_state'] = {**(context['system_state'] or {}),
                                           'datanode_high_cpu_percent': load_config['high_cpu_percent']}
        if not versioned_scope or context['calibration_evidence']:
            # Frozen calibration artifacts retain their original workload labels.
            context['query_family'] = source or analysis['query_type']
        load = read_load() if read_load else None
        if load is not None:
            context = scope_with_datanode_load(context, load)

        request.update(candidates=candidates, context=context,
                       paired_native_remaining=getattr(runner.executor, 'paired_native_remaining', None),
                       prepare_proposals=prepare_proposals)
        if plan_trace is not None:
            request['plan_trace'] = plan_trace
        return {'candidate_count': len(candidates), 'cache_hit': prepared is not None}

    @lru_cache(maxsize=1)
    def prepare_proposals():
        return prepare_resource_proposals(query, analysis, runner.device_inventory,
                                          runner.config.plan_max_parallelism)

    def execute(result, *, defer_fallback=False):
        meta = result['meta']
        reason = next((a.get('reason', '') for a in reversed(meta['actions'])
                       if a.get('action') in ('commit_plan', 'abstain')), '')
        decision = decision_from_plan(result['selected_plan'], query_id,
            source=meta['decision_source'], reason=reason, llm_success=meta['llm_success'])
        if plan_trace is not None:
            chosen = result['selected_plan']
            candidate_id = next((cid for cid, key in meta['candidate_plan_keys'].items()
                                 if key == chosen['plan_key']), None)
            plan_trace.append({'stage': '计划选定', 'candidate_id': candidate_id,
                               'plan_id': chosen['plan_id'], 'plan_key': chosen['plan_key'],
                               'decision_source': meta['decision_source'], 'rule_ids': meta['rule_ids'],
                               'reason': reason or meta['failure'] or meta['decision_source']})
        if defer_fallback:
            decision['selected_strategy']['defer_plan_fallback'] = True
        if meta.get('skip_native_pair'):
            decision['selected_strategy']['skip_native_pair'] = True
            decision['selected_strategy']['paired_native_skip_reason'] = meta.get(
                'paired_native_skip_reason', 'native_recovery_exhausted')
        decided = time.perf_counter()
        execute_query = partial(_with_execution_load, runner.executor, read_load=read_load) if read_load else None
        info = runner._execute_and_monitor(decision, query, query_id, analysis,
                                          load_history if lightweight or read_load else historical_records,
                                          historical_system_state=context['system_state'] or {}, execute_query=execute_query)
        decision['selected_strategy'].pop('defer_plan_fallback', None)
        if plan_trace is not None:
            execution = info['execution']
            metrics = execution['metrics']
            fallback = bool(metrics.get('plan_fallback'))
            plan_trace.append({
                'stage': '计划执行', 'selected_plan_id': chosen['plan_id'],
                'executed_plan_id': None if fallback else chosen['plan_id'],
                'executed_plan_key': None if fallback else chosen['plan_key'],
                'execution_kind': 'native_df_fallback' if fallback else 'compiled_plan',
                'status': execution['execution_status'], 'attempt_status': metrics.get('plan_attempt_status'),
                'response_time_ms': metrics.get('response_time_ms'),
                'failure_reason': execution['failure_reason'] or metrics.get('plan_error'),
                'failed_part': metrics.get('plan_failed_part'),
                'timeout_recovery': metrics.get('plan_timeout_recovery'),
                'result_equivalent': metrics.get('result_equivalent'),
                'paired_native_reference': metrics.get('paired_native_reference'),
            })
        tool_calls.append({'agent': selector, 'tool': 'execute_plan',
                           'decision_source': meta['decision_source'],
                           'plan_key': result['selected_plan']['plan_key'],
                           'elapsed_ms': info['execution_ms']})
        return {**info, 'decision': decision, 'decided': decided}

    group = hashlib.sha256(query.encode()).hexdigest()
    recorded = []
    fact_write_cost = 0.0

    def execution_observation(result, info, attempt=None):
        plan, meta = result['selected_plan'], result['meta']
        execution = info['execution']
        metrics = execution['metrics']
        loads = metrics.get('datanode_load') or {}
        actual_load = loads.get('plan_before') or (
            {'node_id': load['node_id'], 'bucket': 'unknown'} if load else None)
        fact_context = scope_with_datanode_load(context, actual_load) if actual_load else context
        reference = metrics.get('paired_native_reference')
        if reference is None and info['monitoring_reference'] is not None:
            reference = dict(info['monitoring_reference'], comparable=False)
        fallback = bool(metrics.get('plan_fallback'))
        execution_id = f'{runner.run_id}:{sequence}:{query_id}'
        if attempt is not None:
            execution_id += f':attempt{attempt}'
        observation = {
            'execution_id': execution_id, 'query_id': query_id, 'sequence': sequence,
            'query_group': group, 'context': fact_context, 'analysis': analysis, 'source': source,
            'selected_plan': plan, 'actual_plan_key': None if fallback else plan['plan_key'],
            'execution_status': execution['execution_status'], 'failure_reason': execution['failure_reason'],
            'latency_ms': metrics.get('response_time_ms'), 'reference': reference,
            'execution_profile': {key: metrics[key] for key in (
                'plan_fetch_wall_ms', 'plan_merge_ms', 'plan_parts', 'plan_parallelism',
                'plan_fetch_size', 'plan_rows', 'plan_columns') if key in metrics},
            'execution_timing': metrics.get('execution_timing'),
            'fallback': fallback, 'equivalent': metrics.get('result_equivalent'),
            'paired_trial': meta.get('paired_trial', False),
            'decision_source': meta['decision_source'],
            **({'paired_native_skip_reason': metrics['paired_native_skip_reason']}
               if 'paired_native_skip_reason' in metrics else {}),
            **({'native_decision_context': meta['native_decision_context']}
               if ('native_decision_context' in meta
                   and sorted(meta['candidate_plan_keys'].values())
                       == meta['native_decision_context']['candidates']) else {}),
        }
        if load is not None:
            observation['datanode_load'] = {'decision': meta.get('decision_load', load), **loads}
        runner.dual_session.confirm_native_pair(meta, observation)
        return observation

    def record_attempt(result, info, attempt):
        nonlocal fact_write_cost
        started = time.perf_counter()
        added, fact = runner.dual_session.feedback.record_attempt(
            execution_observation(result, info, attempt), meta=result['meta'])
        if added:
            recorded.append(fact)
        info['fact_write_cost_ms'] = (time.perf_counter()-started)*1000
        fact_write_cost += info['fact_write_cost_ms']
        return fact

    closed_loop = runner.config.dual_agent.get('closed_loop') is True
    record_attempts = (closed_loop and runner.config.dual_agent.get('max_execution_rounds') == 2
                       and runner.dual_session.mode == 'learning'
                       and runner.config.dual_agent.get('require_paired_evidence') is True)

    def optimize_query():
        previous = None
        if closed_loop:
            result, info, previous = runner.dual_session.execute_with_replan(
                lambda result, **kwargs: tools.call('execute_plan', result=result, **kwargs),
                read_datanode_load=read_load, record_attempt=record_attempt if record_attempts else None,
                read_pair_budget=lambda: getattr(runner.executor, 'paired_native_remaining', None), **request)
        else:
            result = runner.dual_session.decide(**request)
            info = tools.call('execute_plan', result=result)
        return result, info, previous

    def complete_query(outcome):
        result, info, previous = outcome
        plan, meta = result['selected_plan'], result['meta']
        meta['tool_calls'] = tool_calls
        decision, decided = info['decision'], info['decided']
        monitored = time.perf_counter()
        execution, feedback = info['execution'], info['monitoring']
        metrics = execution['metrics']
        fallback = bool(metrics.get('plan_fallback'))
        meta['validated_plan_key'] = plan['plan_key']
        meta['initial_execution_plan_key'] = plan['plan_key']
        # Internal fallback executes original SQL by df, but was not the selected action.
        meta['executed_plan_key'] = None if fallback else plan['plan_key']
        meta['actual_execution'] = {'kind': 'native_df_fallback' if fallback else 'compiled_plan',
                                  'status': execution['execution_status']}
        meta['decision_valid'] = meta.get('decision_valid', meta['llm_success'])
        if fallback or execution['execution_status'] != 'success' or metrics.get('result_equivalent') is False:
            meta['decision_valid'] = False
            meta['llm_success'] = False

        def recorded_attempts(attempt, attempt_metrics):
            recovery = attempt_metrics.get('plan_timeout_recovery')
            if recovery is None:
                return [attempt]
            return [{**attempt, **recovery['initial_attempt']},
                    {'plan_key': attempt['plan_key'], 'fallback': False,
                     **recovery['retry_attempt'], 'session_reset_ms': recovery['session_reset_ms']}]

        attempts = [{'plan_key': plan['plan_key'], 'fallback': False}]
        if meta.get('paired_trial'):
            attempts[0]['paired_trial'] = True
        if closed_loop:
            attempts[0].update(status=metrics.get('plan_attempt_status', execution['execution_status']),
                               elapsed_ms=metrics.get('plan_attempt_ms', metrics.get('response_time_ms')))
        attempts = recorded_attempts(attempts[0], metrics)
        if fallback:
            attempts.append({'plan_key': None, 'fallback': True})
        if previous is not None:
            first, first_info = previous
            first_plan, first_execution = first['selected_plan'], first_info['execution']
            first_metrics = first_execution['metrics']
            meta['initial_execution_plan_key'] = first_plan['plan_key']
            first_attempt = {
                'plan_key': first_plan['plan_key'], 'fallback': bool(first_metrics.get('plan_fallback')),
                'status': first_metrics.get('plan_attempt_status', first_execution['execution_status']),
                'elapsed_ms': first_metrics.get('plan_attempt_ms', first_metrics.get('response_time_ms')),
            }
            if first['meta'].get('paired_trial'):
                first_attempt['paired_trial'] = True
            attempts = recorded_attempts(first_attempt, first_metrics) + attempts
        meta['execution_attempts'] = attempts
        execution_loads = metrics.get('datanode_load') or {}
        actual_load = execution_loads.get('plan_before') or (
            {'node_id': load['node_id'], 'bucket': 'unknown'} if load else None)
        fact_context = scope_with_datanode_load(context, actual_load) if actual_load else context
        feedback_input = {
            'query_id': query_id, 'query': query, 'query_analysis': analysis,
            'decision': decision, 'monitoring': feedback,
            'database_state': fact_context['database_state'],
            'system_state': fact_context['system_state'], 'timestamp': execution['timestamp'],
        }
        observations = []
        reviews = meta.get('execution_reviews', [])
        if not record_attempts:
            if previous is not None:
                observations.append(execution_observation(*previous, attempt=1))
            observations.append(execution_observation(result, info))
        knowledge_update, observed, facts_written = runner.dual_session.feedback.complete_query(
            partial(runner.km.update, feedback_input, use_llm=False), observations,
            recorded=recorded if record_attempts else (), meta=meta)
        learned = time.perf_counter()
        learning = observed.get('learning')
        meta['learning'] = learning
        if 'learning_gate' in observed:
            meta['learning_gate'] = observed['learning_gate']
        meta['learning_cost_ms'] = learning.get('learning_cost_ms', 0.0) if learning else 0.0
        meta['knowledge_version_after'] = observed['knowledge_version']
        ms = lambda a, b: round((b-a)*1000, 3)
        first_execution_ms = previous[1]['execution_ms'] if previous else 0
        first_monitoring_ms = previous[1]['monitoring_ms'] if previous else 0
        first_retrieval_ms = previous[1].get('historical_retrieval_ms', 0) if previous else 0
        prior_ms = first_execution_ms + first_monitoring_ms + first_retrieval_ms
        post_llm_ms = sum(call.get('latency_ms') or 0 for review in reviews for call in review.get('calls', []))
        if previous is not None and record_attempts:
            prior_ms += reviews[0]['cost_ms'] + previous[1]['fact_write_cost_ms']
        stopping_decision_ms = meta.get('stopping_decision_ms', 0.0)
        execution_ms = info['execution_ms'] + first_execution_ms
        execution_metrics = [metrics] + ([first_metrics] if previous is not None else [])
        main_execution_ms = sum(m.get('response_time_ms') or 0.0 for m in execution_metrics)
        paired_validation_ms = sum(m.get('paired_native_validation_ms') or 0.0 for m in execution_metrics)
        native_attempts = [m for m in execution_metrics if 'paired_native_validation_ms' in m]
        native_references = [m['paired_native_reference'] for m in native_attempts
                             if m.get('paired_native_reference') is not None]
        # A failed Native attempt has no standalone latency in the existing metrics.
        native_execution_ms = (sum(r['response_time_ms'] for r in native_references)
                               if len(native_references) == len(native_attempts) else None)
        wall_end_to_end_ms = ms(entry, learned) if closed_loop else ms(entry, monitored)-info['monitoring_ms']
        trace = {
            'query_id': query_id, 'query': query, 'source': source, 'sampling': sampling,
            'control_flow': 'dual_agent',
            'ablation': {**runner.ablation, **({'disabled_agent': disabled_agent} if disabled_agent else {})},
            'llm_enabled': True, 'llm_shared': disabled_agent is None,
            'decision_mode': 'fixed_selector' if disabled_agent == 'optimization_decision' else 'llm_plan_primary',
            'analysis': analysis, 'decision': decision, 'execution': execution,
            'monitoring': feedback, 'monitoring_reference': info['monitoring_reference'],
            'knowledge_retrieval': {'matched_count': len(retrieval.get('matched_records', [])) if retrieval else None,
                                    'knowledge_confidence': retrieval.get('knowledge_confidence') if retrieval else None,
                                    'skipped': retrieval is None,
                                    'reason': info.get('paired_reference_source') if retrieval is None else None},
            'knowledge_update': knowledge_update, 'dual_agent': meta, 'agent': None,
            'agents': {}, 'bus': meta.get('bus', []),
            'preparation_reuse': {'enabled': lightweight, 'hit': prepared is not None,
                                  'kind': 'exact_sql_and_compiler_inputs'},
            'overhead': {'analysis_ms': ms(entry, analyzed),
                         'retrieval_ms': ms(analyzed, retrieved)+info.get('historical_retrieval_ms', 0.0)+first_retrieval_ms,
                         'decision_ms': round(ms(retrieved, decided)-prior_ms+stopping_decision_ms, 3),
                         'execution_stage_ms': execution_ms-paired_validation_ms,
                         'execution_stage_wall_ms': execution_ms,
                         'main_execution_ms': main_execution_ms,
                         'paired_native_validation_ms': paired_validation_ms,
                         'paired_native_count': len(native_attempts),
                         'paired_native_execution_ms': native_execution_ms,
                         'paired_native_auxiliary_ms': (paired_validation_ms-native_execution_ms
                                                        if native_execution_ms is not None else None),
                         'candidate_compile_ms': ms(retrieved, compiled),
                         'decision_select_ms': round(ms(compiled, decided)-prior_ms+stopping_decision_ms, 3),
                         'monitoring_ms': info['monitoring_ms']+first_monitoring_ms, 'post_llm_ms': round(post_llm_ms, 3),
                         'knowledge_update_ms': ms(monitored, learned)+fact_write_cost,
                         'knowledge_fact_write_ms': ms(monitored, facts_written)+fact_write_cost,
                         'observation_learning_ms': ms(facts_written, learned),
                         'learning_ms': meta['learning_cost_ms'],
                         'pipeline_overhead_ms': ms(entry, learned)-execution_ms,
                         # 配对是额外实验对照；主执行、重试/回退和同步反馈仍保留。
                         'end_to_end_ms': round(wall_end_to_end_ms-paired_validation_ms, 3),
                         'wall_end_to_end_ms': wall_end_to_end_ms,
                         'llm_backfill_ms': None},
        }
        if load is not None:
            trace['datanode_load'] = {'before': meta.get('decision_load', load),
                                      'after': execution_loads.get('plan_after'), 'execution': execution_loads}
            if previous is not None:
                trace['datanode_load']['first_attempt'] = {'decision': load, **(first_metrics.get('datanode_load') or {})}
        if plan_trace is not None:
            trace['plan_trace'] = plan_trace
        trace_started = time.perf_counter()
        trace['overhead']['trace_ready_ms'] = ms(entry, trace_started)
        path = runner._write_trace(trace)
        trace['overhead']['trace_write_ms'] = ms(trace_started, time.perf_counter())
        if path:
            runner._trace_paths[query_id] = path
        trace['overhead']['call_ms'] = ms(entry, time.perf_counter())
        return trace

    tools = ToolRegistry()
    tools.register('analyze_query', analyze_query)
    tools.register('generate_candidates', generate_candidates)
    tools.register('execute_plan', execute, side_effect='execute', cost='high')
    tools.register('optimize_query', optimize_query, side_effect='execute', cost='high')
    tools.register('complete_query', complete_query, side_effect='write')
    return runner.dual_session.run_query(request, tools, tool_calls=tool_calls)
