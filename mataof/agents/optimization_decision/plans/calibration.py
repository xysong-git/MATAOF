"""Explicit, read-only cost calibration; never imports execution facts into KM.

Only exact actions with matching dataset identity and query shape can transfer
absolute latency. Unknown action parameters, changed data, or sparse samples
are not timing evidence. No SQL is stored or executed by the cost model.
"""
from __future__ import annotations

from dataclasses import dataclass
from copy import deepcopy
import hashlib
import json
import math
import re
from pathlib import Path

from mataof.similarity import compact_features, same_database_context, same_query_shape
from .descriptor import validate_plan_dict
from .sql import CompiledSQL

MIN_COST_SAMPLES = 3
MODEL_VERSIONS = ('legacy_v1', 'evidence_v2')


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,
                                    separators=(',',':'),allow_nan=False).encode()).hexdigest()


def positive_number(value):
    return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) and value>0


def is_digest(value):
    return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)


def dataset_prefix(query):
    paths = CompiledSQL.parse(query).from_paths if isinstance(query,str) else ()
    return _dataset_prefix(paths)


def _dataset_prefix(paths):
    prefixes = {p[:-2] if p.endswith('.*') else p.rsplit('.',1)[0] for p in paths}
    return next(iter(prefixes)) if len(prefixes)==1 else None


def query_signature(query):
    """Verified time-only WHERE subset; projection names must also match.

    Compact similarity omits raw projection names, and counts value predicates
    without their selectivity. Such predicates/unknown tails are deliberately
    not transferable timing evidence in P1.
    """
    if not isinstance(query,str): return None
    compiled=CompiledSQL.parse(query)
    return _query_signature(query, compiled)


def _query_signature(query, compiled):
    if not compiled.projection or compiled.from_span is None: return None
    tail=query[compiled.from_span[1]:].strip().rstrip(';').strip()
    pattern=(r'WHERE\s+time\s*>=\s*(\d+)\s+AND\s+time\s*(<=|<)\s*(\d+)'
             r'(?:\s+GROUP\s+BY\s*\(\[\s*(\d+)\s*,\s*(\d+)\s*\)\s*,\s*(\d+\s*[A-Za-z]+)\s*\))?')
    match=re.fullmatch(pattern,tail,re.I)
    if not match: return None
    if match[4] is not None and (int(match[4])!=int(match[1])
            or int(match[5])!=int(match[3])+(match[2]=='<=')):
        return None
    return digest({'projection':compiled.projection,'upper_inclusive':match[2]=='<=',
        'from_style':'wildcard' if any('*' in p for p in compiled.from_paths) else 'explicit',
        'window_interval':re.sub(r'\s+','',match[6]).lower() if match[6] else None})


@dataclass(frozen=True)
class QueryIdentity:
    """SQL-only identity, computed once per request; never caches a decision."""

    dataset_prefix: str | None
    signature: str | None

    @classmethod
    def from_query(cls, query):
        if not isinstance(query, str):
            return cls(None, None)
        compiled = CompiledSQL.parse(query)
        return cls(_dataset_prefix(compiled.from_paths), _query_signature(query, compiled))


def dataset_fingerprint(data):
    """Limited preflight identity, not a full database value checksum."""
    keys = ['prefix','devices','device_count','timeseries_count','sensor_count_distribution',
            'sensors','profiles','start_ms','end_ms_exclusive']
    if any(k not in data for k in keys):
        raise ValueError('Dataset identity requires complete preflight evidence')
    return digest({k:data[k] for k in keys})


def environment_fingerprint(client, endpoint, preflight):
    resources=client.get('client_host_resources') or {}
    endpoint=endpoint or {}
    if (any(not isinstance(client.get(k),str) or not client[k] for k in ['python','platform','client_host'])
            or not isinstance(client.get('packages'),dict) or not client['packages']
            or not isinstance(endpoint.get('host'),str) or not endpoint['host']
            or type(endpoint.get('port')) is not int or endpoint['port']<=0
            or not positive_number(resources.get('cpu_logical_count'))
            or not positive_number(resources.get('memory_total_bytes'))
            or not isinstance(preflight.get('server_variables'),dict)):
        raise ValueError('Cost environment identity UNKNOWN; complete client/endpoint/server-variable evidence required')
    return digest({'client':{k:client.get(k) for k in ['python','platform','client_host','packages']},
        'resources':{k:resources.get(k) for k in ['cpu_logical_count','memory_total_bytes']},
        'database_endpoint':{k:endpoint.get(k) for k in ['host','port']},
        'server_variables':preflight.get('server_variables')})


def action_of(plan):
    checked,error = validate_plan_dict(plan)
    if checked is None:
        raise ValueError(f'Invalid cost action: {error}')
    partition = checked.get('partition') or {}
    merge = checked['merge']
    return deepcopy({
        'plan_id':checked['plan_id'],'family':checked['family'],'query_shape':checked.get('query_shape'),
        'exec_params':checked.get('exec_params') or {},'parts':len(checked['subqueries']),
        'partition':{k:partition.get(k) for k in ['key','parts','assignment','window_interval_ms']},
        'group_sizes':sorted(len(g) for g in partition.get('device_groups') or []),
        'aggregation':checked.get('aggregation') or {},'rewrite':checked.get('rewrite') or {},
        'merge':{k:merge.get(k) for k in ['mode','axis','sort_by_time','descending','time_parts']},
        'columns':len(merge.get('output_columns') or merge.get('expected_columns') or [])
            or sum(len(g) for g in merge.get('expected_group_columns') or []),
        'equivalence':checked.get('equivalence'),
    })


def execution_qualified(plan, metrics, status):
    if status!='success' or not isinstance(metrics,dict): return False
    try: action=action_of(plan)
    except (ValueError,TypeError): return False
    return _execution_qualified(action, metrics, status)


def _execution_qualified(action, metrics, status):
    if status!='success' or not isinstance(metrics,dict): return False
    ep=action['exec_params']
    return (action['equivalence']=='exact' and metrics.get('plan_fallback') is False
        and positive_number(metrics.get('response_time_ms'))
        and all(type(metrics.get(k)) is int for k in ['plan_parts','plan_parallelism','plan_fetch_size'])
        and metrics.get('plan_parts')==action['parts']
        and metrics.get('plan_parallelism')==min(ep.get('parallelism',1),action['parts'])
        and metrics.get('plan_fetch_size')==ep.get('fetch_size')
        and type(ep.get('fetch_size')) is int and ep['fetch_size']>0)


@dataclass(frozen=True)
class CalibrationProfile:
    source_run: str
    source_manifest_sha256: str
    source_events_sha256: str
    dataset_prefix: str
    dataset_fingerprint: str
    environment_fingerprint: str
    query_signature: str
    database_state: dict
    query_features: dict
    source_index: int
    action: dict
    # A raw measured observation has an immutable provenance ID and latency.
    observations: tuple

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data,dict) or set(data)!=set(cls.__dataclass_fields__):
            raise ValueError('Unknown/missing calibration profile fields')
        for name in ['source_manifest_sha256','source_events_sha256','dataset_fingerprint','environment_fingerprint','query_signature']:
            value=data[name]
            if not is_digest(value):
                raise ValueError(f'Invalid calibration {name}')
        if (not isinstance(data['source_run'],str) or not data['source_run']
                or not isinstance(data['dataset_prefix'],str) or not data['dataset_prefix'].startswith('root.')
                or type(data['source_index']) is not int or data['source_index']<0
                or not isinstance(data['database_state'],dict) or not isinstance(data['query_features'],dict)
                or not isinstance(data['action'],dict) or data['action'].get('equivalence')!='exact'):
            raise ValueError('Invalid calibration context/action')
        observations=data['observations']
        ids=set()
        if not isinstance(observations,(list,tuple)) or not observations:
            raise ValueError('Calibration requires raw observations')
        for observation in observations:
            if (not isinstance(observation,dict) or set(observation)!= {'query_id','latency_ms'}
                    or not isinstance(observation['query_id'],str) or not observation['query_id']
                    or observation['query_id'] in ids or not positive_number(observation['latency_ms'])):
                raise ValueError('Invalid or duplicate calibration observation')
            ids.add(observation['query_id'])
        copied=deepcopy(data)
        return cls(**{**copied,'observations':tuple(copied['observations'])})

    def to_dict(self):
        return deepcopy({name:list(value) if name=='observations' else value for name,value in self.__dict__.items()})

    def matches(self, query, features, db):
        return self.matches_identity(QueryIdentity.from_query(query), features, db)

    def matches_identity(self, identity, features, db):
        return (identity.dataset_prefix==self.dataset_prefix
            and identity.signature==self.query_signature
            and db.get('dataset_fingerprint')==self.dataset_fingerprint
            and db.get('cost_environment_fingerprint')==self.environment_fingerprint
            and same_database_context(db,self.database_state)
            and same_query_shape(features,self.query_features))


def validate_profiles(raw):
    if not isinstance(raw,list): raise ValueError('Calibration profiles must be a list')
    profiles=[CalibrationProfile.from_dict(p) for p in raw]
    seen=set()
    for profile in profiles:
        for observation in profile.observations:
            key=(profile.source_run,observation['query_id'])
            if key in seen: raise ValueError('Calibration observation counted more than once')
            seen.add(key)
    return profiles


def load_calibration(path, expected_sha256):
    raw=Path(path).read_bytes()
    if not isinstance(expected_sha256,str) or hashlib.sha256(raw).hexdigest()!=expected_sha256:
        raise ValueError('Calibration file SHA256 mismatch')
    bundle=json.loads(raw)
    if not isinstance(bundle,dict) or set(bundle)!= {'schema_version','source','profiles'}:
        raise ValueError('Unknown calibration bundle fields')
    if type(bundle['schema_version']) is not int or bundle['schema_version']!=1 or bundle['source']!='independent_offline_calibration':
        raise ValueError('Unsupported calibration schema/source')
    return validate_profiles(bundle['profiles'])


def matching_profiles(profiles, query, analysis, database_state):
    features=compact_features(analysis)
    identity=QueryIdentity.from_query(query)
    return [p.to_dict() for p in profiles if p.matches_identity(identity,features,database_state)]


def online_cost_metadata(feedback):
    execution=feedback.get('cost_execution')
    selected=(feedback.get('decision') or {}).get('selected_strategy') or {}
    plan=selected.get('execution_plan')
    if not isinstance(execution,dict) or not isinstance(plan,dict): return None
    try: action=action_of(plan)
    except (ValueError,TypeError): return None
    identity=QueryIdentity.from_query(feedback.get('query'))
    prefix=identity.dataset_prefix
    fingerprint=(feedback.get('database_state') or {}).get('dataset_fingerprint')
    environment=(feedback.get('database_state') or {}).get('cost_environment_fingerprint')
    return {'action_sha256':digest(action),'dataset_prefix':prefix,
        'query_signature':identity.signature,
        'qualified':bool(prefix and is_digest(fingerprint) and is_digest(environment)
            and identity.signature is not None
            and type(execution.get('attempts')) is int and execution['attempts']==1
            and _execution_qualified(action,execution.get('metrics'),execution.get('status'))),
        'qualification_scope':'exact_plan_single_attempt_success_with_production_structural_validation'}


def cost_statistics(plan, ctx, evidence, profiles):
    """Return compatible timing observations, never similar-query fallback."""
    return cost_statistics_for_plans([plan], ctx, evidence, profiles)[plan['plan_id']]


def cost_statistics_for_plans(plans, ctx, evidence, profiles):
    """Share SQL parsing/profile matching across this selection only.

    Profiles still pass validate_profiles at the policy boundary. Action
    validation, all compatibility gates, deduplication and source order remain
    unchanged. No result survives this call, so new online facts/data/SQL are
    evaluated afresh on the next decision.
    """
    actions=[]
    for plan in plans:
        key=digest(action_of(plan))
        actions.append((plan['plan_id'], key))
    identity=QueryIdentity.from_query(ctx.query)
    by_action={}
    for profile in profiles:
        if profile.matches_identity(identity,ctx.compact_features,ctx.database_state):
            by_action.setdefault(digest(profile.action), []).append(profile)
    return {pid:_action_statistics(key,ctx,evidence,by_action.get(key,()),identity)
            for pid,key in actions}


def _action_statistics(key, ctx, evidence, profiles, identity):
    observations={}; online=[]; provenance=[]
    for profile in profiles:
        for o in profile.observations:
            observations[(profile.source_run,o['query_id'])]=float(o['latency_ms'])
        provenance.append({'source':'independent_offline_calibration','run_id':profile.source_run,
            'source_index':profile.source_index,'manifest_sha256':profile.source_manifest_sha256,
            'events_sha256':profile.source_events_sha256})
    online_ids=set()
    for u in evidence.used if evidence is not None else []:
        rec=u['record']; cost=rec.get('cost_evidence') or {}; fb=rec.get('execution_feedback') or {}
        qf=rec.get('query_features') or {}; db=rec.get('database_state') or {}
        if (u.get('record_id') in online_ids or cost.get('qualified') is not True or cost.get('action_sha256')!=key
                or not identity.signature or cost.get('query_signature')!=identity.signature
                or cost.get('dataset_prefix')!=identity.dataset_prefix
                or not ctx.database_state.get('dataset_fingerprint')
                or db.get('dataset_fingerprint')!=ctx.database_state['dataset_fingerprint']
                or not ctx.database_state.get('cost_environment_fingerprint')
                or db.get('cost_environment_fingerprint')!=ctx.database_state['cost_environment_fingerprint']
                or not same_database_context(ctx.database_state,db)
                or not same_query_shape(ctx.compact_features,qf)
                or fb.get('status')!='success' or fb.get('effect')=='failed' or not positive_number(fb.get('latency_ms'))
                or type(u.get('count')) is not int or u['count']<1):
            continue
        online.append((u['count'],float(fb['latency_ms'])))
        online_ids.add(u['record_id'])
        provenance.append({'source':'online_qualified_execution','record_id':u['record_id'],'count':u['count']})
    offline_count=len(observations); online_count=sum(n for n,_ in online); count=offline_count+online_count
    latency=(sum(observations.values())+sum(n*lat for n,lat in online))/count if count else None
    return {'count':count,'offline_count':offline_count,'online_count':online_count,
        'online_latency_ms':sum(n*lat for n,lat in online)/online_count if online_count else None,
        'latency_ms':latency,'provenance':provenance,'action_sha256':key}
