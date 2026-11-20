"""共享 LLM 层：兼容 chat() API 与可观测的结构化调用。

设计约束（与系统核心原则一致）：
- LLM 不生产执行事实；旧增强调用保持失败返回 None 的兼容语义。
  required 计划选择模式由调用方显式验证行动并记录失败/安全回退，不能静默降级；
- OpenAI 兼容协议用 stdlib urllib 直接发 REST 请求，结构化响应由 jsonschema 校验；
- 可追踪：每次调用写入 JSONL 日志（时间/延迟/状态/用量；完整内容默认不落盘）；
- 传输失败由兼容 chat() 返回 None；chat_result 提供观测，业务失败政策由调用方决定。

配置（配置文件 "llm" 节）：
    {"provider": "none"}                                  # 禁用（默认）
    {"provider": "openai", "connection_file": "config.llm.json"}  # 统一三字段连接
    {"provider": "openai", "base_url": "...",             # OpenAI 兼容 API
     "api_key": "..." 或环境变量 LLM_API_KEY/OPENAI_API_KEY, "model": "..."}
    {"provider": "local", "url": "http://127.0.0.1:8000/generate",
     "model": "qwen2.5-3b"}                               # 本地推理服务（MAPO 式 FastAPI）
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import threading
import time
import urllib.request
import urllib.error
import uuid
from typing import Any, Callable, Optional

# 调用日志（JSONL，追加）；None 表示不落盘
_DEFAULT_LOG = None
_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _connection_file(spec: dict) -> Optional[Path]:
    name = spec.get('connection_file')
    if not name:
        return None
    path = Path(name)
    return path if path.is_absolute() else _PROJECT_ROOT / path


def resolve_llm_spec(spec: dict) -> dict:
    """Merge the shared three-field connection into an entry point's runtime options."""
    resolved = dict(spec)
    path = _connection_file(spec)
    if path is not None and spec.get('provider') != 'none':
        with path.open(encoding='utf-8') as stream:
            connection = json.load(stream)
        resolved.update({key: connection[key] for key in ('model', 'base_url', 'api_key')})
        resolved.pop('connection_file')
    resolved.setdefault('provider', 'openai' if resolved.get('base_url') else 'none')
    return resolved


def load_llm_config(path) -> dict:
    """Read either an application config or the shared connection file."""
    with Path(path).open(encoding='utf-8') as stream:
        config = json.load(stream)
    return resolve_llm_spec(config.get('llm', config))


def llm_config_files(path) -> list[Path]:
    """Include the shared connection when freezing experiment input hashes."""
    path = Path(path).resolve()
    with path.open(encoding='utf-8') as stream:
        config = json.load(stream)
    connection = _connection_file(config.get('llm', config))
    return [path, connection.resolve()] if connection is not None else [path]


def _schema_type(value):
    if value is None:
        return 'null'
    if isinstance(value, bool):
        return 'boolean'
    if isinstance(value, int):
        return 'integer'
    if isinstance(value, float):
        return 'number'
    return 'string'


def _strict_openai_schema(schema: dict) -> dict:
    """Encode the action schema in OpenAI's strict subset without losing constants."""
    if 'const' in schema:
        value = schema['const']
        # Fixed lists are encoded as a single JSON string, then restored below.
        # This keeps exact contents/order without unsupported tuple constraints.
        if isinstance(value, (list, dict)):
            value = json.dumps(value, ensure_ascii=False, separators=(',', ':'))
        return {'type': _schema_type(value), 'enum': [value]}
    result = dict(schema)
    if 'anyOf' in schema:
        result['anyOf'] = [_strict_openai_schema(item) for item in schema['anyOf']]
    if 'items' in schema:
        result['items'] = _strict_openai_schema(schema['items'])
    if 'properties' in schema:
        required = schema.get('required', [])
        properties = {}
        for name, field in schema['properties'].items():
            normalized = _strict_openai_schema(field)
            properties[name] = (normalized if name in required else
                                {'anyOf': [normalized, {'type': 'null'}]})
        result.update(type='object', properties=properties, required=list(properties),
                      additionalProperties=False)
    if 'enum' in result and 'type' not in result:
        result['type'] = _schema_type(result['enum'][0])
    return result


def _restore_openai_value(value, schema):
    from jsonschema import Draft202012Validator

    if 'const' in schema and isinstance(schema['const'], (list, dict)):
        expected = json.dumps(schema['const'], ensure_ascii=False, separators=(',', ':'))
        if value != expected:
            raise ValueError('Structured response changed a fixed value')
        return schema['const']
    if 'anyOf' in schema:
        for variant in schema['anyOf']:
            try:
                restored = _restore_openai_value(value, variant)
            except (ValueError, TypeError, AttributeError):
                continue
            if Draft202012Validator(variant).is_valid(restored):
                return restored
        raise ValueError('Structured response does not match an allowed action')
    if 'properties' in schema:
        required = schema.get('required', [])
        return {name: _restore_openai_value(item, schema['properties'][name])
                for name, item in value.items()
                if item is not None or name in required}
    if 'items' in schema:
        return [_restore_openai_value(item, schema['items']) for item in value]
    return value


def _record_call(client, entry: dict) -> None:
    """Keep this thread's transport observation without changing chat()."""
    client._call_state.value = dict(entry)
    _log_call(client.log_file, entry)


def chat_result(client, messages: list[dict], *, max_tokens: int = 256,
                timeout_s: float = 60.0, response_schema: Optional[dict] = None) -> dict:
    """Metadata adapter for existing clients and injected FakeLLMs.

    Missing usage is unknown, never estimated from characters. The caller owns
    required-LLM/fallback policy; legacy chat() continues to return text/None.
    """
    started = time.monotonic()
    state = getattr(client, '_call_state', None)
    if state is not None:
        state.value = {}
    error = None
    try:
        options = {'max_tokens': max_tokens, 'timeout_s': timeout_s}
        if response_schema is not None:
            if not getattr(client, 'supports_json_schema', False):
                raise ValueError('Client does not support JSON Schema output constraints')
            options['response_schema'] = response_schema
        value = client.chat(messages, **options)
    except Exception as exc:
        value, error = None, type(exc).__name__
    observed = dict(getattr(state, 'value', {}) or {}) if state is not None else {}
    value = value if isinstance(value, str) and value.strip() else None
    return {
        'call_id': uuid.uuid4().hex, 'text': value,
        'status': 'success' if value is not None else 'failed',
        'provider': observed.get('provider', getattr(client, 'name', 'injected')),
        'model': observed.get('model', getattr(client, 'model', None)),
        'usage': observed.get('usage'), 'finish_reason': observed.get('finish_reason'),
        'http_status': (observed.get('http_status') if type(observed.get('http_status')) is int else
                        observed.get('status') if type(observed.get('status')) is int else None),
        'cache_hit': bool(observed.get('cache_hit') or observed.get('status') == 'cache_hit'),
        'latency_ms': (time.monotonic()-started)*1000.0,
        'error': error or observed.get('error'),
        'error_code': observed.get('error_code'),
        'request_sent': observed.get('request_sent'),
        'response_schema_sha256': observed.get('response_schema_sha256'),
    }


class LLMClient:
    """LLM 客户端抽象。chat 返回文本；任何失败返回 None。"""

    name: str = "abstract"

    def chat(self, messages: list[dict], max_tokens: int = 2048,
             timeout_s: float = 60.0) -> Optional[str]:
        raise NotImplementedError


def _log_call(log_file: Optional[str], entry: dict) -> None:
    if not log_file:
        return
    try:
        os.makedirs(os.path.dirname(log_file) or ".", exist_ok=True)
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        pass


def _is_local_host(url: str) -> bool:
    """本地/回环地址（本地 vLLM 等推理服务不应绕经系统代理）。"""
    try:
        from urllib.parse import urlparse
        host = (urlparse(url).hostname or "").lower()
        return host in ("localhost", "127.0.0.1", "::1") or host.endswith(".local")
    except Exception:
        return False


def _post_json(url: str, payload: dict, headers: dict,
               timeout_s: float) -> tuple[int, str]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    if _is_local_host(url):
        # 本地推理服务直连，绕过系统代理（http_proxy 等环境变量）
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    else:
        opener = urllib.request.build_opener()   # 远程 API 遵循系统代理配置
    try:
        with opener.open(req, timeout=timeout_s) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return resp.status, body
    except urllib.error.HTTPError as exc:
        # Preserve the actual server diagnostic (e.g. context-window limits).
        return exc.code, exc.read().decode('utf-8', errors='replace')


class OpenAICompatClient(LLMClient):
    """OpenAI 兼容 Chat Completions 客户端（DeepSeek/OpenAI/自建端点通用）。

    _post 可注入用于测试。
    """

    name = "openai"
    supports_json_schema = True

    def __init__(self, base_url: str, model: str, api_key: str,
                 timeout_s: float = 60.0, max_tokens: int = 2048,
                 log_file: Optional[str] = None,
                 extra_body: Optional[dict] = None,
                 _post: Optional[Callable[..., tuple[int, str]]] = None):
        self.base_url = str(base_url).rstrip("/").removesuffix('/chat/completions')
        self.model = str(model)
        self.api_key = api_key
        self.timeout_s = float(timeout_s)
        self.default_max_tokens = int(max_tokens)
        self.log_file = log_file
        self.extra_body = extra_body or {}
        model_name = self.model.rsplit('/', 1)[-1].lower()
        self._openai_model = model_name.startswith(('gpt-', 'chatgpt-', 'o1', 'o3', 'o4'))
        self._reasoning_model = bool(re.match(r'^(gpt-(?:[5-9]|\d{2,})(?:[.-]|$)|o[134](?:-|$))', model_name))
        self._qwen3 = 'qwen3' in model_name
        self.cache_identity = {'base_url': self.base_url, 'model': self.model,
                               'extra_body': self.extra_body, 'transport_version': 2}
        self._post = _post or _post_json
        self._call_state = threading.local()
        self._quota_error = None

    def chat(self, messages: list[dict], max_tokens: int = 0,
             timeout_s: float = 0.0, *, response_schema: Optional[dict] = None) -> Optional[str]:
        t0 = time.time()
        entry = {
            "ts": int(t0 * 1000), "provider": "openai", "model": self.model,
            "messages": len(messages),
            "max_tokens": max_tokens or self.default_max_tokens,
            "request_sent": False,
        }
        if self._quota_error is not None:
            _record_call(self, {**entry, **self._quota_error,
                                'status': 'unavailable', 'latency_ms': 0})
            return None
        try:
            payload = {
                "model": self.model,
                "messages": messages,
                "max_tokens": max_tokens or self.default_max_tokens,
                "stream": False,
            }
            payload.update(self.extra_body)   # 透传 vLLM 等实现的扩展参数
            if self._qwen3:
                payload['chat_template_kwargs'] = {
                    **payload.get('chat_template_kwargs', {}), 'enable_thinking': False}
            if self._openai_model:
                payload.pop('chat_template_kwargs', None)
                limit = payload.pop('max_tokens')
                if self._reasoning_model:
                    # Role budgets describe the short action; leave room for hidden reasoning.
                    limit = max(1024, limit * 4)
                    payload['reasoning_effort'] = 'low'
                    for key in ('temperature', 'top_p', 'logprobs', 'top_logprobs'):
                        payload.pop(key, None)
                payload['max_completion_tokens'] = limit
                entry['max_completion_tokens'] = limit
            if response_schema is not None:
                wire_schema = response_schema
                if self._openai_model:
                    wire_schema = {'type': 'object', 'properties': {
                        'result': _strict_openai_schema(response_schema)},
                        'required': ['result'], 'additionalProperties': False}
                    payload['messages'] = [*messages, {'role': 'system', 'content':
                        'Return the action inside the response_format result object. '
                        'For fields constrained to a JSON-encoded string, copy the exact schema literal; '
                        'the host restores those fixed lists or objects. Use null for omitted optional fields.'}]
                payload['response_format'] = {'type': 'json_schema', 'json_schema': {
                    'name': 'mataof_agent_action', 'strict': True, 'schema': wire_schema}}
                entry['response_schema_sha256'] = hash_messages(response_schema)
            entry['request_sent'] = True
            status, body = self._post(
                f"{self.base_url}/chat/completions",
                payload,
                {
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                timeout_s or self.timeout_s,
            )
            entry.update({"status": status, "latency_ms": round((time.time() - t0) * 1000)})
            if status != 200:
                entry["error"] = body[:4096]
                try:
                    diagnostic = json.loads(body).get('error', {})
                except (ValueError, AttributeError):
                    diagnostic = {}
                if isinstance(diagnostic, dict):
                    entry['error_code'] = diagnostic.get('code') or diagnostic.get('type')
                    if status == 429 and (
                            entry['error_code'] in ('credit_balance_exhausted', 'insufficient_quota')
                            or diagnostic.get('type') == 'insufficient_quota'):
                        self._quota_error = {key: entry[key] for key in ('error', 'error_code')}
                _record_call(self, entry)
                return None
            data = json.loads(body)
            entry['usage'] = data.get('usage') if isinstance(data.get('usage'), dict) else None
            entry['finish_reason'] = (data.get('choices') or [{}])[0].get('finish_reason')
            text = (data.get("choices") or [{}])[0].get("message", {}).get("content")
            if not isinstance(text, str) or not text.strip():
                entry["error"] = "空响应"
                _record_call(self, entry)
                return None
            entry["response_chars"] = len(text)
            if response_schema is not None and self._openai_model:
                from jsonschema import Draft202012Validator

                wire_value = json.loads(text)
                Draft202012Validator(wire_schema).validate(wire_value)
                restored = _restore_openai_value(wire_value['result'], response_schema)
                Draft202012Validator(response_schema).validate(restored)
                text = json.dumps(restored, ensure_ascii=False, separators=(',', ':'))
            _record_call(self, entry)
            return text.strip()
        except Exception as exc:  # 网络/超时/解析——一律降级 None
            entry.update({"error": f"{type(exc).__name__}: {str(exc)[:200]}",
                          "latency_ms": round((time.time() - t0) * 1000)})
            _record_call(self, entry)
            return None


class LocalHTTPClient(LLMClient):
    """本地推理服务客户端（MAPO 式 FastAPI：POST {"messages", "max_tokens"} → {"text"}）。"""

    name = "local"

    def __init__(self, url: str, model: str = "local", timeout_s: float = 120.0,
                 max_tokens: int = 2048, log_file: Optional[str] = None,
                 _post: Optional[Callable[..., tuple[int, str]]] = None):
        self.url = str(url)
        self.model = str(model)
        self.timeout_s = float(timeout_s)
        self.default_max_tokens = int(max_tokens)
        self.log_file = log_file
        self._post = _post or _post_json
        self._call_state = threading.local()

    def chat(self, messages: list[dict], max_tokens: int = 0,
             timeout_s: float = 0.0) -> Optional[str]:
        t0 = time.time()
        entry = {"ts": int(t0 * 1000), "provider": "local", "model": self.model,
                 "messages": len(messages), "max_tokens": max_tokens or self.default_max_tokens}
        try:
            status, body = self._post(
                self.url,
                {"messages": messages, "max_tokens": max_tokens or self.default_max_tokens},
                {"Content-Type": "application/json"},
                timeout_s or self.timeout_s,
            )
            entry.update({"status": status, "latency_ms": round((time.time() - t0) * 1000)})
            if status != 200:
                entry["error"] = body[:4096]
                _record_call(self, entry)
                return None
            decoded = json.loads(body)
            text = decoded.get("text")
            entry['usage'] = decoded.get('usage') if isinstance(decoded.get('usage'), dict) else None
            entry['finish_reason'] = decoded.get('finish_reason')
            if not isinstance(text, str) or not text.strip():
                entry["error"] = "空响应"
                _record_call(self, entry)
                return None
            entry["response_chars"] = len(text)
            _record_call(self, entry)
            return text.strip()
        except Exception as exc:
            entry.update({"error": f"{type(exc).__name__}: {str(exc)[:200]}",
                          "latency_ms": round((time.time() - t0) * 1000)})
            _record_call(self, entry)
            return None


def hash_messages(messages: list) -> str:
    """对消息序列做稳定哈希（缓存键）。"""
    return hashlib.sha256(
        json.dumps(messages, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


class CachedLLMClient(LLMClient):
    """LLM 输出缓存包装（B3）：同 prompt（含模型名）→ 直接返回缓存响应。

    - 持久化写穿（cache_file JSON），线程安全；容量上限（默认 100k 条）；
    - 缓存只缓存原始响应文本——各 Agent 的解析/校验照常执行，
      编造检测等安全机制不受影响；
    - 命中时不产生底层调用（LLM 开销趋零），统计在 log_file 中标记 cached。
    """

    name = "cached"

    @property
    def supports_json_schema(self):
        return getattr(self._inner, 'supports_json_schema', False)

    def __init__(self, inner: LLMClient, cache_file: str,
                 max_entries: int = 100_000, log_file: Optional[str] = None):
        self._inner = inner
        self.cache_file = cache_file
        self.max_entries = int(max_entries)
        self.log_file = log_file
        self._lock = threading.Lock()
        self._call_state = threading.local()
        self._entries: dict = {}
        self._load()

    def _load(self):
        try:
            if os.path.exists(self.cache_file):
                with open(self.cache_file, encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict) and isinstance(data.get("entries"), dict):
                    self._entries = data["entries"]
        except (OSError, json.JSONDecodeError):
            self._entries = {}

    def _save(self):
        try:
            os.makedirs(os.path.dirname(self.cache_file) or ".", exist_ok=True)
            tmp = self.cache_file + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"entries": self._entries}, f, ensure_ascii=False,
                          separators=(",", ":"))
            os.replace(tmp, self.cache_file)
        except OSError:
            pass

    def chat(self, messages: list, max_tokens: int = 0,
             timeout_s: float = 0.0, *, response_schema: Optional[dict] = None) -> Optional[str]:
        key = f"{getattr(self._inner, 'model', self._inner.name)}::{hash_messages(messages)}"
        if hasattr(self._inner, 'cache_identity'):
            key += '::transport:' + hash_messages([
                self._inner.cache_identity, max_tokens or self._inner.default_max_tokens])
        schema_hash = hash_messages(response_schema) if response_schema is not None else None
        if schema_hash:
            key += '::json_schema:'+schema_hash
        with self._lock:
            if key in self._entries:
                text = self._entries[key]
                _record_call(self, {
                    "ts": int(time.time() * 1000), "provider": "cached",
                    "model": getattr(self._inner, "model", ""),
                    "messages": len(messages), "status": "cache_hit",
                    "response_schema_sha256": schema_hash,
                })
                return text
        result = chat_result(self._inner, messages, max_tokens=max_tokens, timeout_s=timeout_s,
                             response_schema=response_schema)
        text = result["text"]
        self._call_state.value = {k: v for k, v in result.items() if k != "text"}
        if text is not None:
            with self._lock:
                if len(self._entries) >= self.max_entries:
                    # 容量保护：清掉最早一半（缓存是易失优化，不承担正确性）
                    for k in list(self._entries.keys())[: self.max_entries // 2]:
                        del self._entries[k]
                self._entries[key] = text
                self._save()
        return text


def build_llm_client(spec: Optional[dict]) -> Optional[LLMClient]:
    """按配置构造 LLM 客户端；provider=none/无配置/缺密钥 → None（安全降级）。

    OpenAI 兼容 API 的 api_key 支持配置文件或环境变量 LLM_API_KEY/OPENAI_API_KEY。
    cache_file 非空时自动包一层 CachedLLMClient（B3）。
    """
    if not isinstance(spec, dict):
        return None
    spec = resolve_llm_spec(spec)
    provider = str(spec.get("provider") or ('openai' if spec.get('base_url') else 'none'))
    log_file = spec.get("log_file") or _DEFAULT_LOG
    timeout_s = float(spec.get("timeout_s") or 60.0)
    max_tokens = int(spec.get("max_tokens") or 2048)
    cache_file = spec.get("cache_file")

    client: Optional[LLMClient] = None
    if provider in ("none", ""):
        return None
    if provider == "openai":
        base_url = spec.get("base_url")
        model = spec.get("model")
        api_key = spec.get("api_key") or os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
        if not api_key and base_url and _is_local_host(base_url):
            api_key = 'EMPTY'
        if not base_url or not model or not api_key:
            return None   # 缺配置 → 静默降级（规则路径照常）
        client = OpenAICompatClient(base_url=base_url, model=model, api_key=api_key,
                                    timeout_s=timeout_s, max_tokens=max_tokens,
                                    log_file=log_file,
                                    extra_body=spec.get("extra_body")
                                               if isinstance(spec.get("extra_body"), dict)
                                               else None)
    elif provider == "local":
        url = spec.get("url")
        if url:
            client = LocalHTTPClient(url=url, model=str(spec.get("model") or "local"),
                                     timeout_s=timeout_s, max_tokens=max_tokens,
                                     log_file=log_file)
    if client is not None and isinstance(cache_file, str) and cache_file.strip():
        client = CachedLLMClient(client, cache_file=cache_file.strip(), log_file=log_file)
    return client
