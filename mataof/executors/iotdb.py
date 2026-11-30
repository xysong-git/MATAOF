"""IoTDBExecutor：接入 Apache IoTDB 的真实执行器。

职责（Executor 协议）：
1. 执行决策 Agent 选出的策略：equivalent_sql 非空时优先执行该 SQL，
   否则执行原查询（分区裁剪/聚合位置等执行级策略由 IoTDB 引擎按其自身能力执行，
   系统不做超出 SQL 的能力假设）；
2. 采集真实指标：延迟（墙钟时间，含结果集完全消费）、CPU/内存利用率
   （执行期间采样，psutil）、执行状态与失败原因；
   单次执行不产生分位数（P50/P95/P99 置空，不编造）；IO 吞吐暂无法按查询归因，
   置空（如实 unknown）；
3. 可选 baseline 实测：开启 measure_baseline 时先执行原查询作为 baseline，
   为监控 Agent 提供真实对比数据。

错误分类 → execution_status：
- 超时类异常 → timeout；
- 连接类异常（TException/socket 等）→ failed（原因：连接异常）；
- SQL/语句错误 → failed（原因：数据库返回的错误信息）。
所有失败原因均来自真实异常信息，绝不编造。
"""

from __future__ import annotations

import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any, Callable, Optional

from mataof.executors.base import ExecutionResult, Executor
from mataof.executors.merge import MergeError, merge_results, verify_merged
from mataof.agents.optimization_decision.plans.descriptor import validate_plan_dict

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

try:
    from iotdb.Session import Session as _IotdbSession
except ImportError:  # pragma: no cover
    _IotdbSession = None


# 连接类异常关键词（真实错误信息分类，不猜测）
_CONNECTION_KEYWORDS = (
    "connection", "connect", "socket", "refused", "reset", "broken pipe",
    "thrift", "tclosedtransport", "texception", "transport",
    "eof", "closed", "unreachable",
)


def classify_execution_error(exc: Exception) -> tuple[str, str]:
    """把真实异常分类为 (execution_status, failure_reason)。"""
    msg = str(exc)
    low = msg.lower()
    if low.startswith("720:") or any(
        k in low for k in ("timeout", "timed out", "execution is time out", "time limit", "deadline")
    ):
        return "timeout", msg[:300]
    if any(k in low for k in _CONNECTION_KEYWORDS):
        return "failed", f"连接异常：{msg[:300]}"
    return "failed", f"{type(exc).__name__}: {msg[:300]}"


class _PlanPartError(RuntimeError):
    def __init__(self, part: int, error: Exception):
        super().__init__(f"Plan part {part}: {type(error).__name__}: {str(error)[:300]}")
        self.part = part
        self.error = error


class _CpuSampler:
    """执行期间后台采样 CPU/内存利用率（真实测量；psutil 缺失时返回 None）。

    输出平均与峰值两个口径（对应开题报告 3.5：平均与峰值利用率/峰值占用）。
    """

    def __init__(self):
        self._stop = threading.Event()
        self._cpu_samples: list[float] = []
        self._mem_samples: list[float] = []
        self._thread: Optional[threading.Thread] = None

    def start(self):
        if psutil is None:
            return
        psutil.cpu_percent(interval=None)  # 初始化基准
        def _run():
            while not self._stop.is_set():
                try:
                    self._cpu_samples.append(psutil.cpu_percent(interval=None))
                    self._mem_samples.append(psutil.virtual_memory().percent)
                except Exception:
                    break
                self._stop.wait(0.05)
        self._thread = threading.Thread(target=_run, daemon=True)
        self._thread.start()

    def stop(self) -> tuple[Optional[float], Optional[float]]:
        """返回 (cpu_avg, cpu_peak)，归一化 0~1。"""
        if psutil is None:
            return None, None
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if not self._cpu_samples:
            return None, None
        avg = round(sum(self._cpu_samples) / len(self._cpu_samples) / 100.0, 4)
        peak = round(max(self._cpu_samples) / 100.0, 4)
        return avg, peak

    def memory_utilization(self) -> tuple[Optional[float], Optional[float]]:
        """返回 (mem_avg, mem_peak)，归一化 0~1。执行期样本优先，否则单次采样。"""
        if psutil is None:
            return None, None
        try:
            current = psutil.virtual_memory().percent
        except Exception:
            return None, None
        if self._mem_samples:
            avg = round(sum(self._mem_samples) / len(self._mem_samples) / 100.0, 4)
            peak = round(max(max(self._mem_samples), current) / 100.0, 4)
            return avg, peak
        return round(current / 100.0, 4), round(current / 100.0, 4)


@contextmanager
def _measure_df_execution(metrics: dict):
    """统一 df 执行计时；采样器启停在计时外，失败也保留已花费时间。"""
    sampler = _CpuSampler()
    sampler.start()
    started = time.perf_counter()
    try:
        yield started
    finally:
        metrics["response_time_ms"] = (time.perf_counter() - started) * 1000
        metrics["result_mode"] = "df"
        metrics["execution_timing"] = "df_complete_v1"
        cpu_avg, cpu_peak = sampler.stop()
        mem_avg, mem_peak = sampler.memory_utilization()
        for key, value in (("cpu_utilization", cpu_avg), ("cpu_utilization_peak", cpu_peak),
                           ("memory_utilization", mem_avg), ("memory_utilization_peak", mem_peak)):
            if value is not None:
                metrics[key] = value


class IoTDBExecutor:
    """Apache IoTDB 真实执行器。

    session_factory 用于注入连接工厂（测试时注入 mock）。
    """

    name = "iotdb"

    def __init__(self, host: str = "127.0.0.1", port: int = 6667,
                 user: str = "root", password: str = "root",
                 fetch_size: int = 1024, measure_baseline: bool = True,
                 session_factory: Optional[Callable[..., Any]] = None,
                 *, retry_plan_timeout: bool = False, retry_native_plan_timeout: bool = False,
                 paired_native_limit: int = 0):
        self._host = host
        self._port = int(port)
        self._user = user
        self._password = password
        self._fetch_size = int(fetch_size)
        self.measure_baseline = bool(measure_baseline)
        self._retry_plan_timeout = bool(retry_plan_timeout)
        self._retry_native_plan_timeout = bool(retry_native_plan_timeout)
        self._paired_native_remaining = paired_native_limit
        self._paired_native_enabled = paired_native_limit > 0
        self._session_factory = session_factory or _IotdbSession
        self._sessions: dict = {}          # fetch_size → session（参数级杠杆多会话缓存）
        self._exec_lock = threading.Lock()   # Session 非线程安全：执行串行化（B2 并行）
        # 计划执行专用会话池：(fetch_size, slot) → session。与 _sessions 分开，
        # 保证同一 worker slot 上的 Session 串行使用、不同 slot 可并行。
        self._plan_sessions: dict = {}
        self._plan_lock = threading.Lock()

    @property
    def paired_native_remaining(self) -> int:
        return self._paired_native_remaining

    # ------------------------------------------------------------------
    def _open(self, fetch_size: Optional[int] = None) -> Any:
        fs = int(fetch_size) if fetch_size else self._fetch_size
        sess = self._sessions.get(fs)
        if sess is not None:
            return sess
        if self._session_factory is None:
            raise RuntimeError("未安装 apache-iotdb 客户端（pip install apache-iotdb）")
        sess = self._session_factory(
            self._host, self._port, self._user, self._password,
            fetch_size=fs,
        )
        sess.open(False)
        self._sessions[fs] = sess
        return sess

    def close(self) -> None:
        for sess in list(self._sessions.values()) + list(self._plan_sessions.values()):
            try:
                sess.close()
            except Exception:
                pass
        self._sessions = {}
        self._plan_sessions = {}

    def count_devices(self, pattern: str) -> Optional[int]:
        """COUNT DEVICES <pattern> → 设备数（只读；设备清单完整性校验用）。

        无结果/非整数 → None（调用方按“无法校验”处理，不猜测）；
        连接/执行异常向上抛出，由调用方决定降级方式
        （validate_device_inventory 会记录真实原因并剔除该清单）。
        """
        with self._exec_lock:
            session = self._open()
            dataset = session.execute_query_statement(f"COUNT DEVICES {pattern}")
            try:
                if not dataset.has_next():
                    return None
                fields = dataset.next().get_fields()
                if not fields:
                    return None
                try:
                    return int(str(fields[0]))
                except (TypeError, ValueError):
                    return None
            finally:
                dataset.close_operation_handle()

    # ------------------------------------------------------------------
    # 计划执行（多子查询 + DataFrame 合并）
    # ------------------------------------------------------------------
    def _open_plan_session(self, fetch_size: int, slot: int) -> Any:
        """计划执行会话：每个 worker slot 一个独立 Session（并行安全）。"""
        key = (int(fetch_size), int(slot))
        with self._plan_lock:
            sess = self._plan_sessions.get(key)
            if sess is not None:
                return sess
            if self._session_factory is None:
                raise RuntimeError("未安装 apache-iotdb 客户端（pip install apache-iotdb）")
            sess = self._session_factory(
                self._host, self._port, self._user, self._password,
                fetch_size=int(fetch_size),
            )
            sess.open(False)
            self._plan_sessions[key] = sess
            return sess

    def _run_sql_df(self, sql: str, fetch_size: int, slot: int, timings=None):
        """2.0.6 的 todf() 在 SDK 内拉取全部分页并构造 DataFrame。"""
        timings = {} if timings is None else timings
        session = self._open_plan_session(fetch_size, slot)
        started = time.perf_counter()
        try:
            dataset = session.execute_query_statement(sql)
        finally:
            timings['submit_ms'] = (time.perf_counter() - started) * 1000
        try:
            started = time.perf_counter()
            try:
                return dataset.todf()
            finally:
                timings['fetch_convert_ms'] = (time.perf_counter() - started) * 1000
        finally:
            started = time.perf_counter()
            try:
                dataset.close_operation_handle()
            finally:
                timings['close_ms'] = (time.perf_counter() - started) * 1000

    def _run_plan_frames(self, plan: dict, *, timings=None, attempt=1) -> tuple[list, int, int, int]:
        """并行执行计划的子查询；返回 (按计划顺序的 frames, parts, parallel, fetch_size)。"""
        timings = [] if timings is None else timings
        parts = list(plan.get("subqueries") or [])
        ep = plan.get("exec_params") or {}
        fetch_size = ep.get("fetch_size")
        fetch_size = int(fetch_size) if isinstance(fetch_size, (int, float)) \
            and not isinstance(fetch_size, bool) and fetch_size > 0 else self._fetch_size
        parallel = ep.get("parallelism")
        parallel = int(parallel) if isinstance(parallel, int) and not isinstance(parallel, bool) \
            else 1
        parallel = max(1, min(parallel, len(parts)))

        def _run_part(part: int, sql: str, slot: int):
            part_timings = {'attempt': attempt, 'part': part, 'fetch_size': fetch_size}
            timings.append(part_timings)
            try:
                return self._run_sql_df(sql, fetch_size, slot, part_timings)
            except Exception as exc:
                raise _PlanPartError(part, exc) from exc

        numbered_parts = enumerate(parts, start=1)
        if parallel == 1:
            return [_run_part(part, sql, 0) for part, sql in numbered_parts], \
                len(parts), 1, fetch_size

        slots: queue.Queue = queue.Queue()
        for i in range(parallel):
            slots.put(i)

        def _task(part: int, sql: str):
            slot = slots.get()
            try:
                return _run_part(part, sql, slot)
            finally:
                slots.put(slot)

        with ThreadPoolExecutor(max_workers=parallel,
                                thread_name_prefix="mataof-plan") as pool:
            futures = [pool.submit(_task, part, sql) for part, sql in numbered_parts]
            frames = [f.result() for f in futures]   # 保持计划声明顺序
        return frames, len(parts), parallel, fetch_size

    def _execute_plan(self, query: str, plan: dict, *, defer_fallback: bool = False,
                      skip_native_pair: bool = False,
                      paired_native_skip_reason: str = 'native_recovery_exhausted',
                      read_datanode_load: Optional[Callable[[], dict]] = None) -> tuple[dict, str, Optional[str]]:
        """执行计划：子查询 → 合并 → 结构校验；失败回退原查询（计入总耗时）。"""
        metrics: dict = {'plan_part_timings': []}
        if skip_native_pair:
            metrics['paired_native_skip_reason'] = paired_native_skip_reason
        elif self._paired_native_remaining == 0 and plan['plan_id'] != 'baseline_single_df':
            metrics['paired_native_skip_reason'] = 'native_pair_budget_exhausted'
        loads = None
        if read_datanode_load is not None:
            loads = metrics['datanode_load'] = {'plan_before': read_datanode_load()}
        merge_ms = 0.0
        try:
            with _measure_df_execution(metrics) as t0:
                try:
                    frames, parts, parallel, fetch_size = self._run_plan_frames(
                        plan, timings=metrics['plan_part_timings'])
                except _PlanPartError as initial:
                    retry_timeout = self._retry_plan_timeout or (
                        self._retry_native_plan_timeout and plan['plan_id'] == 'baseline_single_df')
                    if not retry_timeout or not str(initial.error).startswith("720:"):
                        raise
                    from iotdb.utils.exception import StatementExecutionException
                    if not isinstance(initial.error, StatementExecutionException):
                        raise

                    reset_started = time.perf_counter()
                    recovery = metrics["plan_timeout_recovery"] = {
                        "plan_key": plan.get("plan_key"),
                        "initial_attempt": {"status": "timeout", "failed_part": initial.part,
                                            "error": str(initial.error),
                                            "elapsed_ms": (reset_started - t0) * 1000},
                    }
                    self.close()
                    retry_started = time.perf_counter()
                    recovery["session_reset_ms"] = (retry_started - reset_started) * 1000
                    retry = recovery["retry_attempt"] = {"status": "failed"}
                    try:
                        frames, parts, parallel, fetch_size = self._run_plan_frames(
                            plan, timings=metrics['plan_part_timings'], attempt=2)
                    except _PlanPartError as repeated:
                        retry.update(status=classify_execution_error(repeated.error)[0],
                                     failed_part=repeated.part, error=str(repeated.error))
                        raise
                    else:
                        retry["status"] = "success"
                    finally:
                        retry["elapsed_ms"] = (time.perf_counter() - retry_started) * 1000
                merge_t0 = time.perf_counter()
                metrics["plan_fetch_wall_ms"] = (merge_t0 - t0) * 1000
                merged = merge_results(plan, frames)
                verify_merged(merged, plan, frames)
                merge_ms = round((time.perf_counter() - merge_t0) * 1000.0, 2)
        except Exception as exc:
            attempt_ms = metrics["response_time_ms"]
            if loads is not None:
                loads['plan_after'] = read_datanode_load()
            if defer_fallback or plan['plan_id'] == 'baseline_single_df':
                error = exc.error if isinstance(exc, _PlanPartError) else exc
                status, reason = classify_execution_error(error)
                metrics.update(response_time_ms=attempt_ms, plan_attempt_status=status,
                               plan_attempt_ms=attempt_ms, plan_fallback=False, plan_error=reason)
                if isinstance(exc, _PlanPartError):
                    metrics["plan_failed_part"] = exc.part
                return metrics, status, reason
            return self._fallback_to_query(
                query, plan, exc, attempt_ms, metrics)

        if loads is not None:
            loads['plan_after'] = read_datanode_load()
        metrics["plan_parts"] = parts
        metrics["plan_parallelism"] = parallel
        metrics["plan_fetch_size"] = fetch_size
        metrics["plan_merge_mode"] = (plan.get("merge") or {}).get("mode")
        metrics["plan_merge_ms"] = merge_ms
        metrics["plan_rows"] = int(len(merged))
        metrics["plan_columns"] = int(len(merged.columns))
        metrics["plan_fallback"] = False
        metrics["plan_attempt_status"] = "success"
        if (not skip_native_pair and self._paired_native_remaining > 0
                and plan["plan_id"] != "baseline_single_df"):
            self._paired_native_remaining -= 1
            started = time.perf_counter()
            if loads is not None:
                loads['native_before'] = read_datanode_load()
            native_metrics: dict = {}
            native_timings = {'attempt': 1, 'fetch_size': self._fetch_size}
            metrics['paired_native_timings'] = [native_timings]
            try:
                with _measure_df_execution(native_metrics):
                    reference = self._run_sql_df(query, self._fetch_size, -1, native_timings)
            except Exception as exc:
                metrics["paired_native_error"] = str(exc)
                reference = None
            finally:
                native_ms = native_metrics["response_time_ms"]
                if loads is not None:
                    loads['native_after'] = read_datanode_load()

            if reference is not None:
                from mataof.executors.value_comparison import compare_results
                equivalent, reason = compare_results(reference, merged)
                same_load = True
                if loads is not None:
                    plan_load = loads['plan_before']
                    plan_bucket = (plan_load['node_id'], plan_load['bucket'])
                    same_load = plan_load['bucket'] in ('low', 'high') and all(
                        (sample['node_id'], sample['bucket']) == plan_bucket for sample in loads.values())
                metrics["result_equivalent"] = equivalent
                metrics["result_verification_error"] = reason
                metrics["paired_native_reference"] = {
                    "source": "executor_paired_native", "plan_id": "baseline_single_df",
                    "scope": "same_query", "comparable": equivalent and same_load,
                    "count": 1, "response_time_ms": native_ms,
                    "result_mode": "df", "execution_timing": native_metrics["execution_timing"],
                }
            metrics["paired_native_validation_ms"] = (time.perf_counter() - started) * 1000
        return metrics, "success", None

    def _fallback_to_query(self, query: str, plan: dict, exc: Exception,
                           attempt_ms: float,
                           metrics: dict) -> tuple[dict, str, Optional[str]]:
        """计划失败 → 用原查询回退；总耗时 = 尝试 + 回退（不隐藏失败成本）。"""
        fb_metrics, fb_status, fb_reason = self._execute_single_df(query)
        fallback_ms = fb_metrics["response_time_ms"]
        total_ms = attempt_ms + fallback_ms
        out = {**metrics, **fb_metrics}
        attempt_status = "failed"
        if isinstance(exc, _PlanPartError):
            out["plan_failed_part"] = exc.part
            exc = exc.error
            attempt_status, _ = classify_execution_error(exc)
        out.update({
            "response_time_ms": total_ms,
            "plan_fallback": True,
            "plan_attempt_status": attempt_status,
            "plan_attempt_ms": attempt_ms,
            "plan_fallback_ms": fallback_ms,
            "plan_parts": len(plan.get("subqueries") or []),
            "plan_parallelism": (plan.get("exec_params") or {}).get("parallelism"),
            "plan_merge_mode": (plan.get("merge") or {}).get("mode"),
            "plan_error": f"{type(exc).__name__}: {str(exc)[:300]}",
            "plan_fallback_query_id": plan.get("plan_id"),
        })
        if fb_status == "success":
            return out, "success", None
        reason = (f"计划执行失败（{type(exc).__name__}: {str(exc)[:160]}）；"
                  f"回退原查询失败：{fb_reason}")
        return out, fb_status, reason

    # ------------------------------------------------------------------
    def _run_sql(self, sql: str, sampler: _CpuSampler,
                 fetch_size: Optional[int] = None) -> tuple[dict, str, Optional[str]]:
        """执行一条 SQL → (metrics, execution_status, failure_reason)。metrics 只含实测值。"""
        metrics: dict = {}
        try:
            session = self._open(fetch_size=fetch_size)
        except Exception as exc:
            status, reason = classify_execution_error(exc)
            return {}, status, reason

        t0 = time.perf_counter()
        sampler.start()
        try:
            dataset = session.execute_query_statement(sql)
            try:
                while dataset.has_next():
                    dataset.next()      # 完整消费结果集（真实代价）
            finally:
                dataset.close_operation_handle()
        except Exception as exc:
            sampler.stop()
            status, reason = classify_execution_error(exc)
            return metrics, status, reason
        finally:
            sampler.stop()

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        metrics["response_time_ms"] = elapsed_ms
        cpu_avg, cpu_peak = sampler.stop()
        if cpu_avg is not None:
            metrics["cpu_utilization"] = cpu_avg
        if cpu_peak is not None:
            metrics["cpu_utilization_peak"] = cpu_peak
        mem_avg, mem_peak = sampler.memory_utilization()
        if mem_avg is not None:
            metrics["memory_utilization"] = mem_avg
        if mem_peak is not None:
            metrics["memory_utilization_peak"] = mem_peak
        return metrics, "success", None

    def _execute_single(self, sql: str,
                        fetch_size: Optional[int] = None) -> tuple[dict, str, Optional[str]]:
        """执行一条 SQL（独立采样）→ (metrics, execution_status, failure_reason)。"""
        return self._run_sql(sql, _CpuSampler(), fetch_size=fetch_size)

    def _execute_single_df(self, sql: str,
                           fetch_size: Optional[int] = None, *, retry_timeout: bool = False
                           ) -> tuple[dict, str, Optional[str]]:
        """执行一条 SQL（DataFrame 批量消费，独立采样）→ (metrics, status, reason)。"""
        metrics: dict = {'native_query_timings': []}
        try:
            with _measure_df_execution(metrics) as started:
                # slot -1：原查询会话；计划 worker 使用各自独立的 slot。
                fs = int(fetch_size or self._fetch_size)
                timings = {'attempt': 1, 'fetch_size': fs}
                metrics['native_query_timings'].append(timings)
                try:
                    df = self._run_sql_df(sql, fs, -1, timings)
                except Exception as initial:
                    if not retry_timeout or not str(initial).startswith("720:"):
                        raise
                    from iotdb.utils.exception import StatementExecutionException
                    if not isinstance(initial, StatementExecutionException):
                        raise
                    reset_started = time.perf_counter()
                    recovery = metrics["native_timeout_recovery"] = {
                        "initial_attempt": {"status": "timeout", "error": str(initial),
                                            "elapsed_ms": (reset_started - started) * 1000},
                    }
                    self.close()
                    retry_started = time.perf_counter()
                    recovery["session_reset_ms"] = (retry_started - reset_started) * 1000
                    retry = recovery["retry_attempt"] = {"status": "failed"}
                    timings = {'attempt': 2, 'fetch_size': fs}
                    metrics['native_query_timings'].append(timings)
                    try:
                        df = self._run_sql_df(sql, fs, -1, timings)
                    except Exception as repeated:
                        retry.update(status=classify_execution_error(repeated)[0], error=str(repeated))
                        raise
                    else:
                        retry["status"] = "success"
                    finally:
                        retry["elapsed_ms"] = (time.perf_counter() - retry_started) * 1000
        except Exception as exc:
            status, reason = classify_execution_error(exc)
            return metrics, status, reason

        metrics["result_rows"] = int(len(df))
        metrics["result_columns"] = int(len(df.columns))
        return metrics, "success", None

    @staticmethod
    def _fetch_size_of(strategy: dict) -> Optional[int]:
        """从策略参数提取 fetch_size（候选生成器给出的执行级参数）。"""
        sp = (strategy or {}).get("strategy_parameters") or {}
        if not isinstance(sp, dict):
            return None
        v = (sp.get("fetch_size") or {}).get("fetch_size")
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
            return int(v)
        return None

    # ------------------------------------------------------------------
    def execute_raw(self, sql: str, result_mode: str = "df",
                    fetch_size: Optional[int] = None) -> ExecutionResult:
        """原生 SQL 直发（无策略/无计划）· 双口径。

        row：逐行消费（与历史 native baseline 完全一致）；
        df ：DataFrame 完整消费（默认，与 agent 计划路径同消费与计时方式）。
        df 遇服务端 720 时重建会话并重试一次，计时保留两次尝试和会话重建。
        用于隔离“客户端批量读”与“决策/计划”各自的贡献。
        """
        if result_mode not in ("row", "df"):
            raise ValueError(f"未知 result_mode: {result_mode}（仅支持 row/df）")
        with self._exec_lock:
            if result_mode == "df":
                metrics, status, reason = self._execute_single_df(sql, fetch_size, retry_timeout=True)
            else:
                metrics, status, reason = self._execute_single(sql, fetch_size)
        return ExecutionResult(
            execution_status=status,
            failure_reason=reason,
            metrics=metrics,
            baseline_metrics=None,
            timestamp=int(time.time() * 1000),
        )

    def execute(self, query: str, query_id: str, strategy: dict) -> ExecutionResult:
        """执行查询（baseline 实测可选 + 策略执行），返回事实性结果。

        执行串行化（B2 并行下 Session 非线程安全；执行本身仅 ~30ms，
        锁开销可忽略——LLM 调用才是并行收益来源）。
        策略参数 fetch_size 由候选生成器给出，此处按参数选择会话批次。
        """
        with self._exec_lock:
            strategy = strategy or {}
            timestamp = int(time.time() * 1000)

            baseline_metrics: Optional[dict] = None
            if self.measure_baseline and not self._paired_native_enabled and query.strip():
                b_metrics, b_status, _ = self._execute_single_df(query)
                if b_status == "success":
                    baseline_metrics = b_metrics
                # baseline 失败：不携带 baseline（监控 Agent 如实标记，不编造）

            # 计划优先：decision 输出的 execution_plan 是决策 Agent 编译好的
            # 可执行动作（子查询 + 合并规格），执行器只执行、不再生成 SQL。
            plan_raw = strategy.get("execution_plan")
            plan, plan_error = validate_plan_dict(plan_raw) \
                if isinstance(plan_raw, dict) else (None, None)
            result_mode = ((plan or {}).get("exec_params") or {}).get("result_mode", "df")
            if plan is not None and result_mode == "df":
                plan_options = {}
                if strategy.get("defer_plan_fallback") is True:
                    plan_options['defer_fallback'] = True
                if strategy.get("skip_native_pair") is True:
                    plan_options['skip_native_pair'] = True
                    if 'paired_native_skip_reason' in strategy:
                        plan_options['paired_native_skip_reason'] = strategy['paired_native_skip_reason']
                if strategy.get('read_datanode_load') is not None:
                    plan_options['read_datanode_load'] = strategy['read_datanode_load']
                metrics, status, reason = self._execute_plan(query, plan, **plan_options)
            else:
                sql = strategy.get("equivalent_sql")
                if not sql or not isinstance(sql, str):
                    sql = query   # 执行级策略：SQL 不变，由引擎按其能力执行
                fetch_size = self._fetch_size_of(strategy)
                metrics, status, reason = self._execute_single_df(sql, fetch_size=fetch_size)
                if plan_raw is not None:
                    metrics["plan_fallback"] = True
                    metrics["plan_error"] = plan_error or "计划 result_mode 不是 df"
        return ExecutionResult(
            execution_status=status,
            failure_reason=reason,
            metrics=metrics,
            baseline_metrics=baseline_metrics,
            timestamp=timestamp,
        )
