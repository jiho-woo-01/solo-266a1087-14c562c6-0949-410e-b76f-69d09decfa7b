"""多分支推理引擎。

引擎把固定权重模型与分页 KV 缓存结合起来：

* 同一提示词一次 prefill，产生的物理帧在所有新分支间共享；
* 分支追加 token 时复用已有缓存做增量解码；
* 整次追加在 *提交时刻* 先做容量预检并预留物理帧（含 COW），放不下则整次拒绝
  （CacheFullError），分支进度不变、本次追加不占页；
* 实际的 NumPy 解码计算在锁外的后台线程进行，因此长续写期间页面仍可刷新
  分支与页池状态，也可以关闭分支；
* 关闭分支立即标记该分支的在途追加为“已中止”，并只回收引用计数归零的帧，
  这些帧立刻可被其他分支的追加使用；晚到的解码结果检测到任务已中止后只做
  预留取消，绝不写回已经回收的页；
* 追加成功提交后的预测与从头推理一致（测试保证误差 ≤ 1e-5）。

所有状态变更都在同一把锁内完成且只做 O(页数) 的轻量操作，耗时的模型计算不
持锁，适配 Flask 多线程部署。
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field

import numpy as np

from .model import TinyCausalLM, TinyConfig
from .paged_cache import AppendPlan, CacheFullError, PagedKVCache


class EngineError(ValueError):
    """请求参数类错误（对应 HTTP 400）。"""


class BranchNotFound(KeyError):
    """分支不存在（对应 HTTP 404）。"""


class BranchBusy(RuntimeError):
    """分支已有一次正在进行的追加（对应 HTTP 409）。"""


class AppendAborted(RuntimeError):
    """追加在解码期间被关闭分支中止（对应 HTTP 409，提示“未完成”）。"""


@dataclass
class Branch:
    branch_id: int
    prompt: list[int]
    tokens: list[int]
    page_table: list[int]
    length: int
    last_logits: np.ndarray  # 预测“下一 token”用的 logits
    created_from: int | None = None
    append_count: int = 0
    last_refused: str | None = None
    history: list[dict] = field(default_factory=list)
    running: bool = False
    pending: dict | None = None  # 在途追加信息（提交快照），供页面展示


@dataclass
class _AppendJob:
    """一次追加的后台任务句柄。"""

    job_id: int
    branch_id: int
    token_ids: list[int]
    plan: AppendPlan
    done: threading.Event
    aborted: bool = False
    error: BaseException | None = None
    result_view: dict | None = None


class InferenceEngine:
    def __init__(self, config: TinyConfig | None = None,
                 page_size: int = 4, max_pages: int = 16):
        self.cfg = config or TinyConfig()
        self.model = TinyCausalLM(self.cfg)
        self.cache = PagedKVCache(
            n_layers=self.cfg.n_layers,
            n_heads=self.cfg.n_heads,
            head_dim=self.cfg.head_dim,
            page_size=page_size,
            max_pages=max_pages,
        )
        self._lock = threading.RLock()
        self._branches: dict[int, Branch] = {}
        self._jobs: dict[int, _AppendJob] = {}
        self._next_id = 1
        self._next_job_id = 1
        # 测试钩子：每个 token 解码前后调用，可用于阻塞/观测在途追加。
        # 生产环境保持为 None，无任何额外开销。
        self.decode_gate = None

    # ------------------------------------------------------------------ #
    # 工具
    # ------------------------------------------------------------------ #
    def _validate_ids(self, ids, name: str) -> list[int]:
        if not isinstance(ids, (list, tuple)):
            raise EngineError(f"{name} 必须是 token ID 列表")
        out: list[int] = []
        for tid in ids:
            if isinstance(tid, bool) or not isinstance(tid, int):
                raise EngineError(f"{name} 中的 token ID 必须是整数，收到 {tid!r}")
            if not (0 <= tid < self.cfg.vocab_size):
                raise EngineError(
                    f"{name} 中的 token ID {tid} 超出词表范围 [0, {self.cfg.vocab_size - 1}]")
            out.append(tid)
        return out

    @staticmethod
    def _top5(logits: np.ndarray) -> list[dict]:
        order = np.argsort(logits)[::-1][:5]
        return [{"token_id": int(i), "logit": float(logits[i])} for i in order]

    def _branch_view(self, b: Branch) -> dict:
        return {
            "branch_id": b.branch_id,
            "prompt": list(b.prompt),
            "tokens": list(b.tokens),
            "length": b.length,
            "logical_pages": len(b.page_table),
            "page_table": list(b.page_table),
            "append_count": b.append_count,
            "last_refused": b.last_refused,
            "running": b.running,
            "pending": dict(b.pending) if b.pending else None,
            "prediction": {
                "next_token_id": int(np.argmax(b.last_logits)),
                "top5": self._top5(b.last_logits),
            },
            "history": list(b.history),
        }

    # ------------------------------------------------------------------ #
    # 创建分支：同一提示词只 prefill 一次，物理帧跨分支共享
    # ------------------------------------------------------------------ #
    def create_branches(self, prompt_ids, count: int = 1) -> list[dict]:
        ids = self._validate_ids(prompt_ids, "prompt")
        if not ids:
            raise EngineError("提示词不能为空")
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise EngineError("分支数量必须是正整数")
        if len(ids) >= self.cfg.max_pos:
            raise EngineError(f"提示词长度达到 max_pos={self.cfg.max_pos}，无法续写")

        with self._lock:
            need = math.ceil(len(ids) / self.cache.page_size)
            if need > self.cache.free_pages:
                raise CacheFullError(need, self.cache.free_pages)

            logits, kv = self.model.prefill(ids)
            base_table = self.cache.allocate_prefill(kv)

            created: list[dict] = []
            for i in range(count):
                bid = self._next_id
                self._next_id += 1
                table = base_table if i == 0 else self.cache.fork(base_table)
                b = Branch(
                    branch_id=bid,
                    prompt=list(ids),
                    tokens=list(ids),
                    page_table=table,
                    length=len(ids),
                    last_logits=logits[-1].copy(),
                )
                self._branches[bid] = b
                created.append(self._branch_view(b))
            return created

    # ------------------------------------------------------------------ #
    # 追加续写
    #
    # 提交阶段（持锁、只做轻量操作）：
    #   校验 -> 整批容量预检 + 物理帧预留（含 COW）-> 登记后台任务；
    # 计算阶段（锁外）：
    #   基于提交时刻的 KV 快照逐 token 增量解码；
    # 提交阶段（再次持锁）：
    #   任务未中止才写入预留页并更新序列/预测/记录，否则取消预留、丢弃结果。
    # ------------------------------------------------------------------ #
    def append_tokens(self, branch_id: int, new_ids) -> dict:
        ids = self._validate_ids(new_ids, "tokens")
        with self._lock:
            b = self._branches.get(branch_id)
            if b is None:
                raise BranchNotFound(f"分支 {branch_id} 不存在")
            if b.running:
                raise BranchBusy(
                    f"分支 {branch_id} 已有一次续写正在进行，请等待其完成后再追加")
            if not ids:
                b.last_refused = None
                return self._branch_view(b)
            if b.length + len(ids) > self.cfg.max_pos:
                raise EngineError(
                    f"追加后长度 {b.length + len(ids)} 超过 max_pos={self.cfg.max_pos}")

            # 容量预检 + 预留：按提交时刻的空闲页与共享情况整批判断，
            # 不够则整次拒绝，不改动任何状态、本次追加不占页。
            if not self.cache.can_append(b.page_table, len(ids)):
                need, _ = self.cache._append_requirements(b.page_table, len(ids))
                b.last_refused = (
                    f"页数不足：本次追加需要 {need} 个空闲页，"
                    f"当前仅剩 {self.cache.free_pages} 个")
                raise CacheFullError(need, self.cache.free_pages)
            plan = self.cache.reserve_append(b.page_table, len(ids))

            job_id = self._next_job_id
            self._next_job_id += 1
            job = _AppendJob(
                job_id=job_id,
                branch_id=branch_id,
                token_ids=list(ids),
                plan=plan,
                done=threading.Event(),
            )
            self._jobs[job_id] = job
            b.running = True
            b.pending = {
                "job_id": job_id,
                "appended": list(ids),
                "n_tokens": len(ids),
                "reserved_pages": len(plan.new_frames),
            }
            # 提交时刻的快照：后台线程不持锁，只能依赖不可变的快照数据；
            # 只读已提交 KV，排除本分支刚预留、尚未写入的空槽位
            start_length = b.length
            past_kv = self.cache.gather_committed(b.page_table)

        worker = threading.Thread(
            target=self._run_append,
            args=(job, start_length, past_kv),
            name=f"append-b{branch_id}-j{job_id}",
            daemon=True,
        )
        worker.start()

        # 等待期间不持锁：状态查询、分支关闭等请求可以立即获得锁
        job.done.wait()
        if job.error is not None:
            raise job.error
        if job.aborted:
            raise AppendAborted(
                f"分支 {branch_id} 已在本次续写完成前关闭，"
                f"追加 {len(ids)} 个 token 的操作未完成，结果已丢弃")
        return job.result_view

    def _run_append(self, job: _AppendJob, start_length: int, past_kv) -> None:
        """锁外执行增量解码，结束后在锁内提交或中止。"""
        try:
            staged: list[tuple[int, np.ndarray, list]] = []
            local_kv = past_kv
            for tid in job.token_ids:
                if self.decode_gate is not None:
                    self.decode_gate("before", job, len(staged))
                position = start_length + len(staged)
                logits, new_kv = self.model.decode_step(tid, position, local_kv)
                # 把本 token 的 KV 拼到工作副本上，供后续 token 注意力使用
                local_kv = [
                    (np.concatenate([k, nk[None]], axis=0),
                     np.concatenate([v, nv[None]], axis=0))
                    for (k, v), (nk, nv) in zip(local_kv, new_kv)
                ]
                staged.append((tid, logits, new_kv))
                if self.decode_gate is not None:
                    self.decode_gate("after", job, len(staged))

            kv_arrays = [
                (np.stack([s[2][layer][0] for s in staged], axis=0),
                 np.stack([s[2][layer][1] for s in staged], axis=0))
                for layer in range(self.cfg.n_layers)
            ]

            with self._lock:
                b = self._branches.get(job.branch_id)
                # 分支可能已被关闭：晚到的结果不能写回。
                # 预留页已在 close_branch/reset 的 release(plan=...) 中处理，
                # 这里什么都不做即可。
                if b is None or not b.running or b.pending is None \
                        or b.pending.get("job_id") != job.job_id:
                    job.aborted = True
                else:
                    self.cache.commit_append(job.plan, kv_arrays)
                    b.tokens.extend(job.token_ids)
                    b.length += len(job.token_ids)
                    b.append_count += 1
                    b.last_logits = staged[-1][1].copy()
                    b.last_refused = None
                    b.history.append({
                        "seq": b.append_count,
                        "appended": list(job.token_ids),
                        "next_token_id": int(np.argmax(b.last_logits)),
                    })
                    b.running = False
                    b.pending = None
                    job.result_view = self._branch_view(b)
        except BaseException as exc:  # 计算异常也要释放预留并唤醒等待者
            with self._lock:
                job.error = exc
                b = self._branches.get(job.branch_id)
                if b is not None and b.pending is not None \
                        and b.pending.get("job_id") == job.job_id:
                    # 分支仍在：回滚预留并恢复可追加状态
                    self.cache.cancel_reservation(job.plan)
                    b.running = False
                    b.pending = None
        finally:
            with self._lock:
                self._jobs.pop(job.job_id, None)
            job.done.set()

    # ------------------------------------------------------------------ #
    # 关闭/重置：只回收无人再用的页；在途追加立即标记中止
    # ------------------------------------------------------------------ #
    def close_branch(self, branch_id: int) -> dict:
        with self._lock:
            b = self._branches.pop(branch_id, None)
            if b is None:
                raise BranchNotFound(f"分支 {branch_id} 不存在")
            # 标记在途任务中止：后台线程完成后只会丢弃结果，不再写回
            plan = None
            if b.running and b.pending is not None:
                job = self._jobs.get(b.pending["job_id"])
                if job is not None:
                    job.aborted = True
                    plan = job.plan
            before = self.cache.used_pages
            # release 页表（含提交时已预留的 COW/新帧与槽位），
            # 引用归零的帧立即回池，立即可被其他分支追加使用
            self.cache.release(b.page_table, plan)
            return {
                "closed_branch": branch_id,
                "reclaimed_pages": before - self.cache.used_pages,
                "used_pages": self.cache.used_pages,
                "aborted_append": bool(b.running),
            }

    def reset(self) -> dict:
        with self._lock:
            n = len(self._branches)
            for job in self._jobs.values():
                job.aborted = True
            for b in self._branches.values():
                plan = None
                if b.running and b.pending is not None:
                    job = self._jobs.get(b.pending["job_id"])
                    if job is not None:
                        plan = job.plan
                self.cache.release(b.page_table, plan)
            self._branches.clear()
            self._next_id = 1
            return {"closed_branches": n, "used_pages": self.cache.used_pages}

    # ------------------------------------------------------------------ #
    # 等价性校验：增量结果必须与从头推理一致
    # ------------------------------------------------------------------ #
    def verify_branch(self, branch_id: int, atol: float = 1e-5) -> dict:
        with self._lock:
            b = self._branches.get(branch_id)
            if b is None:
                raise BranchNotFound(f"分支 {branch_id} 不存在")
            if b.running:
                raise BranchBusy(
                    f"分支 {branch_id} 正在续写中，请在本次追加完成后再校验")
            full = self.model.forward_full(b.tokens)
            ref = full[-1]
            max_diff = float(np.max(np.abs(ref - b.last_logits)))
            return {
                "branch_id": branch_id,
                "length": b.length,
                "max_abs_diff": max_diff,
                "atol": atol,
                "consistent": bool(max_diff <= atol),
                "full_next_token_id": int(np.argmax(ref)),
                "incremental_next_token_id": int(np.argmax(b.last_logits)),
            }

    # ------------------------------------------------------------------ #
    # 总览快照（持锁时间极短，长解码期间也能即时返回）
    # ------------------------------------------------------------------ #
    def snapshot(self) -> dict:
        with self._lock:
            return {
                "config": {
                    "vocab_size": self.cfg.vocab_size,
                    "dim": self.cfg.dim,
                    "n_layers": self.cfg.n_layers,
                    "n_heads": self.cfg.n_heads,
                    "head_dim": self.cfg.head_dim,
                    "max_pos": self.cfg.max_pos,
                    "seed": self.cfg.seed,
                    "page_size": self.cache.page_size,
                    "max_pages": self.cache.max_pages,
                },
                "cache": {
                    "max_pages": self.cache.max_pages,
                    "used_pages": self.cache.used_pages,
                    "free_pages": self.cache.free_pages,
                    "page_size": self.cache.page_size,
                    "frames": self.cache.frame_snapshot(),
                },
                "branches": [self._branch_view(b)
                             for b in sorted(self._branches.values(),
                                             key=lambda x: x.branch_id)],
            }
