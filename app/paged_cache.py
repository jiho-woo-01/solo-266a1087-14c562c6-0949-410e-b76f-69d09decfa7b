"""定长页分页 KV 缓存。

物理内存被切成固定数量、固定槽位数的 *帧（frame，即物理页）*，由帧池统一管理：

* 每个分支持有一张 *页表*：逻辑页 -> 物理帧 id 的映射；
* 多个分支的页表可指向同一物理帧，帧上带引用计数，实现初始前缀共享；
* 未填满的末页也只有一份物理副本；
* 向共享的未满末页追加时触发 *写时复制（COW）*：先复制出私有帧再写入，
  其他分支看到的旧帧保持不变；
* 整页（已填满）被共享时无需复制——追加只会写入新分配的帧。

为了让一次耗时的追加解码 *在计算期间* 不阻塞状态查询与分支关闭，追加被拆成
三个阶段（均由上层引擎在锁内串行调用）：

1. :meth:`reserve_append`：按提交时刻的空闲页与共享情况做整批容量预检并预留
   物理帧（含 COW），返回 :class:`AppendPlan`。放不下则抛 :class:`CacheFullError`，
   不改动任何状态，本次追加不占页；
2. :meth:`commit_append`：解码完成后把新 token 的 KV 写入预留槽位；
3. :meth:`cancel_reservation`：分支在解码期间被关闭时，归还该次追加新预留的帧
   （COW 复制帧与新帧），让这些页立即可被其他分支使用。

缓存本身不做加锁，由上层引擎串行化访问。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


class CacheFullError(RuntimeError):
    """剩余物理帧不足以容纳本次操作。"""

    def __init__(self, required: int, available: int):
        super().__init__(
            f"缓存页数不足：本次需要 {required} 个空闲页，当前仅剩 {available} 个")
        self.required = required
        self.available = available


@dataclass
class AppendPlan:
    """一次追加在提交时刻确定的物理写入计划。

    slots: 每项 ``(frame_id, 帧内起始槽位)``，与追加的 token 一一对应；
    new_frames: 本次追加新预留的帧（COW 私有帧 + 新分配帧），取消时逐帧归还；
    cow: 是否对共享未满末帧做了写时复制；
    page_table: 预留阶段已就地更新好的页表（COW 会替换末帧）。
    """

    slots: list[tuple[int, int]] = field(default_factory=list)
    new_frames: list[int] = field(default_factory=list)
    cow: bool = False
    page_table: list[int] = field(default_factory=list)

    @property
    def n_tokens(self) -> int:
        return len(self.slots)


class PagedKVCache:
    def __init__(self, n_layers: int, n_heads: int, head_dim: int,
                 page_size: int, max_pages: int):
        if page_size <= 0 or max_pages <= 0:
            raise ValueError("page_size 和 max_pages 必须为正整数")
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.page_size = page_size
        self.max_pages = max_pages

        # 物理帧内按层独立存储，层维度不可省略，否则各层 KV 会互相覆盖
        shape = (max_pages, n_layers, page_size, n_heads, head_dim)
        self.k_store = np.zeros(shape, dtype=np.float32)
        self.v_store = np.zeros(shape, dtype=np.float32)
        # 每帧当前已写入的槽位数（仅对页表末帧可能 < page_size）
        self.fill = np.zeros(max_pages, dtype=np.int64)
        # 每帧已被在途追加预留、但 KV 尚未提交写入的槽位数
        self.reserved_slots = np.zeros(max_pages, dtype=np.int64)
        # 物理帧引用计数：被多少张页表引用
        self.refs = np.zeros(max_pages, dtype=np.int64)
        self._free = list(range(max_pages))
        self._free.reverse()  # pop() 时从 id=0 开始分配，便于观察

    # ------------------------------------------------------------------ #
    # 帧池基础操作
    # ------------------------------------------------------------------ #
    @property
    def used_pages(self) -> int:
        return self.max_pages - len(self._free)

    @property
    def free_pages(self) -> int:
        return len(self._free)

    def _alloc_frame(self) -> int:
        if not self._free:
            raise CacheFullError(1, 0)
        fid = self._free.pop()
        self.fill[fid] = 0
        self.reserved_slots[fid] = 0
        self.refs[fid] = 1
        return fid

    def _release_frame(self, fid: int) -> None:
        self.refs[fid] -= 1
        if self.refs[fid] < 0:
            raise AssertionError(f"帧 {fid} 引用计数变为负数")
        if self.refs[fid] == 0:
            self.fill[fid] = 0
            self.reserved_slots[fid] = 0
            self._free.append(fid)

    # ------------------------------------------------------------------ #
    # 页表操作
    # ------------------------------------------------------------------ #
    def fork(self, page_table):
        """复制页表（共享全部物理帧），新页表的帧引用计数加一。"""
        for fid in page_table:
            self.refs[fid] += 1
        return list(page_table)

    def release(self, page_table, plan: AppendPlan | None = None) -> None:
        """放弃一张页表：只回收引用计数归零（无人再用）的帧。

        若该页表上还有一次未提交的追加预留（``plan``），先逐帧清掉本页表
        预留的槽位计数——即使帧因被其他分支共享而继续存活，也不能带着本页表
        的预留计数。
        """
        reserved_per_frame: dict[int, int] = {}
        if plan is not None:
            for fid, _ in plan.slots:
                reserved_per_frame[fid] = reserved_per_frame.get(fid, 0) + 1
        for fid in page_table:
            count = reserved_per_frame.get(fid, 0)
            if count:
                self.reserved_slots[fid] -= count
                if self.reserved_slots[fid] < 0:
                    raise AssertionError(f"帧 {fid} 预留槽位计数变为负数")
            self._release_frame(fid)

    def allocate_prefill(self, kv_per_layer):
        """为 prefill 产生的 KV 分配帧并拷贝数据。

        kv_per_layer: 每层 (K, V)，形状均为 (T, H, Dh)。
        返回新页表。所有分支的同一段提示词由引擎保证只调用一次、再 fork 共享。
        """
        t = kv_per_layer[0][0].shape[0]
        if t <= 0:
            raise ValueError("prefill KV 为空")
        n_frames = math.ceil(t / self.page_size)
        if n_frames > self.free_pages:
            raise CacheFullError(n_frames, self.free_pages)

        table: list[int] = []
        written = 0
        while written < t:
            fid = self._alloc_frame()
            table.append(fid)
            take = min(self.page_size, t - written)
            sl = slice(written, written + take)
            for layer, (lk, lv) in enumerate(kv_per_layer):
                self.k_store[fid, layer, :take, :, :] = lk[sl]
                self.v_store[fid, layer, :take, :, :] = lv[sl]
            self.fill[fid] = take
            written += take
        return table

    def _append_requirements(self, page_table, n_tokens):
        """计算追加 n 个 token 需要的额外空闲帧数，以及是否触发 COW。

        容量判断基于调用时刻的真实占用：fill 为已提交填充度，reserved_slots
        为其他在途追加已预留的槽位，两者之和才是帧内不可再用的空间。
        """
        if n_tokens == 0:
            return 0, False
        if not page_table:
            return math.ceil(n_tokens / self.page_size), False

        last = page_table[-1]
        last_fill = int(self.fill[last])
        shared = self.refs[last] > 1
        cow = shared and last_fill < self.page_size
        need = 1 if cow else 0

        # COW 后得到 fill=last_fill 的私有末帧；预留槽位只可能存在于私有帧上
        # （共享帧的追加一律先走 COW），因此可用空间按 page_size - last_fill 计算
        room = self.page_size - last_fill
        overflow = max(0, n_tokens - room)
        need += math.ceil(overflow / self.page_size)
        return need, cow

    def can_append(self, page_table, n_tokens: int) -> bool:
        need, _ = self._append_requirements(page_table, n_tokens)
        return need <= self.free_pages

    # ------------------------------------------------------------------ #
    # 追加三阶段：预留 -> 提交 / 取消
    # ------------------------------------------------------------------ #
    def reserve_append(self, page_table, n_tokens: int) -> AppendPlan:
        """按提交时刻的空闲页与共享情况整批预检并预留物理帧。

        成功时页表已就地更新（COW 替换末帧、新帧挂到页表尾部），并返回逐 token
        的写入槽位计划；失败时抛 :class:`CacheFullError`，任何状态都不修改，
        本次追加不占用任何物理页。
        """
        plan = AppendPlan(page_table=page_table)
        if n_tokens == 0:
            return plan
        need, cow = self._append_requirements(page_table, n_tokens)
        if need > self.free_pages:
            raise CacheFullError(need, self.free_pages)
        plan.cow = cow

        if cow:
            old = page_table[-1]
            new = self._alloc_frame()
            old_fill = int(self.fill[old])
            self.k_store[new, :, :old_fill] = self.k_store[old, :, :old_fill]
            self.v_store[new, :, :old_fill] = self.v_store[old, :, :old_fill]
            self.fill[new] = old_fill
            page_table[-1] = new
            self._release_frame(old)  # 旧帧若无其他引用则回收
            plan.new_frames.append(new)
        elif not page_table:
            # 防御性分支：空页表追加时先分配首帧（正常路径由 prefill 保证非空）
            fid = self._alloc_frame()
            page_table.append(fid)
            plan.new_frames.append(fid)

        remaining = n_tokens
        while remaining > 0:
            last = page_table[-1]
            if self.fill[last] + self.reserved_slots[last] == self.page_size:
                last = self._alloc_frame()
                page_table.append(last)
                plan.new_frames.append(last)
            base = int(self.fill[last] + self.reserved_slots[last])
            room = self.page_size - base
            take = min(room, remaining)
            for offset in range(take):
                plan.slots.append((last, base + offset))
            # 预留即占位：只推进 reserved_slots，fill（已提交填充度）保持不变，
            # 这样并发的其他 gather 不会读到尚未写入的槽位；
            # KV 数据在 commit_append 时才写入并把预留转为正式填充。
            self.reserved_slots[last] += take
            remaining -= take
        return plan

    def commit_append(self, plan: AppendPlan, new_kv_per_layer) -> None:
        """把解码得到的新 KV 写入预留计划的槽位。

        new_kv_per_layer: 每层 (K, V)，形状 (n, H, Dh)，顺序与 plan.slots 对应。
        只写数据、不再分配帧——帧与槽位在 reserve_append 时已经确定。
        """
        n = new_kv_per_layer[0][0].shape[0]
        if n != plan.n_tokens:
            raise AssertionError(
                f"提交的 token 数 {n} 与预留计划 {plan.n_tokens} 不一致")
        per_frame: dict[int, int] = {}
        for idx, (fid, slot) in enumerate(plan.slots):
            for layer, (nk, nv) in enumerate(new_kv_per_layer):
                self.k_store[fid, layer, slot] = nk[idx]
                self.v_store[fid, layer, slot] = nv[idx]
            per_frame[fid] = per_frame.get(fid, 0) + 1
        # 预留转为正式填充：fill 推进、预留计数归零
        for fid, committed_here in per_frame.items():
            self.reserved_slots[fid] -= committed_here
            self.fill[fid] += committed_here
            if self.reserved_slots[fid] < 0:
                raise AssertionError(f"帧 {fid} 预留槽位计数变为负数")

    def cancel_reservation(self, plan: AppendPlan) -> None:
        """放弃一次尚未提交的追加预留（页表仍然存活时使用）。

        典型场景：后台解码抛异常需要回滚。分支被关闭的场景由
        :meth:`release` 连同页表一起处理，不应再调用本方法。
        """
        if plan.n_tokens == 0:
            return
        per_frame: dict[int, int] = {}
        for fid, _ in plan.slots:
            per_frame[fid] = per_frame.get(fid, 0) + 1
        for fid, count in per_frame.items():
            self.reserved_slots[fid] -= count
            if self.reserved_slots[fid] < 0:
                raise AssertionError(f"帧 {fid} 预留槽位计数变为负数")
        # 本次追加新预留的帧（COW 复制帧/全新帧）只被这张页表引用，释放回池
        for fid in plan.new_frames:
            if self.refs[fid] > 0:
                self._release_frame(fid)

    def append(self, page_table, new_kv_per_layer):
        """向分支页表追加 n 个新 token 的 KV（原地修改页表）。

        同步便捷路径：等价于 reserve_append + commit_append。
        空间不足时抛 CacheFullError，且不改动任何现有状态（容量先于写入检查）。
        """
        n = new_kv_per_layer[0][0].shape[0]
        if n == 0:
            return page_table
        plan = self.reserve_append(page_table, n)
        self.commit_append(plan, new_kv_per_layer)
        return page_table

    def gather_committed(self, page_table):
        """按页表拼出每层 *已提交* 的 (K, V)，排除在途追加预留的空槽位。

        后台解码线程在提交时刻调用：此时本分支自己的预留槽位 KV 尚未写入，
        必须用 fill（而非 fill+reserved_slots）作为每帧读取长度，避免把
        未初始化的零槽位带进注意力计算。
        """
        k_parts = [[] for _ in range(self.n_layers)]
        v_parts = [[] for _ in range(self.n_layers)]
        for fid in page_table:
            f = int(self.fill[fid])  # 只读已提交部分
            for layer in range(self.n_layers):
                k_parts[layer].append(self.k_store[fid, layer, :f])
                v_parts[layer].append(self.v_store[fid, layer, :f])
        return [
            (np.concatenate(k_parts[layer], axis=0),
             np.concatenate(v_parts[layer], axis=0))
            for layer in range(self.n_layers)
        ]

    def gather(self, page_table):
        """按页表逻辑顺序拼出每层完整的 (K, V)，用于增量注意力计算。

        仅适用于没有在途预留的稳定页表（含预留槽位时请用 gather_committed）。
        """
        return self.gather_committed(page_table)

    # ------------------------------------------------------------------ #
    # 观测
    # ------------------------------------------------------------------ #
    def frame_snapshot(self):
        """返回全部物理帧的占用情况（供页面展示实际缓存页数）。"""
        return [
            {
                "frame": fid,
                "fill": int(self.fill[fid]),
                "reserved": int(self.reserved_slots[fid]),
                "refs": int(self.refs[fid]),
                "in_use": bool(self.refs[fid] > 0),
            }
            for fid in range(self.max_pages)
        ]
