"""预留/提交/取消三阶段的缓存级单元测试。"""

import numpy as np
import pytest

from app.paged_cache import AppendPlan, CacheFullError, PagedKVCache


def make_cache(max_pages=10, page_size=4, n_layers=2, n_heads=2, head_dim=6):
    return PagedKVCache(n_layers, n_heads, head_dim, page_size, max_pages)


def make_kv(t, cache, fill_value=1.0):
    shape = (t, cache.n_heads, cache.head_dim)
    return [(np.full(shape, fill_value, np.float32),
             np.full(shape, fill_value, np.float32))
            for _ in range(cache.n_layers)]


def test_reserve_does_not_expose_uncommitted_slots_to_gather():
    cache = make_cache()
    table = cache.allocate_prefill(make_kv(5, cache))  # 末帧 fill=1
    plan = cache.reserve_append(table, 3)               # 末帧再预留 3 槽
    # fill 仍是已提交的 1，gather 读不到预留空槽
    assert cache.fill[table[-1]] == 1
    assert cache.reserved_slots[table[-1]] == 3
    assert cache.gather_committed(table)[0][0].shape[0] == 5

    cache.commit_append(plan, make_kv(3, cache, fill_value=9.0))
    assert cache.fill[table[-1]] == 4
    assert cache.reserved_slots[table[-1]] == 0
    k = cache.gather_committed(table)[0][0]
    assert k.shape[0] == 8
    np.testing.assert_array_equal(k[5:, 0, 0], np.full(3, 9.0))


def test_reserve_full_failure_changes_nothing():
    cache = make_cache(max_pages=3)
    table = cache.allocate_prefill(make_kv(5, cache))  # 2 帧，剩 1
    before_free = cache.free_pages
    before_table = list(table)
    before_reserved = cache.reserved_slots.copy()
    with pytest.raises(CacheFullError):
        cache.reserve_append(table, 20)  # 远超剩余容量
    assert cache.free_pages == before_free
    assert table == before_table
    np.testing.assert_array_equal(cache.reserved_slots, before_reserved)


def test_cancel_returns_new_frames_and_clears_reserved_slots():
    cache = make_cache(max_pages=4)
    table = cache.allocate_prefill(make_kv(5, cache))  # 2 帧
    last_before = table[-1]
    plan = cache.reserve_append(table, 6)  # 末帧 3 槽 + 新帧 3 槽，无 COW
    assert cache.used_pages == 3
    cache.cancel_reservation(plan)
    # 新帧回池，原末帧保留、预留清零、已提交填充度不变
    assert cache.used_pages == 2
    assert cache.reserved_slots.sum() == 0
    assert cache.fill[last_before] == 1
    assert cache.gather_committed(table)[0][0].shape[0] == 5


def test_release_with_plan_clears_reservation_on_shared_surviving_frame():
    # 两分支共享末帧；A 在自己的私有帧上预留后被关闭，
    # 共享前缀帧继续存活且不能残留 A 的预留计数。
    cache = make_cache(max_pages=6)
    base = cache.allocate_prefill(make_kv(5, cache))
    t_a = cache.fork(base)
    t_b = cache.fork(base)

    # A 追加触发 COW，并在新私有帧 + 可能的新帧上预留
    plan_a = cache.reserve_append(t_a, 4)
    cache.release(t_a, plan_a)

    # B 的页表完好，所有存活帧预留计数为零
    for fid in t_b:
        assert cache.reserved_slots[fid] == 0
    assert cache.gather_committed(t_b)[0][0].shape[0] == 5
    # 回池的帧可被立即重新分配
    table2 = cache.allocate_prefill(make_kv(4, cache))
    assert all(cache.reserved_slots[f] == 0 for f in table2)


def test_reserve_then_commit_is_equivalent_to_direct_append():
    c1 = make_cache()
    c2 = make_cache()
    kv5 = make_kv(5, c1)
    t1 = c1.allocate_prefill([(k.copy(), v.copy()) for k, v in kv5])
    t2 = c2.allocate_prefill(kv5)

    extra = make_kv(6, c1, fill_value=3.0)
    plan = c1.reserve_append(t1, 6)
    c1.commit_append(plan, extra)
    c2.append(t2, [(k.copy(), v.copy()) for k, v in extra])

    assert t1 == t2
    np.testing.assert_array_equal(c1.fill, c2.fill)
    np.testing.assert_array_equal(c1.refs, c2.refs)
    np.testing.assert_array_equal(
        c1.gather_committed(t1)[0][0], c2.gather_committed(t2)[0][0])


def test_reserved_slots_count_toward_capacity_for_private_frame():
    # 独占末帧 fill=1，先预留 2 槽（reserved=2），再追加时剩余空间只按
    # fill 计算为 3 槽；新的追加需求必须考虑帧内真实剩余
    cache = make_cache(max_pages=3, page_size=4)
    table = cache.allocate_prefill(make_kv(1, cache))  # 1 帧 fill=1
    plan = cache.reserve_append(table, 2)               # 同帧预留 2 槽
    assert cache.reserved_slots[table[-1]] == 2
    # 同分支在途期间引擎层会拒绝二次追加；缓存层面新预留仍按物理空间判断：
    # 帧内只剩 1 槽，追加 5 个需要 2 个新帧，而池里只剩 2 帧 -> 恰好可行
    plan2 = cache.reserve_append(table, 5)
    assert len(plan2.slots) == 5
    cache.cancel_reservation(plan2)
    cache.cancel_reservation(plan)
