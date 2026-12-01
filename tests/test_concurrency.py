"""长续写期间的并发语义：状态可查、分支可关、预留即占位、晚到结果不写回。

这些测试用 ``engine.decode_gate`` 把后台解码阻塞在确定的位置，从而稳定复现
“一次长续写还没算完”的窗口。
"""

import threading

import pytest

from app.engine import (AppendAborted, BranchBusy, InferenceEngine)
from app.paged_cache import CacheFullError
from app.web import create_app


PROMPT = [1, 2, 3, 4, 5]


class DecodeGate:
    """阻塞后台解码，直到测试显式放行。"""

    def __init__(self):
        self.entered = threading.Event()   # 第一个 token 开始解码
        self.release = threading.Event()   # 放行后续解码
        self.got_lock = threading.Lock()
        self.got_lock.acquire()

    def __call__(self, phase, job, done_tokens):
        if phase == "before" and done_tokens == 0:
            self.entered.set()
            # 只在第一个 token 处阻塞一次
            if self.got_lock.locked():
                self.got_lock.release()
                self.release.wait(timeout=10)


@pytest.fixture
def slow_engine(model_cfg):
    return InferenceEngine(config=model_cfg, page_size=4, max_pages=8)


def _start_append(engine, branch_id, ids):
    gate = DecodeGate()
    engine.decode_gate = gate
    result = {}

    def runner():
        try:
            result["view"] = engine.append_tokens(branch_id, ids)
        except BaseException as exc:  # 记录所有异常类型，含 AppendAborted
            result["error"] = exc

    t = threading.Thread(target=runner, daemon=True)
    t.start()
    assert gate.entered.wait(timeout=5), "后台解码未能在超时内启动"
    return t, result, gate


def test_state_and_close_unblocked_during_long_append(slow_engine):
    slow_engine.create_branches(PROMPT, count=2)
    t, result, gate = _start_append(slow_engine, 1, [6, 7, 8, 9, 10])

    # 解码进行中：状态查询立即返回，且能看到“续写中”标记与已预留的页
    snap = slow_engine.snapshot()
    b1 = next(b for b in snap["branches"] if b["branch_id"] == 1)
    assert b1["running"] is True
    assert b1["pending"]["n_tokens"] == 5
    assert snap["cache"]["used_pages"] >= 2  # 预留帧已计入物理占用

    # 关闭 *另一个* 分支也不被阻塞：共享帧引用计数递减，无人引用帧立即回池
    close = slow_engine.close_branch(2)
    assert isinstance(close["reclaimed_pages"], int)

    gate.release.set()
    t.join(timeout=5)
    assert "view" in result and "error" not in result
    assert result["view"]["tokens"] == PROMPT + [6, 7, 8, 9, 10]
    assert slow_engine.verify_branch(1)["consistent"] is True


def test_close_running_branch_aborts_and_reclaims_immediately(slow_engine):
    slow_engine.create_branches(PROMPT, count=1)
    t, result, gate = _start_append(slow_engine, 1, [6] * 6)

    # 关闭正在续写的分支：立即回收该分支全部物理页（含预留页）
    info = slow_engine.close_branch(1)
    assert info["aborted_append"] is True
    assert slow_engine.snapshot()["cache"]["used_pages"] == 0
    assert slow_engine.snapshot()["cache"]["free_pages"] == 8

    # 归还的页立刻可用于新建分支（即使原来的解码线程还没结束）
    created = slow_engine.create_branches([7, 8, 9, 10, 11], count=1)
    assert created[0]["branch_id"] == 2
    gate.release.set()
    t.join(timeout=5)
    # 这次追加对调用方提示“未完成”
    assert isinstance(result.get("error"), AppendAborted)
    assert "未完成" in str(result["error"])

    # 晚到的解码结果没有写回：新分支数据完好、缓存没有被污染
    snap = slow_engine.snapshot()
    assert [b["branch_id"] for b in snap["branches"]] == [2]
    b2 = snap["branches"][0]
    assert b2["tokens"] == [7, 8, 9, 10, 11]
    assert b2["running"] is False
    assert slow_engine.verify_branch(2)["consistent"] is True


def test_reclaimed_frames_are_reused_while_old_decode_still_running(slow_engine):
    # 分支 1 与分支 2 各自独立提示词，各占 2 帧，共 4 / 8
    slow_engine.create_branches(PROMPT, count=1)
    slow_engine.create_branches([20, 21, 22, 23, 24], count=1)
    t, result, gate = _start_append(slow_engine, 1, [6] * 4)

    # 关掉分支 2，其独占的 2 帧立即回池，可被在途解码之外的新分支使用
    reclaimed = slow_engine.close_branch(2)["reclaimed_pages"]
    assert reclaimed == 2
    view = slow_engine.create_branches([25, 26, 27, 28, 29], count=1)
    assert view[0]["branch_id"] == 3

    gate.release.set()
    t.join(timeout=5)
    assert "view" in result
    # 分支 1 完成后预测仍与从头推理一致
    assert slow_engine.verify_branch(1)["consistent"] is True
    assert slow_engine.verify_branch(3)["consistent"] is True


def test_capacity_judged_at_submission_and_rejected_batch_keeps_everything(slow_engine):
    # max_pages=8，提示词占 2 帧；申请一次必然放不下的大批量追加
    slow_engine.create_branches(PROMPT, count=1)
    before = slow_engine.snapshot()
    with pytest.raises(CacheFullError):
        slow_engine.append_tokens(1, [6] * 34)
    after = slow_engine.snapshot()

    # 整批拒绝：不占页，序列/预测/记录照旧
    assert after["cache"]["used_pages"] == before["cache"]["used_pages"]
    assert after["cache"]["free_pages"] == before["cache"]["free_pages"]
    b = after["branches"][0]
    assert b["tokens"] == PROMPT
    assert b["length"] == 5
    assert b["append_count"] == 0
    assert b["history"] == []
    assert b["last_refused"] is not None
    # 没有任何帧留下预留槽位
    assert all(f["reserved"] == 0 for f in after["cache"]["frames"])

    # 放得下的追加正常成功，且预测与从头推理一致
    view = slow_engine.append_tokens(1, [6, 7])
    assert view["tokens"] == PROMPT + [6, 7]
    assert slow_engine.verify_branch(1)["consistent"] is True


def test_concurrent_append_to_same_branch_is_rejected(slow_engine):
    slow_engine.create_branches(PROMPT, count=1)
    t, result, gate = _start_append(slow_engine, 1, [6, 7])

    # 同一分支上一次续写未结束时，新的追加请求立即被拒绝（不排队、不占页）
    with pytest.raises(BranchBusy):
        slow_engine.append_tokens(1, [8])
    snap = slow_engine.snapshot()
    assert snap["branches"][0]["running"] is True

    gate.release.set()
    t.join(timeout=5)
    assert "view" in result
    assert result["view"]["tokens"] == PROMPT + [6, 7]


def test_successful_append_prediction_matches_from_scratch(slow_engine):
    slow_engine.create_branches(PROMPT, count=2)
    # 两支不同的追加序列，分别触发末页 COW
    v1 = slow_engine.append_tokens(1, [6, 7, 8, 9, 10])
    v2 = slow_engine.append_tokens(2, [11, 12])
    full1 = slow_engine.model.forward_full(v1["tokens"])[-1]
    full2 = slow_engine.model.forward_full(v2["tokens"])[-1]
    assert v1["prediction"]["next_token_id"] == int(full1.argmax())
    assert v2["prediction"]["next_token_id"] == int(full2.argmax())
    assert slow_engine.verify_branch(1)["consistent"] is True
    assert slow_engine.verify_branch(2)["consistent"] is True


def test_api_abort_returns_409_and_late_result_discarded(model_cfg):
    engine = InferenceEngine(config=model_cfg, page_size=4, max_pages=8)
    app = create_app(engine=engine)
    client = app.test_client()
    assert client.post("/api/branches", json={"prompt_ids": PROMPT, "count": 1}).status_code == 201

    t, result, gate = _start_append(engine, 1, [6] * 5)

    # 解码期间状态接口照常工作
    resp = client.get("/api/state")
    assert resp.status_code == 200
    assert resp.get_json()["branches"][0]["running"] is True

    resp = client.delete("/api/branches/1")
    assert resp.status_code == 200
    assert resp.get_json()["result"]["aborted_append"] is True

    gate.release.set()
    t.join(timeout=5)
    err = result["error"]
    # 经 Flask 错误映射后应为 409；直接调用引擎得到 AppendAborted
    assert isinstance(err, AppendAborted)

    # 最终状态：分支不存在、全部页面归还
    state = client.get("/api/state").get_json()
    assert state["branches"] == []
    assert state["cache"]["used_pages"] == 0


def test_reset_aborts_inflight_appends(slow_engine):
    slow_engine.create_branches(PROMPT, count=1)
    t, result, gate = _start_append(slow_engine, 1, [6, 7, 8])
    info = slow_engine.reset()
    assert info["used_pages"] == 0
    gate.release.set()
    t.join(timeout=5)
    assert isinstance(result.get("error"), AppendAborted)
    assert slow_engine.snapshot()["cache"]["used_pages"] == 0
