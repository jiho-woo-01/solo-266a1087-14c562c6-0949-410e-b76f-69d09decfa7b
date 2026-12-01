# 微型因果模型 · 分页 KV 缓存多分支推理演示

用 **Flask + NumPy** 实现的本地推理页：内置一个固定权重的微型因果注意力模型，
在同一提示词上一次创建多个续写分支，通过**定长页（paged）KV 缓存**在分支间共享前缀，
并实时展示每个分支的序列、下一 token 预测与**实际占用的物理缓存总页数**。

## 需求对照

| 需求 | 实现 |
| --- | --- |
| Flask + NumPy 本地推理页，内置固定权重微型因果注意力模型 | `app/model.py`（2 层 Pre-LN 多头因果 Transformer，权重由固定种子生成且不更新）、`app/web.py` |
| docker compose 启动 | `docker-compose.yml` + `Dockerfile` |
| 输入提示词 token ID，一次创建多个分支 | `POST /api/branches`，页面对应“创建分支”表单 |
| 每支可追加一串 token | `POST /api/branches/<id>/append` |
| 查看各支序列、下一 token 预测、实际缓存总页数 | 页面分支卡片 + 物理帧面板；`GET /api/state` |
| KV 缓存定长页，分支共用初始前缀 | `app/paged_cache.py`：页表 + 物理帧引用计数，fork 只复制页表 |
| 未填满的末页也只存一份 | 末帧同样带引用计数共享，直到某分支写入才写时复制（COW） |
| 追加时复用已有缓存，且与从头推理一致 | 引擎增量解码；`POST /api/branches/<id>/verify` 与 `model.forward_full` 对比（测试保证误差 ≤ 1e-5） |
| 页数上限可配 | 环境变量 `CACHE_MAX_PAGES` / `CACHE_PAGE_SIZE` |
| 放不下整次追加则提示页数不足，分支进度照旧 | 追加在提交时刻整批容量预检（含 COW 帧），不足返回 HTTP 409，任何状态不修改、本次追加不占页 |
| 关闭分支只回收无人再用的页 | 引用计数归零才回收到空闲池，立即可被其他分支追加复用 |
| 长续写期间页面可刷新状态、可关闭分支 | 解码计算在锁外后台线程进行，锁内只做 O(页数) 的轻量状态变更；`GET /api/state` 与 `DELETE` 不被解码阻塞，页面在续写中自动轮询 |
| 关闭正在续写的分支 | 该次追加立即标记中止并对调用方提示“未完成”（HTTP 409 `append_aborted`）；无人引用的 KV 页立即归还，晚到的解码结果只丢弃、不写回已回收页 |
| 整次追加按提交时刻的空闲页/共享情况判定 | 提交即预留物理帧（含 COW），预留槽位与已提交填充度分开计数；拒绝不占页，序列、预测与追加记录保持不变 |

## 目录结构

```
app/
  model.py        # 固定权重微型因果 LM（prefill / decode_step / forward_full）
  paged_cache.py  # 定长页 KV 缓存：帧池、页表、引用计数、COW
  engine.py       # 多分支推理引擎、容量预检、等价性校验、线程锁
  config.py       # 环境变量配置
  web.py          # Flask 路由与错误映射
  wsgi.py         # gunicorn / 开发服务器入口
  templates/ static/  # 单页前端（原生 JS）
tests/            # pytest：模型等价性、分页缓存、引擎、API、需求端到端
Dockerfile, docker-compose.yml, requirements.txt
```

## 启动方式

### docker compose（推荐）

```bash
docker compose up --build
# 打开 http://localhost:8000
```

### 本地直接运行

```bash
python3 -m virtualenv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/gunicorn --bind 0.0.0.0:8000 --workers 1 --threads 4 app.wsgi:app
# 或开发模式：.venv/bin/python -m app.wsgi
```

> gunicorn 必须保持单 worker（多线程即可）：分页缓存是进程内状态，
> 多 worker 会各自持有独立缓存。

## 可配置环境变量

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `CACHE_PAGE_SIZE` | 4 | 每个物理页可容纳的 token KV 槽位数 |
| `CACHE_MAX_PAGES` | 16 | 物理页总数上限（超出即触发页数不足） |
| `MODEL_VOCAB_SIZE` | 64 | 词表大小，合法 token ID 范围 `[0, vocab-1]` |
| `MODEL_DIM` / `MODEL_N_LAYERS` / `MODEL_N_HEADS` / `MODEL_MLP_HIDDEN` | 32/2/2/64 | 模型结构 |
| `MODEL_MAX_POS` | 128 | 最大序列长度 |
| `MODEL_SEED` | 1234 | 固定权重随机种子（同种子权重逐位一致） |

## HTTP API 摘要

```bash
# 一次创建 3 个共享前缀的分支
curl -X POST localhost:8000/api/branches \
  -H 'Content-Type: application/json' \
  -d '{"prompt_ids": [1,2,3,4,5], "count": 3}'

# 向分支 1 追加一串 token
curl -X POST localhost:8000/api/branches/1/append \
  -H 'Content-Type: application/json' -d '{"token_ids": [6,7,8]}'

# 校验增量缓存推理与从头推理是否一致
curl -X POST localhost:8000/api/branches/1/verify

# 关闭分支（仅回收引用计数归零的页）
curl -X DELETE localhost:8000/api/branches/1

# 全量状态：模型配置、物理帧占用（含引用数/填充度）、各分支页表与预测
curl localhost:8000/api/state
```

错误约定：参数非法返回 `400`；分支不存在返回 `404`；
缓存页数不足以容纳**整次**追加时返回 `409`（`error=insufficient_pages`），
响应体包含 `required`（本次需要的空闲页数）与 `available`（当前空闲页数），
分支进度保持不变。另有两类 `409`：

* `error=append_in_progress`：同一分支已有一次续写正在进行（一个分支同一时刻
  只允许一次在途追加）；
* `error=append_aborted`：本次追加在解码完成前分支被关闭，消息中带“未完成”，
  晚到结果不会写回。

## 并发与生命周期语义

一次追加被拆成三个阶段，使耗时的 NumPy 解码不再阻塞其他请求：

1. **提交（持锁，轻量）**：校验参数 → 按提交时刻的空闲页与共享情况做整批容量
   预检 → `reserve_append` 预留物理帧（含 COW）并登记后台任务。容量不足则整批
   拒绝，不占任何页，序列/预测/追加记录照旧。
2. **解码（锁外，后台线程）**：基于提交时刻的 KV 快照逐 token 增量解码。
   此时 `GET /api/state`、`DELETE /api/branches/<id>`、其他分支的追加都能立即
   获得锁；页面分支卡片显示“续写中…”并每秒自动轮询，物理帧面板可看到已预留页。
3. **收束（再次持锁，轻量）**：
   * 任务未中止 → `commit_append` 把 KV 写入预留槽位，更新序列、预测与记录，
     结果与从头推理一致；
   * 分支已被关闭 → 任务保持中止状态，结果直接丢弃。关闭时 `release(plan=...)`
     已把无人引用的帧（含 COW 复制帧与新帧）立即归还空闲池，这些页在原解码
     线程结束前就可以被新分支/新追加使用。

预留槽位（`reserved_slots`）与已提交填充度（`fill`）分开计数：在途追加只推进
预留计数，因此其他读者通过 `gather_committed` 永远看不到未写入的空槽位。

## 分页缓存语义

- 物理内存预分配为 `max_pages` 个定长帧，每帧按层保存 K/V：
  形状 `(max_pages, n_layers, page_size, n_heads, head_dim)`。
- 每个分支持有页表（逻辑页 → 物理帧 id）。同提示词只 prefill 一次，
  其余分支 `fork` 页表，物理帧引用计数加一，**包括未填满的末页**。
- 向共享的**未满末帧**追加时触发 COW：复制出私有帧再写入，其他分支不受影响；
  已填满的帧不可变，追加只会分配新帧，无需复制。
- 整次追加先做容量预检并预留（`reserve_append`，COW 帧 + 新帧数一起算），
  放不下则整次拒绝，不会出现写一半的中间状态；预留槽位与已提交填充度分开
  计数，解码完成后 `commit_append` 才写入 KV。
- 关闭分支时逐帧递减引用计数（同时清理该分支的在途预留），只有归零的帧回到
  空闲池；空闲池中的帧会被后续追加重新分配——即使原来的解码线程仍在运行。

## 测试

```bash
.venv/bin/pip install pytest
.venv/bin/python -m pytest -q
```

关键断言：

1. 逐位置增量解码 logits 与完整序列从头推理一致（`atol=1e-5`）；
2. 4 个分支共享 6-token 前缀时物理上只占 `ceil(6/4)=2` 帧，末页仅一份；
3. COW 后两支末帧分离、首帧仍共享，且双方都与从头推理一致；
4. 页数不足时抛 `CacheFullError`（API 409），页表、填充度、序列长度均不变，
   也不残留任何预留槽位；
5. 关闭分支只回收无引用帧，回收后的帧可立即被其他分支追加复用；
6. 长续写进行中 `snapshot()`/关闭其他分支即时返回，不被解码阻塞；
7. 关闭正在续写的分支：追加收到 `AppendAborted`（API 409，提示“未完成”），
   页面页立即归还并可复用，晚到结果不写回、不污染新分支数据
   （见 `tests/test_concurrency.py`、`tests/test_reserve.py`）。
