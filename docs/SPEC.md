# 海上钻井平台防喷器规程对话检索系统规格契约 (`SPEC.md`)

## 1. 模块输入输出数据结构契约

### 1.1 `bop_dialog_lexer`
- **输入**：`turns: Sequence[DialogTurnInput | dict | str]`，每轮包含 `turn_index: int`、`speaker: str`、`text: str`。
- **清洗规则**：剔除 `\ufeff` 与所有 Unicode 类别 `Cf` 零宽字符，将 `\u3000` 及兼容字符按 NFKC 归一并转小写；保留组合音标与基字符成簇对齐。
- **输出**：`LexedDialogResult`，其中每个 `TokenSpan` 保证：
  - `raw_text[char_start:char_end] == raw_slice`
  - `raw_text.encode("utf-8")[byte_start:byte_end].decode("utf-8") == raw_slice`

### 1.2 `wellctrl_acl_pruner`
- **角色枚举**：`iwcf_l1_supervisor`（rank=4, max_psi=15000）、`l2_driller`（rank=3, max_psi=10000）、`rov_operator`（rank=2, max_psi=10000）、`deck_trainee`（rank=1, max_psi=500）。
- **仲裁规则**：所有匹配规则按 `(-priority, -deny_weight, rule_id)` 排序，其中 `deny` 权重为 `1`、`allow` 权重为 `0`；输出与输入规则列表顺序无关。
- **缓存键**：`(config_hash, role_code, cert_valid, cert_revoked, corpus_fingerprint)`。

### 1.3 `ram_rev_resolver`
- **图模型**：条文节点 `clause_id`，有向边来自 `supersedes` 与 `depends_on`。
- **环检测**：采用迭代三色 DFS 提前拒绝任何自环或有向环，抛出 `RevisionCycleError(cycle_path)`。
- **时间窗口**：所有时间戳必须含时区偏移并归一至 UTC；有效判断采用严格半开区间：
  `effective_start_utc <= as_of_utc < effective_end_utc`（`effective_end_utc is None` 时右侧无界）。
- **重叠检测**：同 `family_id` 在同一查询时刻命中多个未作废条文时标记 `OVERLAPPING_EFFECTIVE_WINDOW`。

### 1.4 `choke_clause_fuser`
- **BM25 参数**：`k1 = 1.5`，`b = 0.75`，`IDF(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))`。
- **向量分支**：64 维（`vector_dim = 64`）带符号 `blake2b` 特征哈希 + `L2` 归一化，得分采用向量余弦相似度。
- **RRF 融合公式**：
  `RRF(d) = w_bm25 / (k + rank_bm25(d)) + w_vec / (k + rank_vec(d))`，默认 `k = 60`。
- **批不变性容限**：混长短带 `<PAD>` 批处理单条输出与 `retrieve_single` 相比，浮点绝对误差 `< 1e-12`。

### 1.5 `pressure_ground_check`
- **平移 Softmax 与温度校准**：
  对输入 `logits` 与温度 `T > 0`，设 `m = max_i(z_i / T)`：
  `p_i = exp(z_i / T - m) / sum_j exp(z_j / T - m)`
- **自由能（Free Energy）**：
  `E(z) = -T * (m + ln(sum_j exp(z_j / T - m)))`
- **分号片段与顺序保真**：条文正文按 `[。！？\n;；]` 切分为有序片段，**全部片段（含分号后的稳压与前置确认）逐片保留且顺序与原文一致**；每个片段生成一条可追溯核对行，并在 `evidence_fragments` 中暴露逐字 `excerpt`、`clause_id`、`fragment_index` 与带量纲测量项。
- **带量纲测量核验（压力/时长错配拦截）**：测量项抽取为 `(value, unit, kind, stage)`，其中 `kind ∈ {pressure, duration, ratio, dimensionless}`，`stage ∈ {low_pressure, high_pressure, ""}`。句子中的每个测量项必须在召回引文中以相同 `value + unit`（带阶段时还需满足阶段不冲突）出现，否则置 `numeric_match=False`、`reason_code=PRESSURE_DURATION_MISMATCH` 并整体拒答；裸数字回退校验失败仍记 `NUMERIC_CLAIM_MISMATCH`。仅靠裸数字在他处巧合出现不得放行。
- **部分步骤覆盖的系统决策**：当全部核对行均通过逐句核验，但请求要求的条文集合未被证据完全覆盖（`required_clause_ids` 存在缺失或 `coverage_ratio < partial_coverage_hold_threshold`）时，系统返回 `refused=True`、`refusal_reason=PARTIAL_STEP_COVERAGE_HELD`、`hold_status=HELD`，绝不把部分步骤单当作整套规程发出；全覆盖短条款查询保持 `hold_status=ISSUED` 正常发出。
- **拒答条件**：满足以下任一条件即置 `refused = True`：
  1. `acl_denied == True`（reason: `ACL_*`）
  2. `len(cited_clauses) == 0`（reason: `NO_ACTIVE_CLAUSES`）
  3. `E(z) > ood_energy_threshold` 或 `max(p) < min_confidence` 或图文/词法弱信号（reason: `LOW_EVIDENCE_OOD`）
  4. 核对单任意句未命中合法引用或包含未在引文中出现的数值/量纲/阶段（reason: `UNGROUNDED_CLAIM`）
  5. 证据仅覆盖请求所需部分条文（reason: `PARTIAL_STEP_COVERAGE_HELD`，`hold_status=HELD`）

### 1.5a `choke_clause_fuser` 有界内存约束
- **有界哈希词表**：词频（TF）与文档频率（DF）落在固定长度 `hashed_vocab_size`（默认 4096）的整数数组上，经 `blake2b` 哈希分桶；长条款按非空白跨度**流式**喂入，不构造整段规范化副本、不保留 token 字符串列表。因此条文文本长度翻倍时，语料准备阶段峰值内存不得翻倍（强亚线性增长）。
- 对外检索结果（RRF 排序、批不变性、尺度不变性）与改造前保持一致。

### 1.6 `offshore_edition_vault` 与 `rig_cite_ledger`
- **乐观锁约束**：写事务采用 SQLite `BEGIN IMMEDIATE`，若 `expected_version != current_version` 则抛出 `StaleEditionError`（HTTP `409`）。
- **哈希链公式**：
  `entry_hash = SHA256(canonical_json({seq_no, entry_id, created_at_utc, config_hash, verdict_type, role_code, prev_hash, payload}))`
- **原子导出**：写入同目录临时文件 -> `flush()` + `os.fsync()` -> `os.replace()`。
- **请求幂等（同单重试不新增核验结论）**：`rag_idempotent_requests` 表以 `request_id` 为主键。`append_entry_idempotent` 在单个 `BEGIN IMMEDIATE` 事务内先查重再写哈希链；相同 `request_id` 的并发/重复重试回放原始台账条目与完整响应（`replayed=True`，不新增 `seq_no`、不新增核验结论）。同一 `request_id` 绑定不同 `verdict_type` 抛 `IdempotencyConflictError`（HTTP `409`，错误码 `IDEMPOTENCY_KEY_CONFLICT`）。

### 1.7 `offshore_rag_eval`
- **三桶划分**：
  - `NO_RELEVANT_GROUND_TRUTH`：`len(relevant_clause_ids) == 0`
  - `ACL_EMPTY_POOL`：`len(relevant_clause_ids) > 0` 且 `permitted_pool_size == 0`
  - `NORMAL_EVALUATED`：`len(relevant_clause_ids) > 0` 且 `permitted_pool_size > 0`
- **指标计算**：`mean_recall_at_k` 与 `mean_mrr` 仅在 `NORMAL_EVALUATED` 桶非空时计算均值，否则返回 `None` 并标注 `status`。

## 2. 退化与异常错误码表

| 错误码 | 触发模块 | HTTP 状态 | 说明 |
|---|---|---:|---|
| `INVALID_TEXT_TYPE` / `ONLY_CONTROL_CHARS` | `bop_dialog_lexer` | 400 | 非法输入类型或仅含零宽控制字符 |
| `UNKNOWN_ROLE` / `ACL_CERT_EXPIRED` | `wellctrl_acl_pruner` | 400 / 200拒答 | 未识别岗位或证书过期拦截 |
| `REVISION_GRAPH_CYCLE` | `ram_rev_resolver` | 400 | 修订链存在循环依赖 |
| `INVALID_HALF_OPEN_WINDOW` | `ram_rev_resolver` | 400 | 生效结束时间早于或等于开始时间 |
| `NON_FINITE_LOGITS` | `pressure_ground_check` | 400 | Logits 含 `NaN` 或 `Inf` |
| `PRESSURE_DURATION_MISMATCH` | `pressure_ground_check` | 200拒答 | 压力/稳压时长量纲或阶段与引文错配，整张单拦下 |
| `PARTIAL_STEP_COVERAGE_HELD` | `pressure_ground_check` | 200拒答 | 证据仅覆盖请求所需部分条文，整单暂缓（`hold_status=HELD`） |
| `IDEMPOTENCY_KEY_CONFLICT` | `rig_cite_ledger` | 409 | 同一 `request_id` 被重绑到不同核验结论 |
| `STALE_VERSION_CONFLICT` | `offshore_edition_vault` | 409 | 并发发版/作废提交版本号陈旧 |
| `CORRUPT_HASH_CHAIN` | `rig_cite_ledger` | 400 | 台账链被篡改，拒绝导出 |
| `MALFORMED_JSON` / `UNKNOWN_ROUTE` | `server` | 400 | 非法 JSON 或未知接口路径 |
