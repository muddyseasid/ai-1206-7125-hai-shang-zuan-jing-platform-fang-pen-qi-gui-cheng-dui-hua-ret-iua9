# 海上钻井平台防喷器规程对话检索系统设计文档

## 1. 项目定位与核心目标
- 应用领域：AI/ML - 搜索与推荐（对话检索与权限受控 RAG）
- 工程定位：面向海油平台井控作业的多轮防喷器（BOP）试压规程对话检索系统，结合持证权限前置裁剪、修订链有向无环图过滤、RRF 异构融合检索、平移 Softmax 拒答校准与 SQLite WAL 事务版本广播机制，生成带逐句引用依据的试压核对单与防篡改台账。
- 目标场景：IWCF 一级监督、二级司钻、水下机器人操作员与甲板见习人员在平台试压或应急关井前查询试压压力、稳压时长与操作授权，同时阻断过期规程和越权细则。

## 2. 系统模块划分与调用入口
| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `bop_dialog_lexer` | 多轮追问清洗与字符/UTF-8字节偏移映射 | `CLI ask` / `POST /api/rag/ask` | `src/offshore_bop_rag/bop_dialog_lexer/` | `tests/test_bop_dialog_lexer.py` |
| `wellctrl_acl_pruner` | 井控持证前置权限裁剪与优先级仲裁 | `POST /api/rag/acl-prune` | `src/offshore_bop_rag/wellctrl_acl_pruner/` | `tests/test_wellctrl_acl_pruner.py` |
| `ram_rev_resolver` | 修订链环检测与 UTC 半开区间版本屏蔽 | `POST /api/rag/ask` | `src/offshore_bop_rag/ram_rev_resolver/` | `tests/test_ram_rev_resolver.py` |
| `choke_clause_fuser` | BM25 + 向量余弦 RRF 融合与批不变检索 | `POST /api/rag/ask` | `src/offshore_bop_rag/choke_clause_fuser/` | `tests/test_choke_clause_fuser.py` |
| `pressure_ground_check` | 逐句引用校验、平移 Softmax 校准与自由能拒答 | `POST /api/rag/ground` | `src/offshore_bop_rag/pressure_ground_check/` | `tests/test_pressure_ground_check.py` |
| `offshore_edition_vault` | SQLite WAL 乐观锁发版作废与缓存失效广播 | `CLI edition` / `POST /api/editions/*` | `src/offshore_bop_rag/offshore_edition_vault/` | `tests/test_offshore_edition_vault.py` |
| `rig_cite_ledger` | SHA-256 哈希链核对台账与原子 JSON 导出 | `GET /api/ledger/chain` | `src/offshore_bop_rag/rig_cite_ledger/` | `tests/test_rig_cite_ledger.py` |
| `offshore_rag_eval` | 离线 Recall@k、MRR 与空集分桶忠实度评估 | `CLI eval` / `POST /api/eval/rag` | `src/offshore_bop_rag/offshore_rag_eval/` | `tests/test_offshore_rag_eval.py` |

## 3. 关键边界条件与防错设计
| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| BOM/零宽符与全半角混排 | 清洗后文本偏移错位，UTF-8 字节边界切错 | 构造字符级来源跨度映射与字节偏移表 | `src/offshore_bop_rag/bop_dialog_lexer/service.py` | `tests/test_bop_dialog_lexer.py::TestBopDialogLexer::test_bom_cf_and_fullwidth_utf8_offsets` |
| 多条 ACL 规则同时命中 | 结果依赖规则排列顺序 | 按 `priority` 降序与 `deny` 优先仲裁 | `src/offshore_bop_rag/wellctrl_acl_pruner/service.py` | `tests/test_wellctrl_acl_pruner.py::TestWellCtrlAclPruner::test_rule_order_invariance` |
| 修订链环依赖与边界时刻 | 递归死循环或区间端点重复命中 | 迭代三色 DFS 消环及 UTC 严格半开窗 `[start, end)` | `src/offshore_bop_rag/ram_rev_resolver/service.py` | `tests/test_ram_rev_resolver.py::TestRamRevResolver::test_cycle_detection_and_half_open_boundary` |
| 异构召回尺度差异与拼批 | BM25 量纲压倒余弦或填充符改变单条得分 | RRF 秩融合与单样本掩码独立打分 | `src/offshore_bop_rag/choke_clause_fuser/service.py` | `tests/test_choke_clause_fuser.py::TestChokeClauseFuser::test_batch_invariance_with_padding` |
| 极端 Logits 与分布外提问 | 指数溢出或高置信编造试压参数 | 移位 Softmax、自由能阈值及逐句数字核验 | `src/offshore_bop_rag/pressure_ground_check/service.py` | `tests/test_pressure_ground_check.py::TestPressureGroundCheck::test_extreme_logits_and_ood_refusal` |
| 分号后稳压/前置确认被截断 | 核对单只取首段，遗漏稳压时长与前置核验步骤 | 按分号/句读切分并保留全部有序片段，逐片生成可追溯核对行 | `src/offshore_bop_rag/pressure_ground_check/service.py` | `tests/test_pressure_ground_check.py::TestPressureGroundCheck::test_synthesized_sentences_keep_post_semicolon_steps_in_order` |
| 压力/时长数字张冠李戴 | 裸数字在他处巧合出现即放行，输出错误试压参数 | `(值,单位,类型,压力阶段)` 带量纲核验，错配一律 `PRESSURE_DURATION_MISMATCH` 拦单 | `src/offshore_bop_rag/pressure_ground_check/service.py` | `tests/test_pressure_ground_check.py::TestPressureGroundCheck::test_pressure_digit_elsewhere_in_clause_still_blocked` |
| 靠前条款只够核对部分步骤 | 整单暂缓拖交接，或部分步骤被误当整套规程 | 系统按条文覆盖率自动决策：未全覆盖即 `PARTIAL_STEP_COVERAGE_HELD` 暂缓，全覆盖短条款照常发出 | `src/offshore_bop_rag/pressure_ground_check/service.py` | `tests/test_pressure_ground_check.py::TestPressureGroundCheck::test_partial_step_coverage_is_held_not_issued_as_full_procedure` |
| 同一张单并发/重复重试 | 重复写入台账、产生第二条核验结论 | `request_id` 幂等键 + `BEGIN IMMEDIATE` 查重，重试回放原结论不新增条目 | `src/offshore_bop_rag/rig_cite_ledger/service.py` | `tests/test_idempotency_partial_memory.py::TestIdempotentRetry::test_concurrent_retries_collapse_to_single_verdict` |
| 长条款压测内存翻倍 | O(n) token 列表/词表随文本长度膨胀 | 固定大小哈希词表 + 非空白跨度流式分词，峰值内存强亚线性 | `src/offshore_bop_rag/choke_clause_fuser/service.py` | `tests/test_idempotency_partial_memory.py::TestLongClauseMemory::test_doubling_clause_length_does_not_double_peak_memory` |
| 并发发版与缓存陈旧复用 | 陈旧请求覆盖新规程或下游沿用旧缓存 | `BEGIN IMMEDIATE` 乐观锁与 `config_hash` 广播失效 | `src/offshore_bop_rag/offshore_edition_vault/service.py` | `tests/test_offshore_edition_vault.py::TestOffshoreEditionVault::test_stale_lock_and_cache_invalidation` |
| 空相关集与无权限空池评测 | 除零崩溃或把权限拦截混作检索失败 | 拆分为常规集、ACL 空池与空相关集三桶指标 | `src/offshore_bop_rag/offshore_rag_eval/service.py` | `tests/test_offshore_rag_eval.py::TestOffshoreRagEval::test_empty_relevant_and_acl_empty_separation` |

## 4. 核心一致性与工程不变式
- **版本单调与传播一致性**：`offshore_edition_vault` 每次通过 `publish_edition` 或 `revoke_edition` 提交变更时，在 SQLite `BEGIN IMMEDIATE` 事务内校验 `expected_version == current_version`，提交后递增版本号、生成确定性 `config_hash`，并立即同步失效 `wellctrl_acl_pruner`、`ram_rev_resolver` 与 `rig_cite_ledger` 三个下游缓存。
- **前序裁剪与零越权引用**：任何对话检索请求必须先经过 `wellctrl_acl_pruner` 裁剪语料与设备权限域，再进入修订版本解析与 RRF 检索，确保受限或过期条文绝不进入得分归约池与核对单引用集合。
- **批不变性与尺度不变性**：混长短带 `<PAD>` 拼批检索对单条查询的排名与得分与单条独立调用逐位一致；对单路原始检索分数乘以任意正常数不改变 RRF 融合排序。
- **引用可追溯与错配零放行**：每条核对行都回指 `clause_id` 与逐字证据片段（含分号后的稳压/前置确认，顺序与原文一致）；任何压力或稳压时长在量纲或压力阶段上与召回引文不一致的句子都使整单以 `UNGROUNDED_CLAIM` 拒答，绝不发出。
- **重试幂等与部分覆盖暂缓**：携带相同 `request_id` 的重试只回放既有核验结论，台账哈希链不新增条目；证据无法覆盖请求所需全部条文时由系统置 `hold_status=HELD` 暂缓，不把部分步骤单当作整套规程。
- **长条款有界内存**：检索词频/文档频率收敛到固定大小哈希数组并流式喂入，条文长度翻倍不使准备阶段峰值内存翻倍。

## 5. 当前范围与运行边界
- 纯 Python 3.11 标准库离线自足运行，不依赖第三方包、外网向量库或远程大模型权重下载。
- 已知非目标范围：不包含井下实时随钻测井遥测流采集与 PLC 液压阀硬件控制接口。
