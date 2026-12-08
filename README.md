> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 海上钻井平台防喷器规程对话检索与井控持证权限失效引擎 (`offshore_bop_rag`)

面向海油平台井控监督、二级司钻、水下机器人操作员与甲板见习人员的多轮防喷器（BOP）试压规程对话检索、持证权限前置裁剪、修订链时效过滤及逐句引用核验系统。系统全程采用 Python 3.11 纯标准库实现，无第三方运行时依赖，通过 SQLite WAL 事务保障规程发版并发安全。

## 核心能力

- **多轮防喷器对话词法与偏移对齐 (`bop_dialog_lexer`)**：清洗 UTF-8 BOM、零宽控制符（Unicode `Cf` 类）与全角/半角混写，保留 `[char_start, char_end)` 与 UTF-8 `[byte_start, byte_end)` 精确原文偏移映射，并在多轮追问间继承设备实体上下文。
- **井控持证前置权限裁剪 (`wellctrl_acl_pruner`)**：在检索召回前对 `IWCF一级监督`、`二级司钻`、`水下机器人操作`、`甲板见习` 持证状态执行显式优先级规则仲裁，硬拦截越权规程（如全封剪切闸板高压授权限制、过期证书），并绑定 `config_hash` 缓存。
- **修订链 DAG 消环与 UTC 半开窗过滤 (`ram_rev_resolver`)**：通过迭代三色 DFS 检出 `supersedes`/`depends_on` 环依赖并拒绝异常修订链，基于 UTC 严格半开区间 `[effective_start_utc, effective_end_utc)` 自动屏蔽过期或未生效试压标准，并标记同族生效窗重叠冲突。
- **BM25 + 向量余弦两路 RRF 融合 (`choke_clause_fuser`)**：对合法有效条文池执行 BM25 与 64 维符号哈希 TF-IDF 余弦两路 Reciprocal Rank Fusion，保持单路尺度缩放不变性与混长短填充批检索结果一致性。
- **逐句引用溯源与自由能拒答门控 (`pressure_ground_check`)**：使用平移 Softmax 温度校准与移位 LogSumExp 自由能阈值拦截低证据/越权问题，并逐句校验压力与稳压时长数字及词法覆盖率。条文按分号/句读切分为有序证据片段，**分号后的稳压与前置确认完整保留且顺序与原文一致**；每个数值绑定量纲与压力阶段（低压/高压），压力或时长错配一律以 `PRESSURE_DURATION_MISMATCH` 拦下整张单；证据仅覆盖部分请求条文时由系统判定 `hold_status=HELD` 暂缓，避免把部分步骤当作整套规程。
- **同单重试幂等 (`rig_cite_ledger`)**：`ask` 接口支持 `request_id` 幂等键，相同键的并发或重复重试在单个 `BEGIN IMMEDIATE` 事务内回放原核验结论与台账条目，哈希链不新增记录；键被重绑到不同结论时返回 `409 IDEMPOTENCY_KEY_CONFLICT`。
- **长条款有界内存融合检索 (`choke_clause_fuser`)**：BM25 与向量两路的词频/文档频率落在固定大小哈希词表（`hashed_vocab_size`）并按非空白跨度流式喂入，条文长度翻倍时语料准备峰值内存不翻倍，同时保持 RRF 排序与批不变性。
- **SQLite WAL 乐观锁规程库与广播失效 (`offshore_edition_vault`)**：基于 `BEGIN IMMEDIATE` 校验单调版本号拒绝陈旧提交，在发版或作废时轮换 `config_hash` 并广播失效下游缓存。
- **SHA-256 哈希链核对与越权台账 (`rig_cite_ledger`)**：持久化防篡改哈希链记录，绑定 `config_hash` 摘要缓存，支持 `fsync + os.replace` 原子 JSON 导出。
- **离线检索与引用忠实度评测 (`offshore_rag_eval`)**：计算 `Recall@k`、`MRR` 与引用忠实度，将空相关集、无权限空检索池与常规评测集分桶统计，避免零分母异常。

## 快速运行

### 运行全量测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 运行 CLI

```bash
PYTHONPATH=src python3 -m offshore_bop_rag.cli demo
PYTHONPATH=src python3 -m offshore_bop_rag.cli degraded
PYTHONPATH=src python3 -m offshore_bop_rag.cli ask --role "IWCF一级监督" --turn "5000psi环形防喷器低压稳压几分钟？"
PYTHONPATH=src python3 -m offshore_bop_rag.cli edition state
PYTHONPATH=src python3 -m offshore_bop_rag.cli eval
```

### 启动 HTTP JSON 服务（容器内 8000 / 宿主机映射 19625）

```bash
PYTHONPATH=src python3 -m offshore_bop_rag.server --host 0.0.0.0 --port 8000
# 或通过 Docker Compose 启动：
docker compose up --build -d
curl -s http://127.0.0.1:19625/healthz
curl -s http://127.0.0.1:19625/routes
```
