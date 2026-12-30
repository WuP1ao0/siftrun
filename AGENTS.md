# siftrun 工程宪法

1. **100 年维护标准**
   - 极简依赖：新增第三方 crate 必须有不可替代理由，禁止重型框架与隐式宏魔法。
   - 确定性构建：锁定 `Cargo.lock`、显式声明 MSRV；SQLite Schema、JSON、TOML 均须带显式版本号且可向后迁移。
   - 零隐蔽副作用：禁止全局可变状态；MCP `stdio` 模式下严禁向 `stdout` 写入任何非 JSON-RPC 字节。

2. **严格模块解耦（单向无环 DAG）**
   - `siftrun-core` 仅包含纯领域模型、Trait 契约与错误类型，**零重型 I/O 依赖**（禁止网络、SQLite、SSH、子进程与具体外部工具名如 `manusift`）。
   - 功能 crate（`siftrun-store`、`siftrun-exec`、`siftrun-log`、`siftrun-ingest`、`siftrun-worker`）之间**严禁横向互相依赖**，只能依赖 `siftrun-core`；所有组装集中在顶层 `siftrun-mcp`。
   - 外部论文诚信审计通过 `siftrun-core` 的抽象 `PaperAuditor` Trait 解耦，具体 `ManuSiftAdapter`（调用 `manusift screen --no-llm`）仅存在于 `siftrun-worker`，作为可选外部依赖支持优雅降级。

3. **错误转 Lint 与 CI（棘轮机制）**
   - 同一类错误出现 ≥ 2 次，禁止仅靠文档提醒，必须沉淀为 `scripts/arch_lint.sh`、Clippy 规则或 CI 检查项。
   - 门禁规则只能收紧，严禁为过测放宽断言或删除规则。

4. **源码零注释（Zero Comments）**
   - 所有 `.rs` 源码文件严禁出现任何注释（`//`、`/* */`、`///`、`//!`）。
   - 用清晰命名、强类型 NewType、短小函数与表意明确的测试替代注释；本条由 `scripts/arch_lint.sh` 与 CI 强制拦截。