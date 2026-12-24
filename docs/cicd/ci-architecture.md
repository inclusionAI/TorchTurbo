# TorchTurbo CI 架构

> 状态：当前实现
> 范围：`.github/workflows/*.yml`、`scripts/cicd`
> 更新日期：2026-12-18

## 概览

CI 按 `pull_request` 和 `nightly` 两种流程：

- `pull_request` 包含 PR Code（代码测试）与 PR Image（镜像构建与测试）两条入口。
- `nightly` 与 PR Code 共用 `test-pipeline.yml`，但不过滤 `slow` 用例，因此覆盖范围比 PR 更完整。

### pull_request 流程

`pull_request` 按变更类型路由：

- `docs_only`：仅文档变更；跳过测试，Gate 直接通过。
- `code`：常规代码变更；`pr-code.yml` 执行完整 PR profile。
- `image`：仅镜像相关变更；已配置的 NPU Dockerfile 由 `pr-image.yml` 构建并测试，未映射的 NPU Dockerfile 记录 warning 后放行，非 NPU Dockerfile 暂不接入。
- `mixed`：Dockerfile 与代码同时变更；`pr-code` 验证未变动的已配置镜像，`pr-image` 验证已配置的变动 NPU 镜像。

```mermaid
flowchart TD
    PR["Pull Request"] --> Changes["变更文件"]

    Changes -->|"代码、文档或混合变更"| CodeWF["pr-code.yml<br/>pull_request"]
    Changes -->|"docker/npu/Dockerfile*"| ImageWF["pr-image.yml<br/>pull_request_target"]

    subgraph CodePath["PR Code"]
        CodeWF --> Classify["cicd classify"]
        Classify -->|"code"| Full["test-pipeline.yml<br/>完整 PR profile"]
        Classify -->|"mixed"| Remaining["test-pipeline.yml<br/>PR profile 排除已配置的变动镜像"]
        Classify -->|"docs_only"| CodeGate["pr-code-gate"]
        Full --> Run["Plan → matrix → execute → Gate"]
        Remaining --> Run
        Run --> CodeGate
    end

    subgraph ImagePath["PR Image"]
        ImageWF --> Approval["fork PR：校验 ci:image:build 标签"]
        Approval --> Select["image plan：选择变更镜像"]
        Select --> Build["image-pipeline.yml<br/>构建或复用 content tag"]
        Build --> Candidate["test-pipeline.yml<br/>仅测试变动镜像对应用例"]
        Candidate --> ImageGate["image-gate"]
    end

    CodeGate --> CodeMerge["合入代码 PR"]
    ImageGate --> ImageMerge["合入镜像 PR 到 main"]
    ImageMerge --> Promote["image-promote.yml<br/>稳定 alias 指向合并后的 digest"]
```

### nightly 流程

`nightly.yml` 每天北京时间 00:17（`16:17 UTC`，避开整点调度高峰）自动触发，
也支持手动触发。
它复用同一个 `test-pipeline.yml`，但使用 `nightly` profile。

```mermaid
flowchart TD
    Schedule["schedule<br/>每日定时"] --> Nightly["nightly.yml"]
    Manual["workflow_dispatch"] --> Nightly
    Nightly --> Tests["复用 test-pipeline.yml<br/>ci_type=nightly"]
    Tests --> Plan["Plan（选择用例并生成计划）"]
    Plan --> Matrix["Matrix（展开 CPU / Accelerator Job）"]
    Matrix --> Execute["Execute（运行 Job 并写结果）"]
    Execute --> Gate["Gate（校验并汇总结果）"]
    Gate --> Final["nightly-gate"]
```

## 关键文件结构

```text
.github/workflows/
├── pr-code.yml                  # PR 代码测试入口
├── pr-image.yml                 # PR 镜像构建与测试入口
├── test-pipeline.yml            # 共用测试执行流程
├── nightly.yml                  # 每日定时回归
├── image-pipeline.yml           # 镜像构建、候选测试与发布
├── image-promote.yml            # 合入 main 后更新稳定 alias
└── check-pr-code.yml            # Python 变更 Ruff 检查

scripts/cicd/
├── __main__.py, cli.py          # CLI 入口与子命令
├── config/                      # ci_config.yml 与 Python依赖
├── contracts/                   # Plan、结果和镜像契约
├── execution/
│   ├── producer/                # 生成测试 Plan
│   ├── consumer/                # 执行测试 Plan
│   └── finalization/            # 汇总测试结果
└── image/                       # 镜像选择、构建与 promote
```

`execution/` 按 `producer → consumer → finalization` 串联测试流程：Planner 生成 Plan，
Executor 执行 Plan 中的 Job，Gate 汇总最终结论。`image/` 独立负责镜像生命周期。

## PR 与 Nightly 范围

当前方案由 `ci_config.yml` 统一声明：

- 用例：Pytest 按目录分组，Integration 按 `suite/case_id` 选择。
- 设置：Job 的 `venv`、`ranks`、设备和超时均来自配置。
- 镜像：CPU 使用 `cpu-default` host runner，NPU 使用 `npu-a3-cann921` 容器镜像。

`pull_request` 与 `nightly` 目前选择相同的用例和镜像，执行差异见表后说明。

| CI 类型 | 测试类型 | 设备 | 镜像 | 环境（venv） |
|---|---|---|---|---|
| PR | Pytest：`adapters/llamafactory_v0` | CPU | `cpu-default` | `llamafactory_v0` |
| PR | Pytest：`adapters/msswift` | CPU | `cpu-default` | `msswift` |
| PR | Pytest：`engine` | NPU | `npu-a3-cann921` | `default` |
| PR | Integration：`bailing_v3/sft_16npu` | NPU | `npu-a3-cann921` | `msswift` |
| PR | Integration：`qwen3_5_moe/sft_2npu` | NPU | `npu-a3-cann921` | `llamafactory_v0` |
| Nightly | Pytest：`adapters/llamafactory_v0` | CPU | `cpu-default` | `llamafactory_v0` |
| Nightly | Pytest：`adapters/msswift` | CPU | `cpu-default` | `msswift` |
| Nightly | Pytest：`engine` | NPU | `npu-a3-cann921` | `default` |
| Nightly | Integration：`bailing_v3/sft_16npu` | NPU | `npu-a3-cann921` | `msswift` |
| Nightly | Integration：`qwen3_5_moe/sft_2npu` | NPU | `npu-a3-cann921` | `llamafactory_v0` |

PR 与 Nightly 的执行差异：

- PR 的 Pytest 自动追加 `-m "not slow"`；Nightly 不过滤。
- PR 的 integration 自动追加 `--no-save-checkpoint`；Nightly 保存 checkpoint。

## 触发规则

变更文件按用途分为：

- 文档：`docs/**`、任意目录下的 `README`、`README.md`、`README.rst`、`README.adoc`（大小写不敏感）、`LICENSE`、`NOTICE`，以及仓库根目录约定的 `AGENTS.md`、`CHANGELOG.*`、`CLAUDE.md`、`CONTRIBUTING.md`、`README_zh.md`。
- Dockerfile：`docker/**/Dockerfile*`；当前仅 `docker/npu/Dockerfile*` 接入 PR Image 和合入后的 promote。
- 代码：其余文件，包括 `ci_config.yml`、测试和 workflow。

PR 路由使用 checkout 后的 `HEAD^1...HEAD` 净变更。`pr-code.yml` 只有在全部变更都匹配
`docker/**/Dockerfile*` 时才不触发；`pr-image.yml` 只在命中
`docker/npu/Dockerfile*` 时触发。

### PR 路由

| 场景 | 触发条件 | PR Code | PR Image | 合入 `main` |
|---|---|---|---|---|
| `docs_only` | 1. 仅文档新增; 2. 仅文档修改; 3. 仅文档删除 | 触发；跳过测试并通过 `pr-code-gate` | 不触发 | 不触发 |
| `code` | 1. 代码新增; 2. 代码修改; 3. 代码删除; 4. 可同时包含文档; 5. 不含实际存在的 Dockerfile 变更 | 触发；运行完整 PR profile | 不触发 | 不触发 |
| `image`：已配置 NPU | 1. 修改已存在且已配置的 `docker/npu/Dockerfile*`; 2. 无代码变更 | 纯 Dockerfile 不触发；含文档时跳过测试并放行 | 触发；构建或复用 content tag，并运行该镜像对应用例 | `image-promote.yml` 更新稳定 alias |
| `image`：未映射 NPU | 1. 新增 Dockerfile; 2. 修改 Dockerfile; 3. 重命名 Dockerfile; 4. 路径均未在 `ci_config.yml` 中映射; 5. 无代码变更 | 纯 Dockerfile 不触发；含文档时跳过测试并放行 | 触发；记录 warning，跳过构建并放行 | 记录 warning，不 promote |
| `image`：非 NPU | 1. 新增 Dockerfile; 2. 修改 Dockerfile; 3. 删除 Dockerfile; 4. 重命名 Dockerfile; 5. 无代码变更 | 纯 Dockerfile 不触发；含文档时跳过测试并放行 | 不触发 | 不触发 |
| `image`：删除未映射 Dockerfile | 1. 删除未配置的 `docker/npu/Dockerfile*`; 2. 无代码变更 | 纯 Dockerfile 不触发；含文档时跳过测试并放行 | 触发；`deleted_count=1`，跳过构建并放行 | 正常通过，不 promote |
| `code`：删除 Dockerfile 并清理配置 | 1. 删除已配置的 NPU Dockerfile; 2. 同步删除 `ci_config.yml` 映射和 profile 引用 | 触发；运行完整 PR profile | 触发；`deleted_count=1`，跳过构建并放行 | 正常通过，不 promote |
| 删除或重命名后配置未同步 | 1. 已配置 NPU Dockerfile 被删除或改名; 2. `ci_config.yml` 仍引用旧路径 | 含代码时配置加载失败 | `Select images` 加载配置失败 | 配置加载失败 |
| `mixed`：已配置 NPU + 代码 | 1. 修改已配置的 `docker/npu/Dockerfile*`; 2. 或新增 Dockerfile 并在 `ci_config.yml` 中补充映射; 3. 同时修改代码 | 触发；仅执行其余未变化配置镜像的用例 | 触发；构建并测试该变动 image | promote 该已测试 image |
| `mixed`：重命名并同步配置 | 1. 重命名 NPU Dockerfile; 2. 更新 `ci_config.yml` 中的映射和 profile 引用; 3. 可同时修改代码 | 触发；仅执行其余未变化配置镜像的用例 | 触发；构建并测试新镜像 | promote 新镜像 |
| `mixed`：未映射 NPU + 代码 | 1. 未映射的 `docker/npu/Dockerfile*` 发生变更; 2. 同时修改代码 | 触发；记录 warning，执行全部配置镜像用例 | 触发；记录 warning，跳过构建并放行 | 记录 warning，不 promote |
| `mixed`：非 NPU + 代码 | 1. CUDA 等其他 Dockerfile 发生变更; 2. 同时修改代码 | 触发；记录 warning，执行全部配置镜像用例 | 不触发 | 不触发 |
| `mixed`：删除已配置 NPU + 代码 | 1. 删除已配置 NPU Dockerfile; 2. 同时修改代码; 3. 未清理 `ci_config.yml` 映射 | 触发；配置加载失败 | `Select images` 加载配置失败 | 配置加载失败 |

### 其他触发

| 流程 | 触发条件 | 执行内容 |
|---|---|---|
| Nightly 定时 | 每天北京时间 `00:17`（UTC `16:17`）由 `schedule` 触发 | 使用 `nightly` profile 复用 `test-pipeline.yml`；运行 `slow` 用例并保存 checkpoint；不构建或 promote 镜像 |
| Nightly 手动 | `workflow_dispatch` 触发 `nightly.yml` | 同 Nightly 定时 |
| 镜像手动流程 | `workflow_dispatch` 触发 `image-pipeline.yml`，输入已配置的 Dockerfile | 构建或复用 content tag；执行候选测试；测试通过后 promote 稳定 alias |
| 合入 `main` | `docker/npu/Dockerfile*` 随 PR 合入 `main` | `image-promote.yml` promote 已配置且存在的镜像；未映射或已删除的 Dockerfile 跳过；配置不一致时失败 |
| PR Ruff 检查 | 面向 `main` 的 PR 或手动触发 `check-pr-code.yml` | 对实际净变更中的 Python 文件执行 `ruff check`；无 Python 变更时跳过 |

补充说明：

- Fork PR 构建镜像前需带有 `ci:image:build` 标签；同仓 PR 不要求。
- 删除 Dockerfile 时必须同步清理 `ci_config.yml` 中的映射及 profile 引用；否则配置加载失败是预期行为。
- `mixed` 仅按 `ci_config.yml` 中配置的镜像拆分：发生变更的配置镜像由 PR Image 构建并测试；其余未变化的配置镜像由 PR Code 测试。
- 纯 Dockerfile 变更不触发 `pr-code.yml`；同时修改文档时，`pr-code.yml` 会触发，但 `image` 和 `docs_only` 场景不会运行测试用例。
- 镜像 PR 在 fork 上通过 `ci:image:build` 标签授权；添加其他标签时，`approval` 及后续流程会被跳过，不会重新构建或测试镜像。

## 执行域

执行域负责把配置转换为可校验的测试结果：

| 模块 | 输入 | 输出 | 职责 |
|---|---|---|---|
| Planner | `ci_config.yml`、profile / filter | `ExecutionPlan` | 选择 pytest / integration，校验 device，匹配 venv 与 runner，解析镜像 digest |
| Matrix | `ExecutionPlan` | `cpu_jobs`、`container_jobs` | 将 Plan 投影为两组 workflow matrix |
| Consumer | `Job` | `JobResult` | 创建独立 venv，执行 pytest / integration，处理超时并收集 evidence |
| Gate | `ExecutionPlan`、全部 `JobResult` | `GateDecision` | 校验任务一一对应、evidence / artifact 完整，并生成最终结论 |

执行域只消费镜像 digest，不负责镜像构建。Gate 会拒绝缺失、重复、全 skip 或失败的
`JobResult`。

## 镜像域

### 镜像标签与别名

镜像内容使用不可变 content tag，稳定 alias 指向当前发布版本：

| 字段 | 内容 | 说明 |
|---|---|---|
| `alias` | `cann9.2.1-a3-base` | 稳定发布 tag；`alias_prefix` 为去掉 `-base` 的前缀 |
| `content_hash` | `"sha256:" + sha256(canonical_json({"dockerfile": source, "platform": platform}))` | 仅覆盖 Dockerfile 原文和 platform，不含 `ci_build_args`、publish alias 或临时注入内容 |
| `content_tag` | `<alias_prefix>-<content_hash_hex[:12]>` | 对应具体 Dockerfile 内容的不可变 tag；`content_hash_hex` 为 `content_hash` 去掉 `sha256:` 后的裸 hex |
| `content_ref` | `<repository>:<content_tag>` | 构建或查询 content tag 的完整引用 |
| `digest` | `sha256:<64 hex>` | registry manifest digest；执行时固定为 `<repository>@<digest>` |

当前 NPU 示例：稳定 alias `cann9.2.1-a3-base`，content tag
`cann9.2.1-a3-<hash12>`；镜像构建完成后由 registry 返回 digest。

### 镜像构建与发布

镜像域负责把 Dockerfile 配置转换为不可变镜像，并维护稳定 alias：

| 操作 | 输入 | 输出 | 职责 |
|---|---|---|---|
| `image plan` | Dockerfile 变更 | 镜像 matrix | 选择 `ci_config.yml` 中映射的镜像 |
| `image build` | `ImageSpec` | digest-pinned `ResolvedImage` | 复用或构建 content tag；`--force` 时重建 |
| `image promote` | 目标 digest | 稳定 alias | 写入 alias 并回读 manifest 校验 |

候选测试由执行域完成。手动 `image-pipeline.yml` 只在候选测试成功后 promote；
合入 `main` 的 push promote 不重新测试，也不再校验测试产物，依赖 PR 阶段的
`image-gate` 已通过。

## 约束与检查

- `check-pr-code.yml` 在 PR 和手动触发时，对变更的 Python 文件执行 `ruff check`；
  `ruff format --check` 暂未启用。
- Workflow 不直接解析 `ci_config.yml`；镜像路由和测试选择分别通过 `cicd image plan`
  与 Planner 完成，执行阶段只消费生成的 Plan 和 Job 索引。
