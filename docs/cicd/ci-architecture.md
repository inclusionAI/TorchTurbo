# TorchTurbo CI 架构

> 状态：当前实现
> 范围：`.github/workflows/*.yml`、`scripts/cicd`
> 更新日期：2026-12-29

## 概览

CI 按 `pull_request` 和 `nightly` 两种流程：

- `pull_request` 包含 PR Code（代码测试）与 PR Image（镜像构建与测试）两条入口。
- PR Image 由 PR 下的 `/build-image` 评论触发，不随 PR 事件自动运行。
- `nightly` 与 PR Code 共用 `test-pipeline.yml`，但不过滤 `slow` 用例，因此覆盖范围比 PR 更完整。

### pull_request 流程

`pull_request` 按变更类型路由：

- `docs_only`：仅文档变更；跳过测试，Gate 直接通过。
- `code`：常规代码变更；`pr-code.yml` 执行完整 PR profile。
- `mixed`：Dockerfile 与代码同时变更；`pr-code` 验证未变动的已配置镜像，`pr-image` 在评论触发后验证已配置的变动 NPU 镜像。
- `image`：仅镜像相关变更；评论 `/build-image` 后，已配置的 NPU Dockerfile 由 `pr-image.yml` 构建并测试，未映射的 NPU Dockerfile 记录 warning 后放行，非 NPU Dockerfile 暂不接入。

```mermaid
flowchart TD
    PR["Pull Request<br/>目标分支 main"] --> CodeWF["pr-code.yml<br/>PR 事件触发"]
    Comment["PR 评论 /build-image"] --> ImageWF["pr-image.yml<br/>评论事件触发"]

    subgraph CodePath["PR Code：跑测试"]
        CodeWF --> Classify["cicd classify<br/>按变更文件分类"]
        Classify -->|"code：只改代码"| Full["test-pipeline<br/>跑全部镜像用例"]
        Classify -->|"mixed：代码 + 镜像"| Remaining["test-pipeline<br/>跳过改动的镜像"]
        Classify -->|"docs_only：只改文档"| CodeGate["pr-code-gate<br/>全部通过才放行"]
        Full --> Run["生成计划 → 执行<br/>汇总结果"]
        Remaining --> Run
        Run --> CodeGate
    end

    subgraph ImagePath["PR Image：构建并测试镜像"]
        ImageWF --> Approval["approval<br/>校验评论者与标签"]
        Approval --> Select["image plan<br/>找出改动的镜像"]
        Select --> Build["image-pipeline<br/>构建或复用 content tag"]
        Build --> Candidate["test-pipeline<br/>只跑该镜像用例"]
        Candidate --> ImageGate["image-gate<br/>任一步失败则红"]
    end

    CodeGate --> CodeMerge["合入代码 PR"]
    ImageGate --> ImageMerge["合入镜像 PR<br/>稳定 alias 手动触发更新"]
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
├── image-promote.yml            # 候选测试通过后更新稳定 alias
└── pr-ruff.yml                  # Python 变更 Ruff 检查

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
- 设置：Job 的 `env`、`ranks`、设备和超时均来自配置。
- 镜像：CPU 使用 `cpu-default` host runner，NPU 使用 `npu-a3-cann921` 容器镜像。

`pull_request` 与 `nightly` 目前选择相同的用例和镜像，执行差异见表后说明。

| CI 类型 | 测试类型 | 设备 | 镜像 | 环境（env） |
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
- 镜像构建面：`docker/npu/**` 下的任何文件，包括 Dockerfile 与构建上下文（如 `docker/npu/patches/**`）。
- 代码：其余文件，包括 `ci_config.yml`、测试和 workflow。

PR 路由使用 checkout 后的 `HEAD^1...HEAD` 净变更。`pr-code.yml` 对每个面向 `main` 的 PR
都触发，纯 Dockerfile 变更也包含在内；`pr-image.yml` 由 PR 评论触发，是否命中已配置镜像的
Dockerfile 或构建上下文由 `cicd image plan` 判定。

### PR 路由

PR Image 一列以 PR 下评论 `/build-image` 为前提；没有评论就不会运行镜像流程。
合入 `main` 不触发镜像流程：稳定 alias 由手动触发更新。

| 场景 | 触发条件 | PR Code | PR Image |
|---|---|---|---|
| `docs_only` | 1. 仅文档新增; 2. 仅文档修改; 3. 仅文档删除 | 触发；跳过测试并通过 `pr-code-gate` | 不触发 |
| `code` | 1. 代码新增; 2. 代码修改; 3. 代码删除; 4. 可同时包含文档; 5. 不含存在的 Dockerfile 变更; 6. 删除任意 `docker/**/Dockerfile*` | 触发；运行完整 PR profile | 不触发 |
| `image`：已配置 NPU | 1. 修改已存在且已配置的 `docker/npu/Dockerfile*`; 2. 无代码变更 | 触发；跳过测试并放行 | 触发；构建或复用 content tag，并运行该镜像对应用例 |
| `image`：构建上下文 | 1. 仅修改 `docker/npu/**` 下除 Dockerfile 外的文件（如 `docker/npu/patches/**`）; 2. 无代码变更 | 触发；跳过测试并放行 | 触发；构建新 content tag，并运行该镜像对应用例 |
| `image`：未映射 NPU | 1. 新增 Dockerfile; 2. 修改 Dockerfile; 3. 重命名 Dockerfile; 4. 路径均未在 `ci_config.yml` 中映射; 5. 无代码变更 | 触发；跳过测试并放行 | 触发；记录 warning，跳过构建并放行 |
| `code`：非 NPU Dockerfile | 1. 新增、修改、删除或重命名 `docker/npu/**` 之外的 Dockerfile; 2. 无代码变更 | 触发；按 `code` 运行完整 PR profile | 不触发；评论触发时记录未映射 warning 并放行 |
| `code`：删除未映射 Dockerfile | 1. 删除未配置的 `docker/npu/Dockerfile*`; 2. 无代码变更 | 触发；按 `code` 运行完整 PR profile | 触发；`deleted_count=1`，跳过构建并放行 |
| `code`：删除 Dockerfile 并清理配置 | 1. 删除已配置的 NPU Dockerfile; 2. 同步删除 `ci_config.yml` 映射和 profile 引用 | 触发；运行完整 PR profile | 触发；`deleted_count=1`，跳过构建并放行 |
| 删除或重命名后配置未同步 | 1. 已配置 NPU Dockerfile 被删除或改名; 2. `ci_config.yml` 仍引用旧路径 | 按 `code` 或 `mixed` 触发；配置加载失败 | `Select images` 加载配置失败 |
| `mixed`：已配置 NPU + 代码 | 1. 修改已配置的 `docker/npu/Dockerfile*`; 2. 或新增 Dockerfile 并在 `ci_config.yml` 中补充映射; 3. 同时修改代码 | 触发；仅执行其余未变化配置镜像的用例 | 触发；构建并测试该变动 image |
| `mixed`：重命名并同步配置 | 1. 重命名 NPU Dockerfile; 2. 更新 `ci_config.yml` 中的映射和 profile 引用; 3. 可同时修改代码 | 触发；仅执行其余未变化配置镜像的用例 | 触发；构建并测试新镜像 |
| `mixed`：未映射 NPU + 代码 | 1. 未映射的 `docker/npu/Dockerfile*` 发生变更; 2. 同时修改代码 | 触发；记录 warning，执行全部配置镜像用例 | 触发；记录 warning，跳过构建并放行 |
| `code`：非 NPU Dockerfile + 代码 | 1. CUDA 等其他 Dockerfile 发生变更; 2. 同时修改代码 | 触发；执行全部配置镜像用例 | 不触发；评论触发时记录未映射 warning 并放行 |
| `code`：删除已配置 NPU + 代码 | 1. 删除已配置 NPU Dockerfile; 2. 同时修改代码; 3. 未清理 `ci_config.yml` 映射 | 触发；配置加载失败 | `Select images` 加载配置失败 |

### 其他触发

| 流程 | 触发条件 | 执行内容 |
|---|---|---|
| Nightly 定时 | 每天北京时间 `00:17`（UTC `16:17`）由 `schedule` 触发 | 使用 `nightly` profile 复用 `test-pipeline.yml`；运行 `slow` 用例并保存 checkpoint；不构建或 promote 镜像 |
| Nightly 手动 | `workflow_dispatch` 触发 `nightly.yml` | 同 Nightly 定时 |
| 镜像手动流程 | `workflow_dispatch` 触发 `image-pipeline.yml`，输入已配置的 Dockerfile | 构建或复用 content tag；执行候选测试；测试通过后 promote 稳定 alias |
| 镜像 PR 构建 | PR 下评论 `/build-image`；fork PR 由作者触发时需带 `ci:image:build` 标签 | 校验评论者与标签；构建或复用 content tag；执行候选测试；不 promote |
| 合入 `main` | 任意 PR 合入 `main` | 不触发镜像流程；稳定 alias 由手动触发更新 |
| PR Ruff 检查 | 面向 `main` 的 PR 触发 `pr-ruff.yml` | 对实际净变更中的 Python 文件执行 `ruff check`；无 Python 变更时跳过 |

补充说明：

- 镜像构建由 PR 评论 `/build-image` 触发；只有 PR 作者或维护者（`OWNER`、`MEMBER`、`COLLABORATOR`）可以触发。
- 评论必须整条等于 `/build-image`：前缀匹配和带参数的评论都不会触发构建。
- `/build-image` 触发后会校验 `refs/pull/N/merge` 的两个父提交是否分别等于当前 `main` tip 和 PR 最新 commit；不一致直接失败，避免构建陈旧的 merge 结果。
- Fork PR 由作者触发时，需维护者先加 `ci:image:build` 标签；维护者自己评论不需要标签；同仓 PR 不要求。
- `ci:image:build` 标签表示维护者信任该 PR 的 `scripts/cicd` 与 Dockerfile：构建在已登录 SWR 的 runner 上执行 PR 代码和 PR Dockerfile，标签不只是"允许构建"。
- 解析不到 content tag 时 `cicd plan` 失败并提示运行 Image Pipeline（`workflow_dispatch`）构建镜像；`docker/npu` 变更合入 `main` 后需要手动构建一次。
- 删除 Dockerfile 时必须同步清理 `ci_config.yml` 中的映射及 profile 引用；否则配置加载失败是预期行为。
- `cicd classify` 把 checkout 中已不存在的 Dockerfile 视为 code 变更，因此配置仍引用它的 PR 会因配置加载失败而变红。
- `mixed` 仅按 `ci_config.yml` 中配置的镜像拆分：发生变更的配置镜像由 PR Image 构建并测试；其余未变化的配置镜像由 PR Code 测试。
- `pr-code.yml` 不使用路径过滤：纯 Dockerfile 变更同样触发 `dispatch`，但 `image` 和 `docs_only` 场景不会运行测试用例。
- 其他评论不会触发 `pr-image.yml`；`approval` 被跳过，后续流程不构建也不测试镜像。

## 执行域

执行域负责把配置转换为可校验的测试结果：

| 模块 | 输入 | 输出 | 职责 |
|---|---|---|---|
| Planner | `ci_config.yml`、profile / filter | `ExecutionPlan` | 选择 pytest / integration，校验 device，匹配 env 与 runner，解析镜像 digest |
| Matrix | `ExecutionPlan` | `cpu_jobs`、`container_jobs` | 将 Plan 投影为两组 workflow matrix |
| Consumer | `Job` | `JobResult` | 安装 Job 依赖，执行 pytest / integration，处理超时并收集 evidence |
| Gate | `ExecutionPlan`、全部 `JobResult` | `GateDecision` | 校验任务一一对应、evidence / artifact 完整，并生成最终结论 |

执行域只消费镜像 digest，不负责镜像构建。Gate 会拒绝缺失、重复、全 skip 或失败的
`JobResult`。

## 镜像域

### 镜像的三个名字

- **Dockerfile**：`docker/npu/Dockerfile_aarch64`，决定镜像怎么构建。
- **content tag**：按构建上下文算出来的标签，例如 `cann9.2.1-a3-d307d0a69d39`。
  同一个标签永远对应同一份内容，所以可以放心复用。
- **稳定 alias**：给人用的固定名字，例如 `cann9.2.1-a3-base`，指向某个测过的
  content tag。alias 会随发布移动，content tag 不会。

content tag 的算法：

1. 列出构建上下文（`docker/npu/` 整个目录，包含 Dockerfile 和 `patches/`）里每个
   文件的 sha256，再加上构建平台（`linux/arm64`）。
2. 把这份清单序列化成键排序、无空格的 JSON，取 sha256，得到 `content_hash`。
3. 标签 = alias 去掉 `-base` 的前缀 + `-` + `content_hash` 去掉 `sha256:` 后的前
   12 位。完整引用是 `<repository>:<content_tag>`。

算法里**不包含**三样东西，所以它们变了不会产生新标签：

- `ci_config.yml` 里的 `ci_build_args`
- publish alias 本身
- 构建时临时注入的内容（当前只有为兼容 GitCode 临时改写的 `GIT_HTTP_USER_AGENT`）

换句话说，只有 `docker/npu/` 下的文件或构建平台变了，标签才会变。

真正跑用例时用的既不是 tag 也不是 alias，而是 registry 返回的 manifest digest，
写成 `<repository>@sha256:<64 hex>`。digest 在构建或复用时取一次就固定下来，
所以即使 tag 后来被覆盖，正在跑的 job 用的仍然是当时那一份。

当前 NPU 镜像：稳定 alias `cann9.2.1-a3-base`，content tag `cann9.2.1-a3-<hash12>`，
digest 在构建完成后由 registry 返回。

### 构建、复用与发布

- `image plan`：看这次改动碰了哪些文件，判断需要构建哪些镜像。
- `image build`：算出 content tag；镜像仓库里已经有就复用，没有就构建并推送。
  `--force` 表示不管有没有都重建。
- `image promote`：把稳定 alias 指向某个已经测过的镜像，并回读镜像仓库确认写入成功。

谁会触发：

- PR 下评论 `/build-image`：构建或复用 content tag，然后只跑这个镜像对应的用例；
  不改稳定 alias。
- 手动触发 `image-pipeline.yml`：构建或复用、跑用例，全部通过后把稳定 alias 指向
  这个镜像。`promote` 默认打开，可以手动关掉。
- 合入 `main` 既不构建镜像，也不改稳定 alias。`docker/npu/` 有变更时需要有人手动
  触发一次，否则新的 content tag 不存在，后续 PR 和 nightly 都会因为解析不到镜像
  而失败。

## 约束与检查

- `pr-ruff.yml` 在 PR 触发时，对变更的 Python 文件执行 `ruff check`；
  `ruff format --check` 暂未启用。
- Workflow 不直接解析 `ci_config.yml`；镜像路由和测试选择分别通过 `cicd image plan`
  与 Planner 完成，执行阶段只消费生成的 Plan 和 Job 索引。
