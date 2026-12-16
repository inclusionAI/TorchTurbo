# TorchTurbo CI 架构

> 状态：当前实现
> 范围：`scripts/ci`、`.github/workflows/*.yml`
> 更新日期：2026-12-16

## 概览

Workflow 负责触发、checkout、matrix、artifact 和状态汇总；
测试选择、运行时解析、执行和结论由 `python3 -m ci` 负责。

```text
changed files -> classify -> ci-pr / ci-image-pr
ci_config.yml -> build_plan -> ExecutionPlan
ExecutionPlan -> matrix -> execute -> JobResult -> gate -> GateDecision
```

测试范围、venv、卡数和 integration case 都由 `ci_config.yml` 显式声明。

## 代码结构

```text
scripts/ci/
  __main__.py, cli.py
  config/        ci_config.yml, requirements-ci.txt, envs/
  contracts/     base.py, planner_contract.py, executor_contract.py, image_contract.py
  execution/
    producer/    config.py, planner.py, matrix.py
    consumer/    executor.py, job_support.py, process.py, runtime/
    finalization/gate.py
  image/         image_config.py, changed_images.py, build_image.py, registry.py
  tools/         changed_files.py, json_io.py, repository.py
```

CLI 命令：`classify`、`plan`、`execute`、`gate`、`image plan/build/promote`。

## 配置

`scripts/ci/config/ci_config.yml` 经 OmegaConf 转为 dataclass：

- `platforms.<target>`：device、runner capacities 与 label、镜像集合。
- `venvs.<name>`：requirements 路径和额外 override。
- `tests.pytest`：超时和目录分组；每项声明 `id`、`venv`、`ranks`、`paths`。
- `tests.integration`：按 device 的超时，以及 case 的 suite、case_id、model_type、framework、device、ranks。
- `profiles`：`pull_request`、`nightly`；每项选择 image、pytest_dirs、integration_cases。

`all` 只能单独使用；integration selector 为 `<suite>/<case_id>`。
加载配置时派生 `runtime_images` 和 `image_specs`，YAML 不重复声明。

## Planner

输入为 `PlanOptions(ci_type, image_filter, target_filter, image_bindings)`。

1. 按 profile 和过滤条件选择 image。
2. 每个选中的 pytest 配置生成一个 Job；目录、venv、ranks 直接取自配置。`pull_request`
   自动追加 `-m "not slow"`，`nightly` 不过滤。
3. 每个选中的 integration case 生成一个 Job，并校验 device 与目标平台一致。
4. integration venv 先归一化 framework，再按
   `<model_type>_<framework>`、`<framework>`、`<model_type>`、`default`
   查找。
5. runner 从 `capacity >= ranks` 中取最小值；动态 label 为
   `label_prefix-<capacity>`。
6. container 镜像优先使用 `image_bindings`，否则用 content tag 查询 registry
   manifest，最终引用必须是 `repository@sha256:<64 hex>`。

`PlannerOutput` 包含状态、诊断和 `ExecutionPlan`。`plan_id` 是 Plan 内容
（不含自身）的 canonical JSON digest。

`matrix.py` 只投影 Plan：

- `cpu_jobs`：`device == cpu`
- `container_jobs`：`image.kind == container`

## 执行与 Gate

Executor 加载 ready Plan，每次执行一个 Job：

- 为 Job 新建独立临时 venv；CPU 安装 `CI_CPU_TORCH_VERSION` 指定的 torch，
  默认 `2.10.0`。
- 非 CPU venv 使用 `--system-site-packages`，以当前 torch、numpy 生成约束，
  再安装 requirements、overrides 和 editable package。
- 执行 device probe；子进程实时记录日志，超时按进程组依次发送 `SIGTERM`、
  `SIGKILL`。
- pytest 默认使用 `-v --durations=20` 和
  `--continue-on-collection-errors`，生成 JUnit evidence。
- integration 调用 `tests/integration_tests/scripts/run_tests.py`，传入
  suite、platform、ngpu、case、输出目录，并禁止更新 golden。
- `model_dataset.py` 解析本地或远程模型、tokenizer、数据集，支持一级 fallback；
  远程下载默认关闭，由 `CI_MODEL_DATASET_DOWNLOAD`、`schedule`、
  `workflow_dispatch` 或 `HF_HUB_OFFLINE=false` 开启。

Job 状态只允许 `passed`、`failed`、`cancelled`、`infra_error`，不存在 Job
级 skip。Executor 先写临时失败结果，避免异常退出后丢失 `job-result.json`。

Gate 校验：

- Plan 与 JobResult 一一对应，禁止缺失、重复和额外结果。
- `plan_id`、kind、runtime、task 集合必须一致。
- pytest 必须有 evidence、至少收集一个测试、不能全部 skip，且无失败或错误。
- integration 必须产生 artifact；非 passed Job 必须包含失败详情。
- PlannerOutput 非 ready 时直接生成 failed `GateDecision`。

## 镜像域

`platforms.<target>.images.<image_id>` 定义镜像：`host` 直接使用 runner，
`container` 需要 `build`、`publish`。

```text
content_hash = sha256(canonical_json({"dockerfile": ..., "platform": ...}))
content_tag  = alias 去掉 "-base" 的前缀 + "-" + content_hash 前 12 位
content_ref  = repository + ":" + content_tag
```

`ci_build_args`、publish alias 和临时注入的 Dockerfile 内容不参与
`content_hash`。构建时会为缺少 `GIT_HTTP_USER_AGENT` 的 Dockerfile 临时注入
该参数。

- `image plan`：按仍存在的变更 Dockerfile 选择配置镜像，输出 matrix、
  `image_count`、`deleted_count` 和 image ID 列表。
- `image build`：按 `--image` 或 `--dockerfile` 构建；默认复用已有 content tag，
  `--force` 强制重建，输出 digest-pinned `ResolvedImage`。
- `image promote`：将 digest 写入稳定 alias，并回读 manifest 校验。

## Workflows

| Workflow | 触发 | 行为 |
|---|---|---|
| `check-pr-code.yml` | PR、push main、手动 | 对改动 `.py` 文件整文件运行 Ruff `0.17.3` 的 `check` 和 `format --check` |
| `pr-code.yml` | PR | 分类变更；`code` 跑完整测试，`mixed` 只跑 CPU；最终 `pr-code-gate` |
| `test-pipeline.yml` | `workflow_call` | Plan、CPU/container matrix、artifact 汇总和内部 Gate |
| `nightly.yml` | 手动 | 使用 nightly profile 调用测试管线 |
| `pr-image.yml` | `pull_request_target`、main 上的 Dockerfile PR | fork 需 `ci:image:build`；`image`/`mixed` 构建并测试候选 NPU 镜像；`image-gate` |
| `image-pipeline.yml` | `workflow_call`、手动 | 构建或复用单镜像；PR 调用时测试；手动触发时测试后 promote |
| `image-promote.yml` | push main、`workflow_call` | push main 直接 promote 已验证 digest；手动图片构建测试通过后调用 promote |

分类规则：Dockerfile 与代码同时存在为 `mixed`；仅 Dockerfile 为 `image`；
否则有非文档文件为 `code`，纯文档为 `docs_only`，空列表按 `code`。
`code` 跑完整测试，`mixed` 由 `pr-code` 跑 CPU、`pr-image` 跑候选镜像。

## 约束

- Workflow 不解析 `ci_config.yml`，不自行选择测试或计算 runner。
- Matrix 只传执行索引，完整 Job 定义保存在 Plan artifact。
- container 执行只接受 digest-pinned `ResolvedImage`；host 使用 runner。
- PR 只验证候选镜像，稳定 alias 在合入 main 后 promote。
- 最终结论由 Python Gate 产生，workflow 只检查上游任务结果。
