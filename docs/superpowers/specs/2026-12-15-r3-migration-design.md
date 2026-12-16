# TorchTurbo R3 路由重放迁移方案

2026-12-15 · 评审稿 · 尚未开发

## 1. 评审结论建议

建议把旧版 R3（Rollout Routing Replay）的训练行为迁入新版 TorchTurbo 的 packed RL 路径。对每个有记录的输入 token 和 decoder MoE 层，训练时选用 rollout 记录的 **逻辑专家 ID**，用当前模型计算这些专家的权重和梯度。这样可以消除训练与采样因选中不同专家带来的偏差。模型参数、精度和算子仍可能不同，不能据此要求两端 logprob 完全相等。

以下三项建议待评审确认。

1. **范围**。开发仅改 `TorchTurbo/`。迁移 DeepSeek‑V4、Bailing Hybrid 及 Bailing MoE V3 VL 的 decoder 路由，覆盖训练、只前向及 TIS 使用的 `compute_logprobs`。asystem 作为调用方和联调依据，第 7 节单列外部兼容问题。
2. **兼容性**。沿用旧版三种模式、字段名和校验语义。保留新版 Router 四元组、各评分分支的权重公式、SP 切分及 RL 损失归一化。默认关闭，原有无路由输入的执行路径保持不变。
3. **验收**。用刻意不同于动态 top‑k 的记录验证最终分发及梯度。覆盖文本、图文、SP、EP 和重算。TorchTurbo 原生验收与 asystem 端到端结果分别报告。

本次不迁入 vLLM 采集、TransferQueue（TQ）存储、Ray 调度或 asystem 的运行时补丁。不改变 SFT、参考模型策略、checkpoint 格式或其他模型的默认路由。MTP 和 DSpark 的附加层不消耗 decoder 列。

## 2. 代码依据与方案选择

| 工作区目录 | 分支与提交 | 与迁移直接相关的实现 |
| --- | --- | --- |
| `asystem-turbo/` | `cjs/r3@f926d959` | `recipe/default/feature/r3.yaml` 和 `asystem_api/config_parser/feature.py` 配置开关。当前 TorchTurbo 组合要求 vLLM。仅 actor_train 开启重放。 |
| `tt_r3_ver/torchturbo/` | `ling-vl-dapo@fdebe159` | PR 409 在配置、packed RL、MoE 和三个模型适配器上实现重放，含多模态 SP 与已校验输入复用测试。以这次提交的行为和测试为迁移依据。 |
| `TorchTurbo/` | `main@10104cc` | 本地 `origin/main` 指向同一提交。#107 调整 packed RL 损失权重，#103 规范专家顺序并分离 SP 与 EP。查询 GitHub 时 DNS 解析失败，尚未确认远端是否有更新。 |

开发前复核基线。若目标分支前移，先复查下述接口及对应测试的变化。文中目标路径均相对 `TorchTurbo/`，源码路径省略 `src/torchturbo/`。

评审时可从 [packed RL 入口](../../../src/torchturbo/engine/core.py#L1205) 沿 [MoE 层](../../../src/torchturbo/models/modules/moe/moe_layer.py#L173)、[Router](../../../src/torchturbo/models/modules/moe/router.py#L277) 和 [top-k 计算](../../../src/torchturbo/models/modules/moe/utils.py#L127) 对照新版代码。

| 路径 | 优点 | 代价与判断 |
| --- | --- | --- |
| **按新版接口迁移行为和测试（推荐）** | 沿用模型输入钩子、MoE 运行时和分发器，能在真实分发前验证三类输出一致 | 需重写 SP 对齐和评分部分，按第 8 节逐层验收 |
| 以旧提交补丁为起点逐处合并 | 旧配置和测试便于复用 | 旧版依赖已移除的 SP 接口和三元组，直接合并还会影响新损失逻辑，核心代码仍需重写 |
| 在 asystem 注册钩子替换输出 | 可在单个调用方快速试验 | 无法自然覆盖 TorchTurbo 独立调用、重算快照和分发前的专家计数，也无法满足原生迁移目标 |

### 一条样本如何到达训练端

1. `asystem_runtime/backend/vllm/r3_wire.py` 对完整路由检查 `prompt + output - 1` 行，按 `start_pos` 导出后缀。传输可用 uint8、int16、int32，默认 int16。
2. `asystem_engine/ray_worker/engine_handle.py` 和 `asystem_engine/r3.py` 按输入位置合并片段，得到 CPU int16 数组。末 token 尚未执行前向，补一整行 `-1`。`materialize.py` 核对多轮前缀，将 `rollout_expert_ids` 写入 TQ 样本。
3. `asystem_runtime/backend/torchturbo/data_process.py` 在 DP 分片后检查每条真实样本的长度、末行、有效层覆盖及范围，转 long 后按 token 拼接。`to_packed_micro_batch` 保留全局 `orig_mb`，调用 `engine.prepare_packed_micro_batch` 构造 `padded_mb`。
4. 新版引擎目前只重建 token、位置、边界及媒体等输入，未传递路由。迁移后在此保留路由，分片后经 `ctx` 和 `MoERuntimeInputs` 到达各层 Router。全过程不随 labels 左移，不按 loss mask 过滤 prompt 或图像 token。

## 3. 拟新增的配置接口

| 项目 | 推荐契约 |
| --- | --- |
| 定义及默认值 | 在 `engine/config.py` 定义字符串枚举 `RoutingReplayMode`。引擎 `MoEConfig.routing_replay_mode` 默认 `DISABLED`，在现有 `__post_init__` 中转换并拒绝未知值。保留 dispatcher 的组合校验。 |
| 配置路径 | `EngineConfig.moe.routing_replay_mode`，文件根节点为 `engine_config`。在 `scripts/runs/config_example.yaml` 的 `engine_config.moe` 下写入 `routing_replay_mode: disabled`。 |
| 参数注册 | `engine/args.py` 增加 `TorchTurboArgs.moe_routing_replay_mode: str = "disabled"`。同名 `TurboArgSpec` 设置 `args_name` 和 `config_path="moe.routing_replay_mode"`。 |
| CLI | `--tt_moe_routing_replay_mode` 接受字符串 `disabled`、`observe`、`replace`。仅显式选项覆盖文件，显式 `disabled` 可关闭文件配置。 |
| 环境变量 | 不新增。此项配置训练行为，已有文件与 CLI 入口。`ASYSTEM_R3_VERIFY` 只控制外部调试。 |
| 构建与测试 | 对齐 `_parse_moe_config`、`_build_moe_config`、配置文件校验和参数解析。在 `tests/engine/test_args.py`、`test_config.py`、`test_engine_config_loading.py` 覆盖默认值、非法值、YAML、CLI 覆盖及示例加载。 |
| asystem 兼容 | `torchturbo_config.py` 直接导入 `torchturbo.engine.config.RoutingReplayMode` 并赋值 `REPLACE`。保留这一入口和 `TorchTurboEngine._prepare_rl_moe_runtime(ctx)`，后者也是 asystem 启动时检查的能力标记。 |

| 模式 | 无路由字段 | 提供路由字段时的 packed RL 行为 |
| --- | --- | --- |
| `disabled` | 走原路径，不扫描层或分配路由 | 沿用旧版校验后丢弃，保持动态路由 |
| `observe` | 前向前报错 | 校验后对比动态选择，记录指标，保持动态分发 |
| `replace` | 前向前报错 | 有记录的行强制选择记录 ID，全 `-1` 行保留动态选择。已校验路径跳过额外比对 |

## 4. 路由张量与序列并行

### 4.1 输入契约

- 标准形状为 `[T, L, K]`。T 是本批原始输入 token 总数，L 是文本 decoder 的 `num_hidden_layers`，包含 dense 列，K 是每层 `moe_router_topk`。兼容旧版 AReaL 的 `[T, L*K]` 及上述形状带一个前导单例 batch 维的输入。先按已知 T、L、K 消歧再去维，保护 T=1 的情况。
- 使用整数 ID，拒绝 bool、浮点和复数。asystem 入引擎为有符号整数。其他调用方若传 uint8，先无损拓宽再补 `-1`。专家数 E=256 时 `[0,255]` 合法，`[255,255]` 重复非法。K=1 时 ID 0 有效。
- 仅检查实际映射的 MoE 列，跳过 dense 占位列。每个有效行有 K 个互异且位于 `[0,E)` 的 ID。一个 token 缺记录时，所有映射层的 K 个值都必须是 `-1`。拒绝混合负值、部分层缺失、重复及越界，错误指出维度或首个异常位置。
- 区分**无记录**和**模型 padding**。asystem 检查真实样本已计算位置的完整性，TorchTurbo 允许末 token、无记录占位批及对齐尾部使用全 `-1`。真实末 token 不因缺记录而被标为 padding，模型 padding 仍由有效前缀与现有 mask 决定。

### 4.2 按新版后端的实际长度切分

在 `engine/core.py::prepare_packed_micro_batch` 中先核对原始 T，再按现有顺序执行 `model.on_prepare_inputs` 及 `backend.prepare_inputs`。保留 `cu_seq_lens_q/k`，不把 asystem 旧 `attention_mask` 传给模型。在 `adapters/rl/sp.py` 中将路由沿第 0 维用 `-1` 右补至后端返回的全局长度 P，包含可能的媒体占位和 SP 尾部。拒绝 P 小于 T 或非尾部重排而无位置映射的布局。

SP=1 直接使用补齐结果。SP>1 使用新版 `slice_input_tensor(dim=0, group=sp_group, rank=sp_rank)` 切一次，得到 `[P/SP,L,K]`。沿用模型自身的输入切分边界，不再调用旧版 `pad_and_slice_packed_inputs`。VL 媒体和网格保持全局，Bailing VL 在 `_forward_text` 切融合后的表示。局部路由行数按 P 和 SP 大小核对，在 Router 入口与展平后的 hidden states 行数一致。

例如两条序列长度为 3 和 4，SP=2。A、B 表示对应样本已记录的输入位置。

| SP rank | 全局位置 | 本地路由 | 模型 padding |
| --- | --- | --- | --- |
| 0 | 0、1、2、3 | A0、A1、−1、B0 | 无 |
| 1 | 4、5、6、7 | B1、B2、−1、−1 | 仅位置 7 |

`adapters/rl/packed.py::prepare_packed_mb_inputs` 从 `padded_mb` 的副本弹出局部路由放入 `ctx["rollout_expert_ids"]`。全局 `orig_mb` 保留原字段，模型 kwargs 不接收路由。TIS 和后续训练可重复消费同一批。

## 5. 模型映射与运行时

### 5.1 明确 decoder 绝对列号

在 `models/modules/moe/moe_layer.py` 的 `BaseMoELayer` 和 `MoELayer` 增加可选关键字 `replay_layer_index`，默认 None，保留原有位置参数顺序。`layer_number` 继续供 hash、原有统计和 asystem 识别使用。仅适配器显式标记的层参与重放。

| 模型 | 新版接入点 | 映射规则 |
| --- | --- | --- |
| Bailing Hybrid | `models/bailing_hybrid/parallel_plan.py::_replace_moe_only` | 原始 MoE 的 `layer_idx` 小于文本层数且非负时直接作列号。dense 前缀不挤掉列号，MTP 置 None。 |
| Bailing MoE V3 VL | `models/bailing_moe_v3_vl/parallel_plan.py::_replace_vl_moe` | 取代旧目录 `bailing_v3_vl`。新版已将 `hf_config.text_config` 传给 Hybrid 的替换函数，只需共用上述规则并补 VL 测试。 |
| DeepSeek‑V4 | `models/deepseek_v4/parallel_plan.py::_replace_moe_only` | `layers.*.ffn` 包括 hash 层按绝对列取值。新版 `mtp.*.ffn` 也使用该函数，显式排除 decoder 范围之外的预测层。 |

在模型替换完成后建立映射。启用时核对目标模型所有 decoder MoE 均已映射、列号唯一且在范围内。缺失索引、没有可重放层或模型未适配时给出明确错误。各层 K 必须匹配固定宽度，E 按实际 Router 配置校验。E 不同时按 E 分组检查，避免首层范围掩盖其他层的越界 ID。

### 5.2 让重算读取同一份路由

1. 在 `forward_backward_batch` 和 `compute_logprobs` 共用一个微批上下文，内部调用 `_prepare_rl_moe_runtime(ctx)`。覆盖普通 loss、自定义 `process_fn`、`forward_only` 和辅助 loss。保留 #107 的每微批一次 `loss_weight_fn`、全局权重和 SP 乘数。
2. 先完成校验再注入。用各层现有 `MoERuntimeInputs` 派生新对象，只更新 `replay_expert_ids`、`replay_mode`、`replay_validated`。原样保留 `padding_mask` 和 `accumulate_tokens_per_expert`。当前 packed RL 通常没有 MoE mask，observe 和 replace 均不额外生成。否则只打开观测就可能改变 AUX、z-loss、专家计数、flex 分发及梯度。SFT 仍由 `_prepare_moe_runtime` 设置 mask 和辅助损失缩放。
3. 局部张量每微批统一放到模型输入设备，校验一次，各层读取 `[:, replay_layer_index, :]` 视图，按需转换索引类型。校验标记仅由内部生成，外部不可通过 batch 跳过校验。已校验路径仍核对局部形状，不逐层执行标量读取、重复合法性排序或诊断。
4. 作用域覆盖前向、损失和反向。复用 `engine/backends/fsdp2/backend.py` 捕获的运行时快照和 `activation_checkpointing.py::restore_moe_runtime_inputs`。非重入重算保留 `accumulate_tokens_per_expert=False`，重入模式沿用原有 grad 规则。退出或异常时在 `finally` 恢复各层原对象，避免污染下一微批、SFT 和参考前向。

### 5.3 多卡校验失败时的行为

建议在 `observe` 和 `replace` 下，所有训练 rank 进入同一次 `forward_backward_batch` 或 `compute_logprobs` 后，先校验该调用包含的全部本地微批，再执行损失权重归约或模型前向。保留已校验的局部张量引用，注入时不重复检查数据值。

将缺字段、映射、形状和 ID 错误汇总为设备端失败标志，在覆盖该次 FSDP 训练的进程组内做一次标量 `all_reduce(MAX)`。只要一个 rank 失败，全组均在首次前向前退出。出错 rank 报出微批及错误位置，其他 rank 报出同组校验失败。每次调用增加一次小规模同步，不在每层或重算时通信。单进程和关闭模式不增加通信。

此保证以各 rank 使用相同模式且已进入同一次引擎调用为前提。更早的样本构造、`prepare_packed_micro_batch` 原始长度错误和进程故障仍由上层作业管理器终止。补充两进程测试，仅在一个 rank 的第二个微批写入重复 ID，断言两端都报错、前向调用数为零，且不靠通信超时退出。

## 6. Router 和专家分发

`MoELayer.forward` 以关键字传递 `replay_expert_ids`、`replay_mode` 和 `replay_validated` 至 `TopKRouter.forward/routing`，再传至 `models/modules/moe/utils.py::topk_softmax_with_capacity`。保留直接调用的 `replay_stats` 诊断入口。Router 返回值仍为 `(probs, routing_map, expert_indices, logits)`，辅助函数仍返回前三项。

**选择与权重分开处理**。先走原有动态选择，包括分组、bias 和 hash 查表。`observe` 不改变选择。`replace` 仅在有效行采用记录 ID，缺记录行沿用动态 ID 和权重。用安全的临时索引避免对 `-1` 做 gather。bias 只影响原有选择，不进入权重。保留当前训练图的梯度、FP32 计算位置及最终 dtype，缩放只应用一次。

| 新版分支 | 有效重放行如何计算权重 |
| --- | --- |
| softmax，`use_pre_softmax=True` | 对全部 logits 取 softmax，再按记录 ID gather，保留全局概率质量，不额外归一化。 |
| softmax，`use_pre_softmax=False` | 先 gather 当前 logits，再对选中的 K 项取 softmax。K=1 时缩放前权重为 1。 |
| sigmoid 或 sqrtsoftplus | 从无 bias 的当前激活分数取 K 项。K>1 用现有分母归一化，K=1 保留所选分数。 |

旧版对 K>1 的重放概率统一再归一化，照搬会改变新版 pre‑softmax 结果。建议以新版公式为准，用“记录与动态选择相同时权重和梯度一致”验证。hash 层仍需要有效 `input_ids`，有记录时同样服从重放，缺记录时按原表选取。

- **普通 alltoall 和 flex**。从最终 ID 和权重生成 `[T_local,E]` 的概率及布尔映射，`expert_indices` 按新版升序规则输出。alltoall 的显式索引和映射必须指向同一集合。
- **flex 开启虚拟专家负载均衡时**。保留 `[T_local,K]` 的紧凑 ID 与逐列配对权重，使用逻辑专家 ID，继续由现有 MoonEP 规划物理副本。保持 dispatcher 的 padding 及释放逻辑。
- **训练统计**。expert bias 计数使用实际选中的 ID 并遵循 padding 与重算开关。保留新版动态 AUX、hash 层 AUX 排除和 z-loss 计算。无新增持久化参数或 buffer。
- **观测指标**。`replay_valid_token_ratio` 为本地有记录行数除以本地总行数。`replay_match_rate` 为有效行上两组 ID 的交集大小除以 K 后取均值，顺序无关，无有效行时为 0。直接调用未校验的 observe 时非法行不计入匹配，replace 时非法行报错。引擎入口两种模式都严格校验。
- 每个成功的 observe 微批按层采集一次，按现有 `MetricTracker` 对各次记录取平均，明确这是层及微批均值。前向和重算不重复计数，`compute_logprobs` 的诊断不混入后续训练。已校验的 replace 不计算交集，清除历史重放指标时保留 AUX 和 z-loss。

## 7. asystem 联调边界

默认按只修改目标仓评审。下表记录本地 asystem 的独立兼容项，避免将原生通过等同于所有外部组合可用。

| 调用点 | 当前约束与建议 |
| --- | --- |
| `asystem_runtime/backend/torchturbo_backend.py` | R3 检查 Ulysses 模式和 `_prepare_rl_moe_runtime`，跳过旧 VL 补丁。`train_step` 走引擎 packed 路径，`torchturbo/tis.py` 的 `freeze_tis_reference` 走 `compute_logprobs`。两者都要消费同一组 ID。 |
| `asystem_runtime/backend/torchturbo/r3.py::verify_native_replay` | 可选 `ASYSTEM_R3_VERIFY=1` 假设 `output[2]` 是 logits，新版此位置为 ID，且 `output[1]` 可能是紧凑 ID。外部钩子应按四元组解包，比较最终逻辑 ID 集合，使用第 4 项 logits、真实 hash 参数与输入做动态对比，跳过非重放层。修正前关闭旧钩子，用目标仓测试捕获 Router 和 dispatcher 两处输出。 |
| `asystem_engine/backends.py` 与 `torchturbo_backend.py::train_step` | 两处读取 `num_experts`，DeepSeek‑V4 原生字段是 `n_routed_experts`。若配置仅有后者，采样配置构建或训练校验会提前失败。外部需统一解析实际文本配置，在两处核对专家数。优先以字段齐全的 Bailing 样本联调，DeepSeek‑V4 单独验证引擎。 |
| `asystem_runtime/backend/torchturbo/torchturbo_utils.py` | `forward_topk`、`forward_chosen_logp` 直接调用模型，绕过引擎运行时。保留其现有行为，不给模型安装全局重放钩子。 |

若后续纳入 asystem 最小修正，限于上述校验钩子和配置字段兼容及对应测试。保留 vLLM 传输和 TQ 契约。

## 8. 开发顺序与验收

评审通过后再制定开发清单。每阶段先移植能暴露缺口的测试，再实现对应行为。旧测试按新版返回值、模型路径、切分 API 和数值规则改写。

| 阶段 | 目标文件或测试 | 通过条件 |
| --- | --- | --- |
| 1. 配置与数据 | 第 3 节配置测试，新增 `tests/adapters/rl/test_replay_data.py` | 三种模式可构建，旧配置默认关闭。覆盖扁平输入、单例维、T=1、多样本、非法形状及 dtype、255/511、全缺失和半缺失。路由不泄漏到模型 kwargs。 |
| 2. Router 与分发 | `tests/models/test_moe_router.py`、`test_moe_routing_result.py`、`test_token_dispatcher.py`、`test_moe_probability_weighting.py` | 固定 logits 使动态选择为 [0,1]、记录为 [3,1]。observe 仍选 [0,1] 且匹配率 0.5，replace 的有效行分发集合为 {1,3}。三类评分、K=1/2、分组、bias、hash、缩放、紧凑布局逐项与独立 PyTorch 参考比较权重及输入和门控梯度。 |
| 3. 模型和引擎 | `tests/engine/test_core.py`，新增模型映射和运行时用例 | 三个模型的绝对列、dense 间隔、MTP/DSpark 排除正确。非法输入在分发前报错。普通 loss、自定义 loss、forward_only、TIS、连续微批与异常后无残留。无路由默认模式与基线一致。 |
| 4. SP 与重算 | 移植 `tests/engine/test_multimodal_replay.py`，回归 `tests/engine/backends/fsdp2/test_activation_checkpointing.py`、`tests/engine/test_packed_loss_scaling_distributed.py` | SP=1/2/4，非整除尾部、跨 rank 图像、局部全无记录。拼回的 ID 与未切分参考逐项相同。两种重算的路由、梯度及计数与关闭重算一致。已校验替换无逐层 CPU 标量同步。 |
| 5. 集成与回归 | `tests/models/test_moe_alltoall_distributed.py`、`test_moe_adapter_routing.py`、`test_moe_loss.py`，asystem 的 `tests/ut/test_r3_torchturbo.py` 和 `test_r3_vllm_wire.py` | 用真实引擎替换适配器测试中的模拟对象做额外联调。在支持的设备上分别验证 EP>1、flex 和虚拟专家。至少一次真实 vLLM → TQ → Bailing actor 训练，记录损失、梯度、有效路由数、分发一致率及运行环境。 |

**判定标准**。ID 和布尔映射精确一致，所有有效行的分发集合一致率为 100%，且构造用例必须出现动态选择与记录不同的行。无记录行沿用动态值。权重与梯度按相同 dtype 的 `torch.testing.assert_close` 比较。在相同确定性条件下，关闭与 observe 即使有 SP 尾部也要在分发、logprob、损失、梯度、AUX、z-loss 和专家计数上保持一致。单独报告 CPU 测试、真实多卡测试和上下游联调，列出无法执行的组合及原因。asystem 现有模拟测试不能单独证明实际重放生效。

**回退**。原生配置改回 `disabled` 并停止发送路由。asystem 启动时移除 r3 feature 并关闭 `rollout_routing_replay`，同步关闭采样导出，避免启动器再次写入 `REPLACE`。无需转换 checkpoint。
