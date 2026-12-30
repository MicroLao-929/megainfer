# GLM-5.4 集成入口

受信入口委托 HybridRSI 的 `CampaignLoop`。先参阅 [P0～P5 迁移说明](../../README.md)。旧实例保持只读。下面的命令约定针对独立的、已授权的项目环境，不能直接用于恢复旧的暂停实例。新模型全自动适配未验证。

# GLM-5.4 C1 controller

This is a separate Windows control process. The same revision of this directory
lives in the control checkout inside the project container. The host needs
Python 3.11+, PowerShell, Git, OpenSSH, the existing Ascend pool client and
a signed-in Codex CLI. Never put credentials or weights in the run directory.

Configure a private local run directory containing configuration.json.
Required fields are campaign, project, pool, share, checkout, run, worktrees,
cpu_reader, container, deployment, input, gold, direct, artifacts, shmem and
budget_seconds. Paths are explicit, all device execution uses approved
pool scripts. Build the isolated runtime with the model variant before use.
Record full raw A/B receipts and a deployment manifest. No checkpoint is
accepted with only a local mock.

Run tests.py and controller.py HOME preflight. After the hot and formal
controls, freeze with controller.py HOME freeze --boot FILE using a JSON
object with build, hot and pair directories. Start via start.ps1 -RunRoot
HOME -Action run -Python PYTHON. Check status and heartbeat. The run
directory contains state.json, budget.json, status.json, history.jsonl
and the per-round CLI requests, replies, boards and decisions. Use pause,
resume and stop for the named campaign. A failed pool job or unresolved
ledger is not a successful measurement.

Controller authority stays outside the proposed worktrees. Each workspace
uses immutable parent revisions. The outer CLI proposes a hypothesis and selects relevant source files.
The inner CLI returns a schema-v2 change set with explicit add, edit and delete
operations. The controller binds existing files to their prior blob digests and
rejects stale parents, ambiguous substitutions and protected files. Results from screening are never
used to promote a service. Pair validation, denominator checks, A/A
calibration and final native comparison are independent of the proposed
policy. A strategy update must be measured separately from engine changes.

## 端到端优化与恢复

1. 在固定的基准树上运行控制器。候选工作树由控制器派生，分别核对主仓和子仓的提交与文件树。任何工作树都不能改写本次实验的验收、预约、账本或原生参考。
2. 推理候选可以改动编排、Host、Draft、KV、采样、预填充、通信、Target 图、BlockRT、算子和运行时。新增模型专属文件应放在主仓 `models/glm54/`。自定义算子需提供 `operators/<name>/op.json` 与 `register/`，经过独立构建和装载审计。已有模型文件暂时保留原位。
3. 队列作为独立变量提交到 `models/glm54/schedule.json`。该文件仅接受 `{"queue":"base"}` 或 `{"queue":"stagger"}`，缺省为 base。筛选和确认时，控制器逐卡比对 Session、逻辑队列和真实上传摘要。热更新的多变体往返属于独立的兼容性验证。
4. 专家分支的逻辑审计检查路由、两条归约链和 103 处实际消费者。已保留组合算子 `glm54_combine_shared_add` 的校验入口。新算子要有注册、实际装载、设备事件与数值证据才能晋级。新融合实现及激活后故障恢复仍需分别实测。
5. 设备诊断在独立服务中采集一次 Target 回放。汇总的子核忙时可重叠，不可相加推算端到端时延。模拟器的候选预测应先冻结，再从同域独立证据回填。缺少可比的物理时序时，外环只使用可证伪的建议。
6. 老版本的 C0、策略和未判决候选按原始身份保留。新控制目录使用独立的提交流水号和 `continuation-lock.json`。恢复命令为 `python tools/glm54_rsi/controller.py HOME resume`。恢复前核对原始账本、工作树、制品清单、策略、测量模式和待处理提案，任何不一致都应先查明原因。
7. 单次筛选只决定是否进入资格验证。正式确认使用同机同租约的原生锚点、三对 A/A 和三对交错的 A/B。单并发、TP8 EP8 DP1、MTP7、16 条固定请求各 1,024 个 ID、单静态 Session、无额外 HBM 权重副本均为硬约束。终验对照原生独立复测三对，要求 TPOT 比值不超过 0.50 且 TTFT 比值不超过 1.10。

独立验证机时与正式搜索分账。机池确认的失败、取消、冲突尝试按实际占用入账，排队不计入。不同尝试的半组测量不能拼接。使用本机看板或离线报告核查资格、基线、候选变化和实际判决。机器清单、登录信息、原始轨迹和运行目录保留在部署环境。

## 控制器与看护进程

在可信开发副本执行 `python tools/glm54_rsi/controller.py HOME resume` 恢复已暂停的活动。命令行和看板复用同一单写锁。若本机看护进程意外退出，可用 `python tools/glm54_rsi/controller.py HOME watch` 重新连接尚在运行的活动。该入口不会越过用户暂停或终止状态。读取机时请用 `status`，历史预算文件可能滞后。active reservation、lease 和 attempt 必须与原始机池记录一致，出现不一致应保留原始证据。

## 分级验收与兼容性

新活动显式配置 `validation_contract=adaptive-v1`。原生对照和独立冷终验继续使用原生服务，普通候选使用受信批内执行器。常驻准入要求通过冷热同版实测，并在活动凭证中指定已验证的文件。当前已注册的模型入口为 `models/glm54/assembly.json` 的 cat/stack 和 `models/glm54/schedule.json` 的 base/stagger。实际可用范围取已验证清单的交集，任意 Python 或 C++ 改动不能假设可以热加载。

安全门槛为每批独立预热与 16 条 1K 正式请求，逐 ID、逐卡、权重绑定和实际 Session 审计。新候选另做全量独立精度。使用同环境精度证据时保留原始收据。切回现任执行第 0、8 号样本快检。原生 TTFT 基线仅在受信环境身份可证明且无漂移时复用，接近上限或证据缺失时重新测量。

可信控制器先产生候选和冻结合同，再通过唯一机池客户端预约。可在活动目录下 `ready/NNNNN.json` 预置同一父版本下已经审查的附加候选列表，N 为起始轮次。所有补丁都重新检查，不拼接不同尝试的性能数据。资格分级时需要独立的可复用证据；缺失时升级为完整验证。热切换异常隔离，禁止用冷启动掩盖精度错误。

诊断准入必须先使用完整独立冷 A/B、常驻 ABBA 和原生对照。此组不产生候选晋级。请核对真实环境、制品和合同后再启动新活动。端到端预算沿用已有项目与计费前缀。
