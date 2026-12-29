# MegaRSI 集成工程

## P5.5 工程验证

使用具名源码范围、多仓变更集、独立逻辑覆盖及部署证据。新增模型专用代码放在 models/，通用队列分析位于 megakernel/tools/mk-sim。设备操作始终通过独立资源提供者。实验的 progress 参数使用 base、base+on、stagger、stagger+on；原生与候选开关分别记录，默认关闭。没有真实时序时只提供分析假设，不能填入估算性能替代实测。

## P0～P5 开发版

`3rdparty/HybridRSI` 承担通用控制、状态、回放和看板，项目保留适配器、GLM 固定基准和受保护验收。已有模型路由保持不变。新模型自动适配保留入口，**未验证**。实机性能影响、正式切换与对外发布均需后续验收。

| 位置 | 内容 |
| --- | --- |
| `configs/glm54/`、`catalog/`、`recipes/` | 具名依赖、工作负载、基线目录、步骤和约束 |
| `adapters/glm54/` | 模型接入、角色上下文、项目特有的执行阶段、验证和异步进度 |
| `adapters/resources/` | 独立昇腾机池的命令入口与只读收据兼容层 |
| `tools/glm54_rsi/` | 与旧调用方兼容的脚本、受信 Git 和部署检查入口 |
| `benchmarks/glm54/` | 独立的精度、整图、热切换和性能审计 |
| `out/` | 仅本地的历史、报告和临时运行数据，Git 忽略 |

## 本机使用

安装固定的框架版本后可运行以下命令。在独立的本机私有目录中存放数据。

```sh
python -m pip install ./3rdparty/HybridRSI
python -m hybridrsi campaign import --history out/optimization_history.jsonl --dest out/review
python -m hybridrsi campaign replay --run out/review --no-dispatch
python -m hybridrsi dashboard export --run out/review --out out/dashboard.html
python -m hybridrsi dashboard serve --run out/review
```

要重建旧实例后续判决，导入时提供只读的 `--source LEGACY`、`--bundles DIR` 和 `--paused`。未提供后续原始证据时，报告只到历史快照的截止点。详见 [框架运行指南](3rdparty/HybridRSI/CAMPAIGNS.md)。

## 独立机池与现场环境

父仓以 Git 子模块锁定 npu-pool-monitor 源码，严禁复制其私有状态。履行设备任务时继续使用控制机独立部署的唯一客户端。使用本地配置的 pool 字段或进程变量 `MEGAINFER_POOL_CLIENT` 绑定实际安装的 PowerShell 入口。状态根使用对应的 `NPU_POOL_STATE_DIR` 或部署目录的默认私有目录。启动前核对服务标识、工作目录和状态目录指纹。没有凭据、服务不匹配或历史账本不一致时先核对，不创建空池、不另启服务。所有占卡动作都须如实申报机时并由外部机池调度。

## 迁移与回退

先对旧归档、发布版及暂停运行副本分别建档。旧 C0 七个 Git 对象保持不变，新版本增加一项只读工具依赖。不能将旧 checkpoint 与新发布版的制品混合使用。只在新的受信运行目录中启用控制器，旧目录保持暂停。新版本在同组对照与冷恢复通过前不接管原任务，回退时保留最新账本、候选和已确认收据。

`python tools/glm54_rsi/tests.py` 和 `python tools/glm54_rsi/test_progress.py` 为纯 CPU 测试。性能数据来自官方客户端，观测回调只处理正式请求完成通知，缺失时按未知处理。实际测量等价性与开销尚未进行设备验证。
