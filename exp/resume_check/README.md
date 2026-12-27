# 在 CPU 上验证 Action-Q 断点恢复

从发布的 V7 `aux_policy_bc/best.pt` 热启动一个 AutoStoneNet，检验本次训练写出的 `last.pt` 能否精确续训。该成员使用检查点内嵌词表。两步实验只验证训练和恢复流程，不能衡量棋力。

## 复跑

在仓库根目录使用已有的 Python、CPU PyTorch、NumPy 和 .NET 10 环境。将 `POLICY` 设为上述权重路径，`ENGINE` 设为已验证的 `Experiment.dll` 路径，`RUN` 设为本地忽略目录或仓库外的新目录。采集时可用 `--dotnet` 指定 .NET 可执行文件。两条命令都要求目标目录尚不存在。

~~~sh
python -B exp/resume_check/rollouts.py --init "$POLICY" --worker "$ENGINE" --out "$RUN/pairs"
python -B exp/resume_check/verify.py --init "$POLICY" --data "$RUN/pairs" --out "$RUN/check"
~~~

已有采集目录时可直接运行第二条命令并更换输出目录。不要提交轨迹、清单、日志或检查点。独立的输入校验与状态比较测试无需下载模型。

~~~sh
python -B -m unittest discover -s exp/resume_check -v
~~~

## 如何判读

- 采集器在回环地址启动单模型服务，直接调用同步 JSONL 自博弈。两组开发种子各跑两席。训练只读取 `train.jsonl`，`probe.jsonl` 的第一席用于固定输入比较。采集清单记录引擎、牌池、模型与两份轨迹的 SHA-256。重载前重新计算模型和轨迹摘要。
- 固定 `opp_model=self` 时双方使用相同的搜索配置。原版只报告 `opp_cfg` 时检查该字段，若还提供 `learner_cfg` 则要求两者一致。同步 JSONL 路径关闭异步合批和快速路径，允许省略空的 `v5_hits`，拒绝非零命中。
- 三个独立进程依次运行原训练入口，分别执行连续两步、第一步写完 `last.pt` 后退出、携带原始 `--init` 和 `--resume` 完成第二步。每次均用 CPU FP32、固定总预算两步、每批一局、同步取数、每步保存、零权重衰减。
- 仅当两步都有有效搜索排序对和回合末监督，梯度有限，策略头、价值头、共享主干的指定权重都有非零梯度和更新，且逐步比较通过时，才写出 `verified.json`。比较覆盖实际批次顺序、日志、模型参数和缓冲区、AdamW、调度器、Torch 随机状态、固定输入、合法动作分数与价值输出，数值容差为零。

结论限于同机、相同软件和固定输入。更换模拟器后应重新采集。该实验不覆盖 GPU、异步取数、保存过程中断或从发布权重还原作者的优化器进度。
