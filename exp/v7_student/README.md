# V7 冻结教师与单模型小样

该实验只读本地检查点和公开视角的引擎记录。它不会修改搜索、启用线上服务或把学生接入正式对战。样本、权重、运行日志和结果均留在本地。以下命令从仓库根目录执行，使用已校验的 V7 发布包及其词表。也可用 `HEARTHPILOT_WORK_ROOT` 指向包含 `checkpoints/v7` 的目录。

## 采样

若已经有匹配规则版本的 `autostone-rollout` 记录，可直接使用。确认引擎汇总零错误，预期种子和两席均完整，训练与留出使用不同种子。每个文件使用 `group_k=1 record=1 include_privileged=0`，每个种子两局。仅使用小于 7000000 且避开 `exp/v62/protected_seeds.py` 所列区间的开发种子。

下面给出低成本的独立采样示例。先用一个终端启动本机单模型采样服务，在另一个终端运行两条引擎命令。替换 DLL、牌池和种子即可验证修正规则后的新样本。先创建输出目录并选用新文件名。

```sh
python exp/autostone_gpu_server.py --device cpu --port 8765 --ckpt0 checkpoints/v7/aux_policy_bc/best.pt

dotnet exp/bin/Release/net10.0/Experiment.dll autostone-rollout model=gpu:127.0.0.1:8765/0 opp_model=self workers=1 group_k=1 record=1 include_privileged=0 seeds=1 first=6915150 search_mode=gumbel rollout_k=1 gumbel_m=1 mull_draws=4 temp=0 mull_temp=0 deterministic_search=1 decks=exp/standard-decks-legend18.json out=runs/student/train.jsonl
dotnet exp/bin/Release/net10.0/Experiment.dll autostone-rollout model=gpu:127.0.0.1:8765/0 opp_model=self workers=1 group_k=1 record=1 include_privileged=0 seeds=1 first=6915151 search_mode=gumbel rollout_k=1 gumbel_m=1 mull_draws=4 temp=0 mull_temp=0 deterministic_search=1 decks=exp/standard-decks-legend18.json out=runs/student/validation.jsonl
```

K1 只负责产生观测和引擎给出的合法候选。全部标签由冻结 S8 在这些观测上重新计算。该样本分布不能代表 S8 搜索自博弈或正式评测。

## 打分与训练

```sh
python -m exp.v7_student.teacher --train runs/student/train.jsonl --validation runs/student/validation.jsonl --out runs/student/targets.pt --device cpu --per-game 8 --batch-size 16 --graph-shape 16 53
python -m exp.v7_student.student --data runs/student/targets.pt --out runs/student/student.pt --steps 2 --seed 17
python -m exp.v7_student.student --data runs/student/targets.pt --evaluate runs/student/student.pt
```

教师校验八份权重和词表，使用原 `MixedWorker.predict`。按局、按请求类型只取前 `--per-game` 条，按原顺序保留全部合法候选，历史只取同席事件游标前最近 256 条。数值特征、动作指针、词表、EOT 掩码和 V622 历史长度沿用原编码。采样时的分数、选择、胜负、种子与对手身份不进入网络。训练和留出数据分别存放，种子仅用于隔离检查。

| 请求 | 教师来源 | 学生监督 |
| --- | --- | --- |
| `Steps`，操作码 3 | S8 融合策略及随策略返回的价值 | 合法动作上教师到学生的 KL，另拟合策略价值头 |
| `Turn0Samples`，操作码 2 | 由原 Turn0 判定选择的开局估值 | 开局价值头 |
| `EotSamples`，操作码 2 | 常规纯估值，这里取非终局回合结束状态 | 常规价值头 |

学生沿用 V622 读卡器结构，主干为 4 层、宽 192、3 头、前馈宽 512。策略直接拟合融合后的输出，不再乘成员缩放。三个价值头分别最小化原始 logit 均方误差和 sigmoid 软目标交叉熵。每步遍历训练批次，检查梯度和实际更新。保存后严格重载，对比所有参数、缓冲与留出输出。该快照只保存推理所需的模型及校验信息，不支持优化器续训。独立验证时用新记录重新打分，然后用 `--evaluate` 对新文件的留出部分评分。

## 图重放与回归

省略 `--graph-shape` 时仅执行原路径。提供一个或多个 `--graph-shape B T` 时，在同一份冻结模型上额外跑一次对照，检查逐成员和融合后的输出以及非法位。B 和 T 是排序后实际批量和序列宽度，输出会列出各批形状。关闭行缓存以确保两次都经过模型。CPU 为 FP32，CUDA 按混合服务默认使用 V62 BF16、辅助模型 FP32。仅在冻结、单推理线程且固定注意力后端时使用 `graphs.game_graphs`。

只捕获数值投影之后至最终 RMSNorm 的对局主干。不同成员、流、设备、精度和掩码状态隔离，默认最多保留 12 张图。图持有旋转位置编码的视图，缓存键同时检查地址、形状、步幅和类型。退出作用域后还原原模块。CPU、未列出的形状、超出图数量上限等情况走原计算。捕获异常或结果不一致会中止检查。教师导出时包含校验与同步的耗时仅作诊断。

### 等负载微基准

单独用冻结 base 成员的 FP32 对局主干测量图重放，两个路径共用相同的真实输入。需要训练部分存在两批同形异值的策略请求及另一批异形请求。小样批数不足时，增大教师的 `--per-game`，或减小 `--batch-size` 后重新导出。

```sh
python -m exp.v7_student.benchmark --data runs/student/targets.pt --device cpu
python -m exp.v7_student.benchmark --data runs/student/targets.pt --device cuda
```

先用完整前向取得主干输入。每轮按 A、B、C、A 回放，A 与 B 同形异值，C 触发回退。首轮计入捕获、预热和首次比对，之后两路径各预热一轮，再交替先后顺序。逐批测同步墙钟时间，计入静态缓冲区复制和回退。检查主干、原始策略与价值输出在同一设备上零容差一致。CUDA 模式最多捕获一张图，PyTorch 分配器上限为显存的八分之一。该结果不含读卡、编码、完整 S8 融合与搜索，不能外推整局吞吐。

### 回归测试

默认运行无需外部快照的损失、掩码与缓存契约测试。另将环境变量 `V7_ROLLOUT`、`V7_TARGETS` 和 `V7_STUDENT` 分别设为一份采样 JSONL、教师输出和对应学生快照路径即可运行集成测试。可更换 `V7_ROLLOUT` 分别核对两组编码。缺少本地输入或 CUDA 的集成测试将跳过。

```sh
python -m unittest -v exp.v7_student.test_student
```
