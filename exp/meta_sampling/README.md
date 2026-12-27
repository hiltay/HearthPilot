# 标准牌池与 HSGuru 离线分层

从仓库根目录运行，需 Python 3.11 标准库。工具只读本地文件。模拟器校验使用与实验相同的 Experiment 构建。下面用已创建的 `runs/` 保存私有输入和结果，输出文件须为新文件。

```sh
python -m unittest discover -s exp/meta_sampling
python -m exp.meta_sampling prepare runs/pool.json runs/request.json
dotnet exp/bin/Release/net10.0/Experiment.dll validate-decks runs/request.json > runs/validation.json
python -m exp.meta_sampling plan runs/pool.json runs/validation.json runs/snapshot.json runs/config.json runs/plan.json
python -m exp.meta_sampling score runs/plan.json runs/games.jsonl runs/score.json --split final
```

## 输入

`pool.json` 是有序的「标签 → 标准 v1 牌码」对象，标签须唯一。先逐码解码、回编并检查备牌归属，再核对模拟器按原序逐项返回的结果。缺行、错序、导入失败均拒绝，须检查返回的具体错误。身份键使用模拟器归一的英雄职业、含伙伴的主牌 ID 与数量、按归属和卡牌 DBF 计数的备牌。实际运行保留原码和槽序。

`snapshot.json` 只放一份获准使用的 HSGuru 快照。每行给出流派标识与**全环境小数份额**，保留表外余量。以下输入均为合成示例。

```json
{
  "source":"HSGuru", "format":"standard", "rank":"tier",
  "patch":"1.2.3", "build":99, "window":"w", "captured":"2020-01-01T01:00:00Z",
  "rows":[{"id":"B","share":"0.30"},{"id":"C","share":"0.20"},{"id":"F","share":"0.10"}]
}
```

`config.json` 显式映射本地牌名。把同一流派的不同构筑映射到同一标识。只用于探索的对手用 `local:` 前缀。可在 `splits` 下增加同结构的 `tune`。

```json
{
  "pool":{"source":"local","rank":"local","format":"standard","patch":"1.2.3","build":99,
          "window":"w","captured":"2020-01-01T01:00:00Z"},
  "target":{"format":"standard","rank":"tier","patch":"1.2.3","build":99,"window":"w"},
  "rules_verified":true, "mapping_verified":true,
  "near":1, "exploration":"0.2", "exclude":"1-2,5",
  "mapping":{"a":"A","b":"B","c":"C","d":"local:X","e":"E","f":"B","g":"F"},
  "splits":{
    "train":{"primary":"a","opponents":["b","c","d"],"count":30,"first":0,"stop":500},
    "final":{"primary":"e","opponents":["f","g"],"count":20,"first":500,"stop":1000}
  }
}
```

- 每份输入只对应一个来源和一个统计窗口。自建无段位牌池用 `local/local`，有段位的牌池须匹配目标段位和窗口。未知补丁、构建、窗口或采集时间填 `null`。未核实热修复、卡牌实现、备牌回读及规则时，保留 `rules_verified=false`。流派映射未经复核时保留 `mapping_verified=false`。两项均由实验者确认。模拟器导入成功只证明它能接受该构筑。
- 任一版本不明确、关键信息不一致、缺训练或终评分区等情况只输出候选配额与 `candidate_reasons`，不发种子。跨赛制、跨段位、跨分区冲突直接报错。每次实验冻结源文件、校验结果、配置和引擎版本。清单记录四份输入文件的 SHA-256。
- 在整个牌池上按职业与主牌多重集分组。两边各自多出的张数取较大值，小于等于 `near`（默认 3）即连接，按传递闭包隔离。相同主牌的备牌变体同组。己方与对手都检查构筑、变体和无序流派对。每个分区独占一个开发种子半开区间，限制在 [0, 7000000) 内，自动跳过上游保护段。用 `exclude` 列出已用或另行封存的种子及闭区间。

## 调度与解释

每个分区指定一套己方牌。预算 `count` 按种子组计，每组两席。训练将已选对手原始份额归一后混入均匀探索份额（默认 20%，设为 1 可做等权对照）。按最大余数法分配，训练保证各层至少一组，同层去重后均分。预算不足则报错。调参与终评按原始份额比例分配。示例中训练三层分别为 16、12、2 组，终评两层为 15、5 组，终评覆盖 40%。

将单个分区的 `options` 作为逐项 `key=value` 参数交给 `autostone-rollout`，另给 `decks=` 原牌池、模型、搜索参数和独立的 `out=`。保存 JSONL。采用 `deck_schedule=balanced`、单一 `primary_deck`、`group_k=1`、`swap_decks=0`、`include_privileged=0`，不要叠加 `seeds` 或改动牌池顺序。沿用上游将“防战”置首的排序。清单只供调度和核验，种子、对手真实构筑和事后分类严禁作为策略输入。单独封存终评清单，调参只取开发分区。

这里隔离的是实际排入对局的组合。上游 `AutoRun` 会将整个输入池交给 `InstallPool`。如果搜索用该池推断对手构筑，还需独立核查候选字典与特征可见性。`seen` 只表示该流派是否排入本次训练，无法证明历史模型从未见过它。

`score` 逐组核对种子、牌名、席位和赢家，重复或错配即报错。缺席组列入 `missing_seats`，查清原因前仅作诊断。胜平负按 1、0.5、0 计，先平均双席再平均层内完整组。报告各层组数、是否训练已见、等权分和以实际有完整组的原始份额加权的条件分。覆盖为零时条件分为空。换席不保证换先手，实际先手须另行记录。比较采样方案时固定终评清单与训练预算，独立复验差值。候选覆盖率不能证明棋力改善。
