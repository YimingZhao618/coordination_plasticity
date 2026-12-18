
# 协作可塑性实验

**多场景长序列使用前 19 张历史厨房与第 20 张 V2 共同考场。** 历史图包含独立灶台、共享厨房、单台传料和两段接力四类。三套独立 PPO 网络与各自的优化器一路延续。H20 先练甲，随后在相同厨房切乙。V2 中 A、B 同时出发，各自只能看到自己的托盘状态。甲、乙的清洗时长分别为 8、2 与 2、8 步。

## 七项实验

| 实验 | 实现 |
|---|---|
| 一 · 新规则适应 | S/M/L/R 和历史分块复核，从逐阶段存档进入 H20。比较进入乙共同学习、留在甲继续训练和从头学乙。保存进入 H20 前后表现、学习曲线、达标时间及旧图回访 |
| 二 · 个人技能 | A 放到远台或近台，B 从远台或近台取料下锅，C 按熟前或熟后要求拿盘送餐。所有测验从 H20 存档另起，环境对成功只给 1 分。输出基本操作、个体曲线、错选与成功耗时 |
| 三 · 单练与合练 | 训练 I-A、I-B、I-C 和原队合练，计算 D。保留原队冻结五分支与只让脚本负责送餐的 AB 分支。可选用独立校准的冻结学习策略替换脚本搭档 |
| 四 · 单练后重组 | 每个检查点从 I-A/I-B/I-C 各取实际学过的成员，同一批开局冻结评测 F。检查第 0 次重组与共同学习起点一致 |
| 五 · 强弱依赖 | 在 H20 前从同一学习器分支，比较独立双台和互通柜。在互通柜中分别结算实际放料侧与取料侧的托盘时长，输出 K |
| 六 · 交接过程 | 保存首次移动、首次到台、最终取料、冲突快台、改道、补救、时间窗口、汤熟到装汤以及初始方向干预结果。CPL 按 V2 方案暂停 |
| 七 · 单图历史 | 同一张 V2 上比较甲 1 段与甲 20 段后的首次迁移，以及集中和交替后重学乙。每条历史均跑原队冻结五分支。用 100 次同条件重复确定旧选台偏好，支持甲乙对调 |

报表还记录参数与优化器校验值、FAU、基于近 16 次更新的梯度活动、旧能力下降和八种新旧网络组合。D、K 分别保留达标率 AUC 与平均送汤 AUC。弱依赖组若本身没有适应空间，K 需要结合曲线解释。

## 环境和验收

服务器可沿用支持 GPU 的 conda `meal` 环境。本地验证使用 Python 3.12、JAX 0.6.2、Flax 与 Optax，版本见 `requirements.txt`。

~~~bash
conda activate meal

# 规则脚本验收 19 张历史图和 V2
GPU=2 bash scripts/server.sh check --suite --config configs/full_smoke.json

# 小预算验证长序列、六项对照和单图实验七
GPU=2 bash scripts/server.sh run --suite --experiment-seven --config configs/full_smoke.json
bash scripts/server.sh report --suite --experiment-seven --config configs/full_smoke.json
~~~

`full_smoke.json` 每张历史图只更新一次。训练分数仅用于检查数据流、存档和统计。规则脚本能送出汤，仍需正式数据判断 IPPO 能否在计划预算内学好。

## 查看预算和启动选项

以下为正式配置示例。运行前可用同样参数执行 `plan`。

~~~bash
bash scripts/server.sh plan --suite --experiment-seven --config configs/v2_formal.json --seeds 100

GPU=2 bash scripts/server.sh run --suite --experiment-seven --config configs/v2_formal.json --seeds 100
bash scripts/server.sh report --suite --experiment-seven --config configs/v2_formal.json --seeds 100
~~~

- `--suite` 开启多场景实验一至六，默认组别是 `S M L R L_blocked`。用 `--groups S L` 可缩小运行范围。
- `--experiment-seven` 跑同一张 V2 上的四种历史。它可以独立执行，也可以与 `--suite` 同时执行。只跑一个历史用 `--history short` 等选项。用 `--swap-roles --experiment-seven` 单独运行甲乙对调的复核。
- `--suite --setups main pot_up pot_down_swap reverse` 增加两张复核厨房和反向切换。每套考场都从同一前序存档进入，也有对应的互通柜对照。
- `calibrate --suite` 用配置里的独立种子训练能完成目标任务的队伍。通过达标率检查后，`run --suite --real-helpers` 加入两套已冻结的学习搭档。脚本与真策略对照分别输出。
- 将配置中 `shaping` 设为 0 可复核去掉辅助奖励的版本。每段训练步数、评测点和正式种子可以在 JSON 中覆盖。

## 检查点和输出

相同配置、代码与输出路径支持从检查点续跑。每个种子独立加锁。历史目录中的 `boundary.json` 保存每段进入和结束时三名成员的参数与优化器校验值，H20 的进入值会与 H19 结束值核对。每个学习分支的 `hashes.json` 检查冻结成员。

多场景报告位于 `results/v2_<指纹>/multi/`，包括 `curves.csv`、`scores.csv`、`personal_scores.csv`、`entry_and_forgetting.csv`、`paired_D_K.csv` 和配对区间表。旧图逐张回访、交接、方向干预、FAU 和梯度活动文件保存在对应组与检查点下。单图实验七在同一结果根目录下独立存放，汇总为 `within_history.csv`、`history_contrasts.csv`、区间表和逐组 `habit.csv`。

本版用统一的 7×9 空间观察，旧先行版与早期 V2 向量观察的存档形状不同。当前结果目录按代码与配置指纹区分。旧项目入口仍可通过 `python -m coordlab legacy plan --config configs/pilot.json` 查看。
