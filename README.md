
# 协作可塑性实验

**[MEAL 原版三人 MPE 验收与统计说明](MPE.md)** · 先比较冻结、旧图续练、新图训练、从头训练。包含分工与导航的配对分析。独立入口 `scripts/mpe.sh`，不使用厨房训练配置。

**[双人和三人订单厨房的服务器指令](ORDERS.md)** · 原版 Test-Time Simple、三人扩展、图标反转与冻结分支使用单独入口 `scripts/orders.sh`。

**多场景长序列使用前 19 张历史厨房与第 20 张 V2 共同考场。** 历史图包含独立灶台、共享厨房、单台传料和两段接力四类。三套独立 PPO 网络与各自的优化器一路延续。H20 先练甲，随后在相同厨房切乙。V2 中 A、B 同时出发，各自只能看到自己的托盘状态。甲、乙的默认清洗时长分别为 16、2 与 2、16 步。

## 先验收一张厨房

先运行规则检查，再单独训练甲。以下命令在服务器项目根目录执行。单独训练的命令没有启动乙的任何分支。

~~~bash
conda activate meal
cd ~/coordination_plasticity
GPU=3 bash scripts/server.sh check --config configs/v2_pilot.json --out results/v2_kitchen
GPU=3 bash scripts/server.sh plan --pilot-only --config configs/v2_pilot.json --seeds 0 --out results/v2_kitchen
GPU=3 bash scripts/server.sh run --pilot-only --config configs/v2_pilot.json --seeds 0 --out results/v2_kitchen
~~~

- **规则检查**的 `audit/summary.csv` 比较 8 种固定脚本在甲乙的表现。每种运行 128 局，每局 400 步。另给 4 种托盘状态各 25 次标准交接机会，独立看 40 步内的交接。脚本直接读取模拟器状态，不能据此判断 IPPO 会学到什么。`audit/contrasts.csv` 同时保留持平或落后的比较。
- **单图预实验**看 `seed0/short/history/01_alpha/pilot.csv`。每行独立评测 128 局，各检查点复用相同的评测随机数。先看每局送汤均值 `soups`、至少送出一份的对局占比 `any_soup_rate`、平均交接步数 `mean_completed_steps` 与平均清洗步数 `mean_cleaning_steps`。交接用时只统计下锅成功的样本，要一起看进入交接的次数和下锅次数。两份达标率 `orders_met_rate` 只检查基本能力，固定上台也可能达标。
- **全零时定位**。依序查看取料 `onion_taken`、回中进入交接 `started`、首次放料 `first_placed`、取走 `accepted`、下锅 `loaded`、煮熟 `pots_ready`、装汤 `pots_plated`。这些值是全部评测局的事件总数。C 可提前取盘。`conflict_fast_rate` 分母包括所有双方托盘不一致的交接，未取走也计入分母。没有冲突时留空。互通柜允许异端取放，该字段只适合解读独立双台。
- 训练行的 `take/start/put/recv/load/plate/useful/scoop/serve` 为该打印区间累计次数。`plate` 统计全部取盘次数，`useful` 只统计锅中已有食材时的取盘次数。对应 CSV 中的 `plate_taken` 和 `useful_plate`。辅助奖励归零后仍记录这些事件。每个 `log/u*.json` 的 `interval_events` 保存对应区间，顶层同名事件仅为最后一次更新。`[pilot]` 行为冻结策略的评测数据。汇总随评测点写入，单练甲不用执行 report。
- 每个评测点同时保存权重、Adam、环境和随机数。正常中断后重跑同一命令可以续跑。决定进入五分支时，用相同代码、配置、种子和输出路径，将 `--pilot-only` 换为 `--history short` 即可复用甲的终点。甲单独结束时不会写入五分支完成标记。

### 规则和参数的依据

地图仍是三条通道、两个等距交接台。A 自己的操作权限图标示当前出料口，B 和 C 看不到 A 本轮取料位置。双方从中央同时出发，谁都可以先走，也都能走上下两侧。托盘不匹配会花时间，选错仍然能交接。甲中错用 A 的托盘代价高，乙中错用 B 的托盘代价高。16 步是本项目的对照设置，改为 `slow_clean: 8` 可单独比较旧清洗时间。

V2 默认采用 `"reward_mode": "meal"`。以下是辅助奖励系数为 1 时的分值，三人共享。历史厨房的原有奖励保持不变。

| 事件 | 初始辅助分 | 常驻任务分 |
|---|---:|---:|
| A 取洋葱、带回中央、放到交接台，B 接走洋葱 | 0 | 0 |
| B 将一颗洋葱放入锅中 | +3 | 0 |
| C 空锅时拿盘 | 0 | 0 |
| C 在锅中已有洋葱时拿盘 | +3 | 0 |
| C 装汤 | +5 | 0 |
| C 送出一份汤 | 0 | +20 |

[MEAL 的取盘判定](https://github.com/TTomilin/MEAL/blob/main/meal/env/overcooked/overcooked_env.py)考虑非空锅数和手中、台上的空盘。V2 只有一口锅，只有 C 能拿盘，交接台只放洋葱，因此 C 空手取盘时只需检查锅中是否已有食材。同一步中先结算 B 下锅，再结算 C 取盘，两项可以同时得分。空锅提前拿盘不补发奖励。评测只计实际送汤。

要复查上一版，改为 `"reward_mode": "progress"`，取料、回中、首次放台、接走、取盘各加 1 分，下锅加 3 分，装汤加 5 分。`"reward_mode": "basic"` 只保留下锅和装汤辅助分。旧配置中的 `progress_rewards` 为 true 或 false 分别对应这两种设置。两种配置键只保留一个。设 `"shaping": 0` 可关闭所有辅助奖励。比较各版本时，用相同种子分别从头训练，配置指纹会区分结果目录。

`configs/v2_pilot.json` 专用于单图参数校准。每段 610 次更新，每次 64 个环境各 256 步，共 9,994,240 个联合环境步。每轮 4 个 epoch，每个 epoch 16 个小批。学习率从 0.0005 按每段更新进度线性下降，末轮为初始值的 1/610。辅助奖励按每轮开始时已采集的环境步数计算，约 500 万步归零，第 307 次更新起完全关闭。跨检查点不重启衰减。每次切换任务重新开始该段的学习率和奖励时间表。默认短检查、七项实验的旧预算和 smoke 的步数没有放大，切勿将它们当成这份预实验配置。

批量与优化参数参考 [JaxMARL 表 6](https://papers.nips.cc/paper_files/paper/2024/file/5aee125f052c90e326dcf6f380df94f6-Paper-Datasets_and_Benchmarks_Track.pdf#page=25)，预算和辅助奖励时长参考 [OvercookedV2 表 4](https://arxiv.org/pdf/2503.17821#page=28)，共享中间奖励参考 [MEAL 附录 N](https://raw.githubusercontent.com/mlresearch/v306/main/assets/tomilin26a/tomilin26a.pdf#page=30)。托盘机制、清洗时间以及达标线由本项目设置。脚本表现与学习结果分开报告。

[本地规则检查的 32 行结果](verification/v2_tray_check.csv) 覆盖两种清洗时间、甲乙和八个脚本。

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
