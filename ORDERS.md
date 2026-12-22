# 订单厨房的双人验证与三人扩展

**当前默认是论文式 CNN+GRU Self-Play。** 本文的前半部分介绍新版本，原 MLP 实验仍可通过旧配置查阅。

第一批先看两种订单能否都做对，再看只反转图标时，冻结团队的首单表现是否变化。两人、三人分开训练。每种人数下的甲、乙分别从同一种子初始化，后续加 `--switch` 才会从已学的团队出发训练另一条规则。

## 怎么启动

在服务器项目根目录使用现有 meal 环境。先复核原版双人甲，每个种子执行 29,949,952 联合环境步。脚本使用 GPU 3，进度以小时计，输出同时写入日志。

~~~bash
cd ~/coordination_plasticity
conda activate meal
export GPU=3
bash scripts/orders.sh check &&
bash scripts/orders.sh smoke &&
bash scripts/orders.sh run --members 2 --task alpha --seeds 0 1 2
~~~

原论文表 2 的 Test Time Simple Self-Play 得分为 145 ± 22，使用十个种子和每组 500 局评测。这里用三个种子先判断可学习性，确认后可以补足 3 到 9 号种子。双人甲保留原环境中的观察、地图、动作、随机初始位置与原奖励规则。乙额外反转订单牌显示。

~~~bash
bash scripts/orders.sh run --members 2 --task alpha --seeds 3 4 5 6 7 8 9
bash scripts/orders.sh report --members 2 --task alpha --seeds 0 1 2 3 4 5 6 7 8 9
~~~

继续验证双人乙及三人甲乙。

~~~bash
bash scripts/orders.sh run --members 2 --task beta --seeds 0 1 2 &&
bash scripts/orders.sh run --members 3 --task both --seeds 0 1 2
~~~

- 默认配置 `configs/orders_rnn.json`，256 个环境、每次 256 步、457 次更新，四轮 PPO 更新、64 个序列 minibatch。
- 正式适应阶段默认在 160 个更新位置评测，每点 500 局。历史阶段使用原有评测频率。旧 16 点运行的复现或续训须显式指定 `--config configs/orders_rnn_16.json`。
- `check` 逐一验证两个地图的脚本可行性。`smoke` 使用两次更新的 `configs/orders_rnn_smoke.json`，运行双人冻结分支和三人 19 张历史图加 H20 的全部冻结分支。
- 同一命令可从已保存评测点恢复，包含 GRU 隐状态、环境、随机数、权重和 Adam 状态。不同配置和代码指纹会创建不同结果目录。
- 旧 MLP 配置仍可用 `--config configs/orders.json` 选择。新版默认共享策略，增加 `--policy independent` 可让每名成员使用独立网络，便于后续做参数共享对照。

### 已完成的短历史组和重复组怎样补评

已有逐局记录可在 CPU 上直接汇总。以下命令按各自的结果目录读取已完成的五分支，适用于原 16 点和新 160 点记录。

```bash
python -m coordlab.history_comparison --root results/orders/v2_orders_rnn_eb0827b32835/team3_c7eb201ad523 --history short repeat --seeds 0 --behavior
python -m coordlab.history_comparison --root results/orders/v2_orders_rnn_e936ce3fafd6/team3_c7eb201ad523 --history H20_L --seeds 0 --behavior
```

`history_behavior_*.csv` 每行对应一个分支的一个检查点。固定开局比例 `fixed_opening` 以有送餐的局为分母，配合 `no_delivery_count` 查看。首次送错后第二次就送对的比例 `correction_rate` 包含首错后未再送餐的局。后续正确率 `later_accuracy` 只计每局首次送对以后的送餐。比例取 0～1，分母为零时留空。

`history_diagnostics_*.csv` 包含首单正确率、全程送餐正确率、净回报和正确送汤数的 AUC。全程正确率按每个评测点送对份数除以所有送餐份数计算。整批未送餐时跳过该内部点，起点或终点缺失则相应 AUC 留空。跨目录比较时对齐种子、切换方向和分支，统一使用 `*_auc_original16`。同一条曲线的 `*_auc` 使用全部实测点。

### 怎样从旧历史终点重新采集更密的适应曲线

以下命令从项目根目录执行。先把原历史阶段复制到按新配置生成的独立结果目录，再从同一个切换起点重跑适应分支。每个方向用各自的订单规则作为 `--task`。下例为 seed 0 的甲→乙，乙→甲使用 `beta`。

```bash
OLD=results/orders/v2_orders_rnn_eb0827b32835/team3_c7eb201ad523
for h in short repeat; do
  python -m coordlab.prepare_dense --root "$OLD" --history "$h" --task alpha --seeds 0 || break
  GPU=0 bash scripts/orders.sh run --members 3 --history "$h" --switch --task alpha --seeds 0 || break
done
```

训练日志的 `Output` 给出新结果目录。当前版本为 `results/orders/v2_orders_rnn_e936ce3fafd6/team3_c7eb201ad523`。交叉评测和重组命令也要传这个新目录；已有 16 点实验的诊断仍传旧目录。两侧密集分支完成后运行

```bash
NEW=results/orders/v2_orders_rnn_e936ce3fafd6/team3_c7eb201ad523
python -m coordlab.history_comparison --root "$NEW" --history short repeat --task both --seeds 0
```

`history_diagnostics_*.csv` 逐分支给出全网格实测 AUC、同一条曲线上原 16 个点的 AUC 及两者的差。首单正确率 AUC 取值 0～1。配对表的 `D_mean_auc_pp` 和 `D_mean_auc_original16_pp` 使用百分点。对同一条新轨迹抽取 16 点，可以估计采样密度对这个种子结果的影响。重新训练可能产生轨迹差异，比较密度时使用同一次运行的两种积分。


### 与原版 IPPO 的对齐

| 项目 | 当前 CNN+GRU 版本 |
|---|---|
| 策略和价值 | 共享 CNN、LayerNorm、GRU，随后独立 actor 与 critic 输出头 |
| 卷积 | 三层 1×1 卷积，通道 128、128、8，再三层 3×3 卷积，通道 16、32、32 |
| 全连接及 GRU | 128，ReLU |
| 观察 | 原生 5×5×39 局部观察，双人和三人一致 |
| 参数共享 | 甲乙从头自博弈默认共享权重，GRU 状态按成员和环境分开 |
| 优化 | 5% warmup 后 cosine decay，LR 0.00025，梯度裁剪 0.25，Adam eps 1e-5 |
| PPO | gamma 0.99、GAE 0.95、clip 0.2、entropy 0.01、value loss coefficient 0.5 |
| 奖励 | 原环境的团队交付分 + 每名成员自己的 auxiliary reward；15M 步线性衰减 |
| 评测 | 每检查点 500 局、400 步，实际送对和送错的净分 |
| 序列更新 | 每个 minibatch 按完整 256 步轨迹采样，训练用动作前的重置信号，GAE 用动作后的终止信号 |

冻结分支前，把共享模型的完全相同权重复制为各玩家的独立模型。所有分支从相同权重和按默认规则重置的 Adam 状态出发，只更新所选成员。已经冻结的成员依然按自己的观察更新 GRU 隐状态及执行动作。原有脚本和每个分支的参数哈希验证继续可用。三人历史厨房保留既有物理和权限规则，通过原生观察编码向同一 CNN+GRU 输入，它们的原有下锅装盘辅助分改为发给实际操作者。历史厨房和订单厨房的动作均使用 OvercookedV2 的标准动作次序。

## 甲和乙怎样区分

双人采用原图 `test_time_simple`。左边的 A 可以看见订单、移动、摆物，右边的 B 取料、下锅、装盘、送餐。三人版本在原项目 7 × 9 的坐标里划分三个区域。A 看到订单并可以用位置或摆物传递信息，B 取料并下锅，C 拿盘、装汤、送餐。三人都由独立策略控制。只有 A 能接近订单牌。

~~~text
墙 墙 墙 墙 墙 墙 墙
墙 物 墙 0  墙 墙 墙
墙 ·  台 ·  台 ·  盘
墙 ·  台 ·  台 ·  墙
牌 A  台 B  锅 C  墙
墙 ·  台 ·  台 ·  墙
墙 ·  台 ·  台 ·  出
墙 物 墙 1  墙 墙 墙
墙 墙 墙 墙 墙 墙 墙
~~~

示意图使用各区中央的代表位置。每局在各自区域内随机出生，视野半径 2。物为辅助物品 2，只有食材 0 和 1 的三同类配方才能完成订单。A 看到的图标与实际要求在甲中一致，乙中相反。两种订单等概率，送对 +20，送错 −20，正确送餐后重新抽取，仍可能抽到同一种。循环版训练时实际操作者获得该环境原有的个人辅助分，前 1,500 万步线性衰减。评测记录真实交付。

例如订单牌显示 0，甲需要三个 0，乙需要三个 1。若甲团队以把物品摆在上方表达 0，转乙时可以由 A 将物品换到下方，或由 B 改为见上方做 1。这两条解法对验收脚本成立，学出的团队会形成怎样的约定由训练结果决定。

## 结果怎么看

运行结束自动生成 CSV。需要重新读取时使用相同的参数、种子与输出目录。

~~~bash
bash scripts/orders.sh report --members 2 --task both --seeds 0 1 2
bash scripts/orders.sh report --members 3 --task both --seeds 0 1 2
~~~

结果在 `results/orders/<配置指纹>/team人数_代码指纹/`。运行日志的 Output 行给出确切目录。

| 字段或文件 | 怎样读 |
|---|---|
| `soups`、`wrong`、`return_unshaped` | 每局送对数、送错数、净回报。净回报取两者之差乘 20 |
| `first_correct_0`、`first_correct_1` | 按开局真实订单分组，首份餐就送对的局数除以该类全部局数。没送餐也算失败，组内无样本则留空 |
| `no_delivery` | 整局连一次交付都没有的比例 |
| `served_0`、`served_1`、`mixed_dishes` | 所有评测局的两种纯菜和混合菜的交付总次数。用于判断是否一直做同一道菜 |
| `flip_net`、`flip_first` | 每条历史结束后冻结所有人，只反转图标，在相同评测随机数上重测净回报和首单正确率。首单避免后续订单进度分叉的影响 |
| `curve.csv` | 各阶段或分支的逐点评测，循环版每个检查点 500 局、每局 400 步 |
| `u*/episodes.npz` | 每局每步的动作、真实配方、送对送错、首颗入锅食材、A 的位置和指定台面是否有物品。事件字段以 `fields` 为准 |
| `old_task_net` | 适应分支结束时回到上一任务的净回报 |

如果只做一种菜，按两类开局订单分组后，其中一类首单正确率会接近零。若两类成绩都好，冻结后反转图标时首单正确率又下降，说明团队使用了图标相关的信息。后续分析还需结合行为轨迹判断各自的约定。

## 单方与共同适应

先用下列命令查看预算。需要正式进入适应对照时把 plan 改为 run。已有同种子、同配置的历史阶段会被复用。计划中的步数包含已保存的部分。

~~~bash
bash scripts/orders.sh plan --members 2 --task alpha --switch --seeds 0 1 2
bash scripts/orders.sh plan --members 3 --task alpha --switch --seeds 0 1 2
bash scripts/orders.sh plan --members 3 --task alpha --history repeat --switch --seeds 0
bash scripts/orders.sh plan --members 3 --task alpha --group L --switch --seeds 0
~~~

双人分支为冻结、A、B、AB。三人增加 ABC，AB 时 C 使用原队冻结策略。分支都从同一份历史权重开始，默认重置优化器，训练前后逐人核对冻结参数。单图历史支持 short、repeat、blocked、alternating。三人可用原有 S/M/L/R/L_blocked 分组进入 H20，分别串接 0/4/19/19/19 张历史厨房。循环版将三人历史图和订单图统一为原生 5×5×39 局部观察及六动作次序，地图及职责随任务改变。研究同图规则切换时，应从已在订单甲图上练习过的终点开始。原项目的双台交接、储物柜、D/K 报表继续用于原实验。

### 老师提出的两项补充实验

从项目根目录使用 meal 环境。脚本沿用原来的 GPU 选择习惯，运行前自行指定空闲卡。下面的 `--task alpha` 指旧规则为甲，适应目标为乙。换成 `beta` 则方向相反。两项实验只读取原存档，默认写入 `results/adaptation/seed0/`。重复同一条指令会复用已保存的检查点。不要并行写入同一输出目录。

~~~bash
SR=results/orders/v2_orders_rnn_eb0827b32835/team3_c7eb201ad523
L=results/orders/v2_orders_rnn_e936ce3fafd6/team3_c7eb201ad523
~~~

#### 第二项 · 单练困难来自学习者还是冻结搭档？

每个字母分别代表一位成员的训练历史。S 为短历史，R 为同任务重复训练，L 为先经历 19 张不同厨房再学订单厨房。配对名首字母指 A，第二个指 B。默认在同一轮对照中固定短历史 C，另测完整原队作为参照。加 `--c-from other` 可改用 R 或 L 的 C，单独输出。两轮只比较各自内部的差异。

**先评测，暂不更新任何人。** 下面两条命令相互独立。第二条须等 L 组对应方向的 H20 旧规则训练结束，不用等新规则五分支全部完成。

~~~bash
bash scripts/orders.sh adapt cross --root "$SR" --history repeat --task alpha --seed 0 --require-gpu
bash scripts/orders.sh adapt cross --root "$L" --short-root "$SR" --history H20_L --task alpha --seed 0 --require-gpu
~~~

先看对应的 `repeat_alpha/cross_C_short/compatibility.csv` 或 `H20_L_alpha/cross_C_short/compatibility.csv`。每队两行，甲看原有配合，乙看切换后零更新表现。对照两种订单的首单正确率、未送餐率和净回报。若原队表现很好，混队在甲已经失效，就要单独报告旧任务不兼容。若乙起点差异很大，也不能只用后续 AUC 解释学习速度。程序不替研究者划合格线。

**看完兼容性后再选组合。** 每个组合从同一份混队初始状态分别只更新 A、只更新 B。每组四种组合共八个分支，单练期间其余成员的网络和优化器都冻结。以下命令可按实际需要删减配对。

~~~bash
bash scripts/orders.sh adapt cross --root "$SR" --history repeat --task alpha --seed 0 --require-gpu --pairs SS SR RS RR
bash scripts/orders.sh adapt cross --root "$L" --short-root "$SR" --history H20_L --task alpha --seed 0 --require-gpu --pairs SS SL LS LL
~~~

`scores.csv` 给各分支的起点、终点与四项 AUC。`contrasts.csv` 按 after 减 before 统计。比如只练 A 时，SS → RS 只换学习者，SS → SR 只换冻结搭档。只练 B 时两者含义对调。若差异只在特定组合出现，应保留这一条件，不能单独归因于某一方。

#### 第三项 · 团队如何走出固定开局？

第一条只验证存档能否完整恢复。第二条才会启动三条训练分支。

~~~bash
bash scripts/orders.sh adapt fork --root "$SR" --history repeat --task alpha --seed 0 --mark 114 --audit-only
bash scripts/orders.sh adapt fork --root "$SR" --history repeat --task alpha --seed 0 --mark 114 --require-gpu
~~~

取 `repeat_alpha/AB/u00114/state.msgpack`，分别继续只练 A、只练 B、合练 AB。C 始终冻结。三个分支继承同一份模型、Adam、厨房现场、GRU 隐状态和随机数状态。第 115 次更新沿用原学习率和奖励塑形进度，每条续至第 457 次，共增加 343 次更新。可用 `--routes A B` 等单独选择分支。

在 `repeat_alpha/fork_u00114/` 下看 `scores.csv` 以及 `AB/{A,B,AB}/curve.csv`。先检查 `AB/AB/replay.csv` 中合练续跑与原曲线在共同评测点是否接近，`replay.json` 记录终点哈希能否完全复现。设备和计算内核差异可能影响复现。某一单练分支也能恢复，只能说明该成员从这个时点继续调整足以恢复。不能据此认定原合练中只有它起作用。

两项实验采用密集评测。正式预算下跨历史每条 160 个点评测，分叉每条 103 个点（含第 114 次）。按实际更新间隔做梯形积分，再除以所覆盖的区间长度。分叉 AUC 仅覆盖 114–457，不能直接和 0–457 的 AUC 比较。每个点记录首单正确率、全程送餐正确率、净回报、正确送汤数及三项行为诊断。固定开局率只统计有送餐的局，须结合未送餐率和分订单首单正确率一起看。零送餐时全程正确率留空，缺少区间端点时该 AUC 也留空。

### 从 H19 存档开始训练第20张厨房

`--source` 指向原 L 组日志中 `Output` 给出的 `team3_...` 目录。等所选种子和方向的 H19 保存完毕，就可以运行 `check` 校验。它只读取存档。`plan` 会显示要复用的历史步数和本次新训练步数。

```bash
SOURCE=results/orders/v2_orders_rnn_e936ce3fafd6/team3_c7eb201ad523
JAX_PLATFORMS=cpu python -m coordlab.h19_transfer check --source "$SOURCE" --seeds 0 --task alpha
GPU=3 bash scripts/orders.sh transfer plan --source "$SOURCE" --seeds 0 --task alpha --switch
```

把 `plan` 换成 `run` 并加上 `--require-gpu` 即可训练第20张厨房的原规则、切换规则后跑五个分支。省略 `--switch` 时只训练第20张厨房的原规则，并做一次冻结切换测评。换新厨房时用 `--kitchen 模块名:类名`，默认使用现有双订单三人厨房。新类可沿用 `OrderKitchen` 的接口，保持三人、两种订单、甲乙规则及原有观察通道和六个动作的含义。

入口沿用来源实验的配置，继承 H19 的网络和 Adam 状态。新厨房重新初始化环境和逐成员 GRU 隐状态，H20 结束后沿用原五分支的初始化规则。结果写入 `results/h19_transfer`，每个种子和方向的 `history_source.json` 会记录所用历史存档。用相同参数再次运行可从新 H20 的已有检查点继续。查询结果时把 `run` 换成 `report`。

### 单练后重组

从同一历史起点的 A 单练分支取出更新后的 A，从 B 单练分支取出更新后的 B，C 使用历史终点的原策略。将三者组合，在新规则及原规则下分别进行冻结评测。沿用原来的 500 局评测及随机数，不增加训练交互预算。实验可以检查各自成功适应的成员重新组合后能否直接完成任务。

```bash
CUDA_VISIBLE_DEVICES=1 python -m coordlab.recombine \
    --root results/orders/v2_orders_rnn_e936ce3fafd6/team3_c7eb201ad523 \
    --seeds 0 1 2 --task both --require-gpu
```

在 `meal` 环境里运行，根目录取实际训练日志中的 Output 路径。只处理 A 和 B 均已完成的分支，未完成的会显示 Pending。可增加 `--audit-only` 只检查参数和优化器存档。结果位于各组的 `recombined_AB/` 下，`sources.json` 保存来源哈希及每名成员的逐参数比较，两个任务各有一份 `summary.json` 和轨迹文件，根目录另生成重组结果 CSV。这个入口独立于训练程序，因此已有检查点仍能按原指纹续训。

若两人分别适应成功，重组后在新规则上失败而在原规则上恢复，结果与双方分别反转了原有约定的解释一致。还要结合动作轨迹检查实际的信息表达和理解方式，再用不同历史之间的对照考察这种不兼容是否随训练经历发生变化。

### AB 共同学习过程中的交叉评测

读取 AB 合练分支每个已保存的检查点，固定 C 为历史终点策略，并在新任务中使用同一批评测随机数测试三个组合。分别使用当前 A 与旧 B、旧 A 与当前 B、当前 A 与当前 B。这里的当前成员策略均来自同一次 AB 合练及同一个检查点。

```bash
env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false \
python -m coordlab.joint_compatibility \
    --root results/orders/v2_orders_rnn_e936ce3fafd6/team3_c7eb201ad523 \
    --seeds 0 1 2 --task both --require-gpu
```

默认评测配置中的所有已保存检查点。可添加 `--marks 32 48 76` 仅检查指定阶段。每个组合的原始结果保存在组内 `joint_compatibility/uXXXXX/`，汇总 CSV 的 `first_gap` 与 `net_gap` 分别等于两个单方组合中较低的首单正确率、净回报减去当前 AB 组合的对应成绩。只有两条单方组合都进步且共同组合表现更弱时，才有依据讨论更新之间的不兼容。还需观察差距是否持续、是否随训练历史扩大，并逐类核对订单正确率。整个评测利用既存存档，不更新任何模型。

### 完成短历史实验及后续历史对照

在服务器同步新增评测代码后，可以在另一个 tmux 窗口设置以下命令。它等待短历史的六个 `switch_complete.json`，然后在 GPU 1 上完成单练重组、AB 合练逐检查点交叉评测，以及历史汇总。等待期间每分钟检查一次状态，原训练若中断，需要先恢复原任务。

```bash
cd ~/coordination_plasticity
conda activate meal
ROOT=results/orders/v2_orders_rnn_e936ce3fafd6/team3_c7eb201ad523
GPU=1 WAIT_FOR_SWITCH=1 bash scripts/orders_diagnostics.sh "$ROOT" short 0 1 2
```

短历史结束后，先用一个种子检查长历史。下面的三条历史定义已经在原训练程序中实现，保持同一地图、相同适应预算和最终任务，仍运行冻结、A、B、AB、ABC。每条训练命令结束后调用同一诊断脚本。正式增加其他种子前先检查各历史终点是否学会原规则，并比较切换初始成绩。

```bash
GPU=1 bash scripts/orders.sh run --members 3 --task both --switch --history repeat --seeds 0
GPU=1 bash scripts/orders_diagnostics.sh "$ROOT" repeat 0

GPU=1 bash scripts/orders.sh run --members 3 --task both --switch --history blocked --seeds 0
GPU=1 bash scripts/orders_diagnostics.sh "$ROOT" blocked 0

GPU=1 bash scripts/orders.sh run --members 3 --task both --switch --history alternating --seeds 0
GPU=1 bash scripts/orders_diagnostics.sh "$ROOT" alternating 0
```

`history_diagnostics_*.csv` 保存已完成历史的每条分支 AUC、终点，以及逐检查点两条交叉组合都优于共同组合时的差距。`history_paired_differences_*.csv` 只比较相同种子、相同目标规则的短历史与重复训练、交替训练与集中训练。正的单练减合练 AUC 差表示共同适应较慢。历史间的差值为比较组减参考组。诊断未完成时相应字段留空。文件名包含种子、方向和历史组，避免子集汇总覆盖全量汇总。

### 四种订单的扩展验证

保持原三人地图、两种烹饪食材、辅助物品、动作空间、观察维度 (5, 5, 39)、IPPO 网络和奖励规则都相同。原本只有两种纯食材订单，现在增加两种混合食材订单，分别需要三个食材 0、两个 0 一个 1、一个 0 两个 1、三个 1。订单在成功交付后随机刷新。A 可以在四个可见位置放置辅助物品以表达四种订单，实际神经网络自行学习表达和理解方式。

| 变化条件 | 图标 0 对应真实订单 | 图标 1 | 图标 2 | 图标 3 |
| --- | --- | --- | --- | --- |
| 甲（原规则） | 0 | 1 | 2 | 3 |
| 乙（cycle，循环置换） | 1 | 2 | 3 | 0 |
| 乙（partial，两个订单交换） | 3 | 1 | 2 | 0 |

本地规则动作验收对每种变化均检查了 36 个单订单情形。两种条件下，A 单方或 B 单方改变均能正确完成四种订单。固定制作一道菜只对一种订单有效。循环置换中双重补偿会再次失败；部分交换中保留了两种对应关系未变化的订单。因此增加订单数量可以检查现象的适用范围，但置换本身仍可能导致双重补偿，不能据此证明这是所有持续 MARL 任务中的普遍现象。

新代码使用独立输出目录 `results/four_recipes`，与既有二订单运行互不影响。已完成本地 CPU 小预算的五分支和交叉评测测试。正式训练前先验证四种订单是否都能学会，按订单统计首单正确率。

```bash
cd ~/coordination_plasticity
conda activate meal
export CUDA_VISIBLE_DEVICES=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONUNBUFFERED=1
unset LD_LIBRARY_PATH
python -m coordlab.recipe_trials check --change cycle --require-gpu
python -m coordlab.recipe_trials check --change partial --require-gpu
python -m coordlab.recipe_trials run --change cycle --task both --seeds 0 1 2 --require-gpu
```

两种任务都能稳定学会后再增加 `--switch`，从已有甲乙存档启动五分支。随后用 `diagnose` 读取这些存档执行单练重组和 AB 逐检查点交叉评测。进行 `partial` 实验时把 `--change cycle` 换成 `--change partial`。可使用 `--history repeat/blocked/alternating` 进行同地图历史对照。

## 与原文的对应

[作者代码](https://github.com/overcookedv2/experiments)提供环境和双人地图。[论文图 5、表 2](https://arxiv.org/pdf/2503.17821#page=8)研究陌生配对。[附录表 8、9](https://arxiv.org/pdf/2503.17821#page=30)给出了 3,000 万步训练、1,500 万步辅助奖励和初始学习率 0.00025 等参考设置。现在按作者的共享 CNN+GRU Self-Play 结构和参数进行验证。PPO 循环复用本项目的日志、存档和适应分支。JAX 随机种子及独立于 W&B 的检查点和评测实现可能造成复现差异。序列回放使用与采样一致的动作前 GRU 重置信号。图标反转、三人分工和持续学习分支为本项目扩展。
