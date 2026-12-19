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
- `check` 逐一验证两个地图的脚本可行性。`smoke` 使用两次更新的 `configs/orders_rnn_smoke.json`，运行双人冻结分支和三人 19 张历史图加 H20 的全部冻结分支。
- 同一命令可从已保存评测点恢复，包含 GRU 隐状态、环境、随机数、权重和 Adam 状态。不同配置和代码指纹会创建不同结果目录。
- 旧 MLP 配置仍可用 `--config configs/orders.json` 选择。新版默认共享策略，增加 `--policy independent` 可让每名成员使用独立网络，便于后续做参数共享对照。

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

## 与原文的对应

[作者代码](https://github.com/overcookedv2/experiments)提供环境和双人地图。[论文图 5、表 2](https://arxiv.org/pdf/2503.17821#page=8)研究陌生配对。[附录表 8、9](https://arxiv.org/pdf/2503.17821#page=30)给出了 3,000 万步训练、1,500 万步辅助奖励和初始学习率 0.00025 等参考设置。现在按作者的共享 CNN+GRU Self-Play 结构和参数进行验证。PPO 循环复用本项目的日志、存档和适应分支。JAX 随机种子及独立于 W&B 的检查点和评测实现可能造成复现差异。序列回放使用与采样一致的动作前 GRU 重置信号。图标反转、三人分工和持续学习分支为本项目扩展。
