# 订单厨房的双人验证与三人扩展

第一批先看两种订单能否都做对，再看只反转图标时，冻结团队的首单表现是否变化。两人、三人分开训练。每种人数下的甲、乙分别从同一种子初始化，后续加 `--switch` 才会从已学的团队出发训练另一条规则。

## 怎么启动

在服务器项目根目录使用现有 meal 环境。脚本使用 GPU 3，检查 JAX 的 GPU 后端，进度以小时计。控制台输出同时写入 `logs/orders_*.log`。

~~~bash
cd ~/coordination_plasticity
conda activate meal
export GPU=3
bash scripts/orders.sh check &&
bash scripts/orders.sh smoke &&
bash scripts/orders.sh run --members 2 --task both --seeds 0 1 2 &&
bash scripts/orders.sh run --members 3 --task both --seeds 0 1 2
~~~

- `check` 对两张地图各走 12 个单订单场景，检查两类订单的正常交付、旧约定、只改 A、只改 B、固定菜 0 和固定菜 1。规则脚本从固定位置出发，在可见台面放物示意。它证明存在可行路径，训练从随机位置出发。
- `smoke` 使用 seed 9001，每段 2 次更新，双人走甲到乙四分支，三人走 19 张历史图、H20 甲和转乙五分支。此项只检查数据流，出现零汤很常见。
- `run` 默认使用 `configs/orders.json`，每段 1,831 次更新、每次 64 × 256 步，共 29,999,104 联合环境步。每个人数 2 种任务 × 3 个种子，两个版本合计 359,989,248 步。若先验证单个种子，改用 `--seeds 0`，后续同目录追加种子即可。
- 同一命令再次启动会从保存的评测点恢复。每次记录环境状态、随机数、网络和 Adam 状态。单次中断最多从上一保存点重算。代码或参数指纹变化会创建新目录。运行中请保持项目版本一致。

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

示意图使用各区中央的代表位置。每局在各自区域内随机出生，视野半径 2。物为辅助物品 2，只有食材 0 和 1 的三同类配方才能完成订单。A 看到的图标与实际要求在甲中一致，乙中相反。两种订单等概率，送对 +20，送错 −20，正确送餐后重新抽取，仍可能抽到同一种。训练按环境原有辅助项求和共享，前 1,500 万步线性衰减。评测只用真实交付。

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
| `curve.csv` | 各阶段或分支的逐点评测，每个检查点 128 局、每局 400 步 |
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

双人分支为冻结、A、B、AB。三人增加 ABC，AB 时 C 使用原队冻结策略。分支都从同一份历史权重开始，默认重置优化器，训练前后逐人核对冻结参数。单图历史支持 short、repeat、blocked、alternating。三人可用原有 S/M/L/R/L_blocked 分组进入 H20，分别串接 0/4/19/19/19 张历史厨房。三人沿用原项目观测维数和六动作次序，进入订单图后视野、信息含义和职责有变化。研究同图规则切换时，应从已在订单甲图上练习过的终点开始。原项目的双台交接、储物柜、D/K 报表继续用于原实验。

## 与原文的对应

[作者代码](https://github.com/overcookedv2/experiments)提供环境和双人地图。[论文图 5、表 2](https://arxiv.org/pdf/2503.17821#page=8)研究陌生配对。[附录表 8、9](https://arxiv.org/pdf/2503.17821#page=30)给出了 3,000 万步训练、1,500 万步辅助奖励和初始学习率 0.00025 等参考设置。这里使用项目的独立 MLP-IPPO，双人使用原生局部观察展平，三人编码为原项目的 1,207 维输入。论文采用卷积和 GRU，部分可观测条件下记忆能力可能影响表现。图标反转、三人分工与持续学习分支为本项目扩展。
