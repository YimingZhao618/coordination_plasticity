# 代码来源与边界

本项目的三人厨房使用本地 MEAL 派生仓库 continual_partner_selection 的环境子集。基准版本为 fdafd492771faa1860b5d88129868073c5bb7065，原作者 Tristan Tomilin。许可全文保留在 coordlab/_meal/LICENSE。

coordlab/_meal 中的 Python 源文件来自原项目 src/meal 的 env 目录，复制了 Overcooked、通用环境接口、动作空间及布局依赖，内部导入改为 coordlab._meal。没有复制用户的训练权重、实验日志、Git 历史或服务器配置。

独立 IPPO 训练、三人工作站、可用交接台、退还物品规则、辅助奖励、固定参考行为、实验调度与分析是本项目的实现选择。它们服务于协作可塑性验证，不能据此声称复现了 MEAL 论文的数值。

## OvercookedV2 订单实验

`coordlab/_ocv2/` 中的 common.py、layouts.py、overcooked.py、settings.py 和 utils.py 取自 [OvercookedV2 作者实验仓库中的 JaxMARL](https://github.com/overcookedv2/experiments/tree/main/JaxMARL/jaxmarl/environments/overcooked_v2)，以仓库内副本为准。已加来源说明并把导入改为包内路径，复用本项目的 MultiAgentEnv、spaces。Apache 2.0 许可全文位于 `coordlab/_ocv2/LICENSE`。

双人 `test_time_simple` 采用原布局及其动力学。三人地图、三人观测编码、甲乙订单图标反转、历史训练、分支及统计是本项目的扩展。论文为 Gessler 等，OvercookedV2: Rethinking Overcooked for Zero-Shot Coordination，ICLR 2025。

新增 coordlab/order_recurrent.py 参照作者实验实现的 [models/common.py](https://github.com/overcookedv2/experiments/blob/main/experiments/overcooked_v2_experiments/ppo/models/common.py)、[models/rnn.py](https://github.com/overcookedv2/experiments/blob/main/experiments/overcooked_v2_experiments/ppo/models/rnn.py) 和 [ippo.py](https://github.com/overcookedv2/experiments/blob/main/experiments/overcooked_v2_experiments/ppo/ippo.py) 实现网络及循环 PPO，参数参考 rnn.yaml 和 test_time_simple.yaml；适配项目的存档、冻结策略及原有历史厨房。

MPE 的四个环境模块来自 MEAL 的 meal/env/mpe，沿用 coordlab/_meal/LICENSE，包内导入改为本地路径。
