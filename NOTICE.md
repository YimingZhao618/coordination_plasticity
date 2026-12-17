# 代码来源与边界

本项目的三人厨房使用本地 MEAL 派生仓库 continual_partner_selection 的环境子集。基准版本为 fdafd492771faa1860b5d88129868073c5bb7065，原作者 Tristan Tomilin。许可全文保留在 coordlab/_meal/LICENSE。

coordlab/_meal 中的 Python 源文件来自原项目 src/meal 的 env 目录，复制了 Overcooked、通用环境接口、动作空间及布局依赖，内部导入改为 coordlab._meal。没有复制用户的训练权重、实验日志、Git 历史或服务器配置。

独立 IPPO 训练、三人工作站、可用交接台、退还物品规则、辅助奖励、固定参考行为、实验调度与分析是本项目的实现选择。它们服务于协作可塑性验证，不能据此声称复现了 MEAL 论文的数值。
