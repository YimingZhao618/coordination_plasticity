# 三人协作可塑性验证

**反复换任务后，同一队伍的三名成员各自还能学好新职责，三个人一起学却变慢了吗？** 本项目按老师方案第 4–8 页实现首轮筛查。成员身份一直固定，改变的是任务布局与训练经历。项目自带 MEAL 的必要环境源码，使用三套独立 IPPO 网络，无需旧队友权重。

[先读实验设计](实验设计.md) · [代码来源](NOTICE.md)

## 在服务器上先做工程检查

把桌面上的压缩包上传到服务器的主目录。以下命令在 Linux 终端执行。若已上传完整文件夹，跳过解压。

```bash
cd ~
unzip -n coordination_plasticity.zip
cd ~/coordination_plasticity
conda activate meal
python -c "import jax, flax, optax, chex, numpy, matplotlib; print('JAX', jax.__version__)"
GPU=2 bash scripts/server.sh check
```

建议沿用之前能运行 MEAL 的 meal 环境。若只有绘图依赖缺失，在该环境执行 `python -m pip install matplotlib`。requirements.txt 记录本地 CPU 检查的依赖范围。已有 GPU 版 JAX 时保留原环境。脚本只对本次进程取消 LD_LIBRARY_PATH、关闭显存预分配，并要求 JAX 能使用 GPU。只开放物理卡 2 时，JAX 可能显示设备 0。

**先看检查结果。** 终端最后应显示 PASS。检查包含脚本全员完成、逐人停下、弱依赖独立完成、参考队友送汤上限、历史地图脚本可达、四条路线更新权限、400 步重置、动作回放、恢复后首批轨迹与更新一致。仅做微型更新测试。遇到报错先保留 logs 下的日志。

## 分阶段运行

每行是独立命令。先检查和短测，确认任务可学后再跑筛查。

| 目的 | 命令 | 应当查看什么 |
|---|---|---|
| 只列预算和地图 | `bash scripts/server.sh plan` | 48 条目标路线与 83,361,792 个联合训练步 |
| 工程短测 | `GPU=2 bash scripts/server.sh smoke` | 1 个工程种子、53 次极小更新、报告和检查点。得分不能用于答辩 |
| 从零校准 | `GPU=2 bash scripts/server.sh calibrate --seeds 0` | 实际使用独立种子 170000。两张目标图分别从随机网络开始，检查是否全程零分或很快满分 |
| 先跑一个筛查种子 | `GPU=2 bash scripts/server.sh run --seeds 0` | 21 段历史，16 条目标路线 |
| 看第一个种子 | `bash scripts/server.sh report --seeds 0` | partial_0 中的 summary.md、history.csv、curves.csv |
| 补其余种子 | `GPU=2 bash scripts/server.sh run --seeds 1 2` | 与第一个种子同配置，输出自动合并到同一项目目录 |
| 全部汇总 | `bash scripts/server.sh report` | report/summary.md 及同目录 CSV 和两张图 |

若第一轮发现历史没学会，或两类目标布局一边全零、一边直接满分，先用调试种子统一调整预算、地图或达标线，锁定配置后重跑。不要把这种结果解读成协作能力差距。需要用第二块空闲 GPU 时，两个终端分别传不同 GPU 和不同的 --seeds，避免重复运行同一个种子。

## 进度、保存和恢复

- 默认第 1 次、每 16 次更新及每个测量点打印进度。显示本路线进度、本次命令累计联合步数、已用与剩余小时数、整张卡利用率及已用显存。首次编译和额外评测都会影响 ETA。只传一个种子时，剩余时间只覆盖该种子。
- 每段历史结束保存一次。目标路线在 0、16、32、64、128、256、384、512 保存模型、Adam 状态、环境状态和随机数。所有评测另存未塑形数据和动作。首轮预留数 GB 磁盘空间。
- 运行中断时原命令重跑，恢复最近完成的保存点。被强制杀进程后若残留 .running，先查看其中的主机名和 PID，确认该进程已退出后再移除相应锁文件。普通退出自动清锁。
- 配置和训练源码共同决定目录名称。改阈值或预算会生成新目录。跨 GPU、不同 JAX 版本不保证逐位相同。不要在同一批结果中途替换训练源码。
- 服务器解压时如果旧工程同名，先选择一个新的空目录解压，避免 `unzip -n` 跳过旧文件。

## 看结果

每次命令起始行都会给出实际输出目录。以下路径相对于该目录。

| 文件 | 用途 |
|---|---|
| checks/maps.json、checks/scripted_history.csv | 每张图脚本能否完成任务，停掉谁会失败 |
| checks/checks.json | 初始状态、四条路线的更新哈希及恢复检查 |
| calibration/seed170000/high 或 low | 从零训练各测量点的 eval.json 与原始评测 |
| seed0/manifest.json | 布局、历史顺序、超参数、设备、本方初始哈希 |
| seed0/S/D0/high/A/u00016 | 短历史强依赖 A 单练，第 16 次更新的评测、状态、三人哈希 |
| report/history.csv | 每段历史任务起点与终点，先确认获得了有效训练经历 |
| report/checkpoints.csv、episodes.csv | 分阶段、逐局数据。A、B、C 列对应成员，各成员行为列是每局平均次数 |
| report/curves.csv | 每条曲线起点、终点、归一化面积、首次观察到达标的更新点、是否从未达标 |
| report/paired.csv、per_seed.csv、intervals.csv | 每对布局、逐种子以及整块重采样统计，分别列原始面积、减起点面积、起点、终点与汤数面积 |
| report/retention.csv | 新任务训练前后重测 H20 和独立参照图。delta 为后减前，负数表示下降 |

例如要逐步看第一个种子的强依赖合练路线，在第 128 次更新的第 1 局做了什么，运行

```bash
GPU=2 bash scripts/server.sh replay --seeds 0 --history L --pair 0 --level high --route J --mark 128 --episode 0
```

回放会核验全部事件和送汤数，随后输出 replay_0.csv。每行给出本步动作、移动后的坐标、手持物、锅状态和累计交付量。

## 按需要追加，默认不执行

```bash
GPU=2 bash scripts/server.sh skills --seeds 0
GPU=2 bash scripts/server.sh mix --seeds 0
GPU=2 bash scripts/server.sh run --config configs/control.json --seeds 0
bash scripts/server.sh report --config configs/control.json --seeds 0
```

skills 从各历史的目标任务起点副本开始，另测局部动作学习，输出 seed0/skills.csv 与 skill_auc.csv。mix 只读取 J 路线的检查点，每段做 8 次组合评测，输出 seed0/mix.csv。control 使用完整四组历史，建立独立结果目录，会重跑 S、L。先判断筛查是否值得追加，再启动这批计算。复验可在新配置内设置 reference 为 2，或单独把 keep_optimizer、shuffle_early 改为 true，每次只变一个条件。

## 代码导航

- coordlab/protocol.py 定义预算、历史、留出任务与镜像排除。
- coordlab/kitchen.py 定义工作站、物品交接、参考策略和脚本检查。底层 MEAL 代码在 coordlab/_meal。
- coordlab/ippo.py 实现三组策略与价值网络、独立 Adam、PPO 更新、评测。
- coordlab/runner.py 管理分支、进度、回测与续跑。storage.py 负责写入、哈希和配置隔离。
- coordlab/checks.py、skills.py、diagnostics.py 管理工程核验、独立动作测验、从零校准和策略组合。
- coordlab/report.py 输出统计、图表与首轮解读。tests 提供协议和统计单元测试。
