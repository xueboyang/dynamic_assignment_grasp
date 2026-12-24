# 多传送带抓取 · MR-STORM 源码版

在解压后的项目根目录执行下列命令。所有求解器源码、UR5 USD、配套 URDF、碰撞球配置、标定示例、预测和分配模块都在此目录。移动时保留整个目录结构，包括 `third_party/`、`projects_root/` 与 `vendor/`。

## 运行环境

原生求解需要 NVIDIA GPU、CUDA 版 PyTorch、与 PyTorch 兼容的 CUDA Toolkit（含 nvcc）、C++ 编译器和 Ninja。建议用原 MR-STORM 实验服务器的 Python 环境。Isaac Sim 在线入口需使用可导入 Isaac Sim 的同一 Python 环境，确保该环境中的 PyTorch 与编译用版本一致。Windows 需要可用的 MSVC 开发者终端。安装依赖前先准备好 CUDA 版 PyTorch。

```bash
python -m pip install -r requirements.txt
python -c "import torch; from torch.utils.cpp_extension import CUDA_HOME; print(torch.__version__, torch.cuda.is_available(), CUDA_HOME)"
nvcc --version
```

从源码编译本项目内的扩展。以下命令在 Linux 上执行。独立包没有 cuRobo 的 Git 标签，编译时指定版本。扩展直接构建到包内，换 Python、PyTorch 或 GPU 环境时重新编译。

```bash
export SETUPTOOLS_SCM_PRETEND_VERSION=0.7.0
cd third_party/curobo
python setup.py build_ext --inplace
cd ../..
MRSTORM_NATIVE_TEST=1 python -m unittest discover -s tests -p test_source_migration.py -v
```

Windows PowerShell 对应命令如下。

```powershell
$env:SETUPTOOLS_SCM_PRETEND_VERSION = '0.7.0'
Push-Location third_party/curobo
python setup.py build_ext --inplace
Pop-Location
$env:MRSTORM_NATIVE_TEST = '1'
python -m unittest discover -s tests -p test_source_migration.py -v
```

原生测试会对四种邻域模式逐一创建两台 UR5 的求解器，检查关节顺序、TCP、邻居数量、各轮碰撞惩罚和 20×6 的 BEST 序列。常规测试默认跳过该项。若缺少编译产物，cuRobo 会调用 PyTorch 扩展编译器即时编译。整个运行过程使用随包源码，环境中预装的其他 cuRobo 版本不能替代本项目的修改版。

## 实验入口

```bash
python main.py --demo --config config.mrstorm.json --output-dir results/demo_source
python -u run_isaac_assignment.py --config config.mrstorm.json --robots 2 --seconds 15 --seed 42 --headless --output-dir results/live_source
python summarize_live_results.py results/live_source
```

### 同步与异步基准

在相同场景、随机种子和 MPPI 预算下运行：

```bash
python -u run_isaac_assignment.py --config config.mrstorm.json --planning-mode sync --neighbor-pruning full --robots 2 --seconds 15 --seed 42 --headless --output-dir results/baseline_sync
python -u run_isaac_assignment.py --config config.mrstorm.json --planning-mode async --neighbor-pruning full --robots 2 --seconds 15 --seed 42 --headless --output-dir results/baseline_async
```

`planning_mode` 默认 `sync`，命令行可覆盖 JSON。两种模式共用本项目随附的 CuRobo 求解器。距离剪枝实验将 `full` 换成 `distance`，也可使用 `batched_full` 或 `gnn`。离线 `main.py` 支持相同选项。

同步模式首次求解前初始化全部邻臂预测，之后逐臂发布、读取共享计划并求解，控制轮结束后统一下发。异步模式采用新版 `main.py` 的独立单臂求解和本地共享计划板。Isaac 主线程按观测周期提交最新快照、读取已完成结果。每臂最多一个正在处理的快照。未完成时记录 `PENDING`，保持上次下发指令。任务取消、版本或阶段变化后丢弃不再对应的结果。异步仿真及回放的观测节奏不快于配置采样频率。

`joint_trajectories.jsonl` 记录 `source_frame`、`source_time_s`、`action_age_s` 和 `peer_plan_frames`（按机器人顺序记录求解时读取的计划帧）。`PENDING` 表示尚未获得新动作，`HOLD_INFEASIBLE` 表示求解失败。summary 分别统计 `commands`、`holds`、`pending`，异步另统计 `submitted`、`completed`、`discarded`。同步系统轮计时仅用于同步模式，异步保留单臂 rollout 计时。后台求解耗时由单臂计时记录，主线程 `trajectory_ms` 仅记录其本身的处理时间。两种基准共用软碰撞代价，异步版保留预测过时及重规划冲突的实验条件。

第二条命令在 Isaac Sim Python 环境执行。独立安装的 Isaac Sim 可将 python 换成安装目录的 python.sh 或 python.bat。可选 `--robots 2 4 8 16` 按顺序运行四种规模，分别对应 1、1、2、3 条传送带。默认使用 `conveyor_scene/assets/ur5.usd`，场景负责安装一套双指夹爪。离线回放已经录制的场景可用：

```bash
python main.py --case-dir results/live_source/robots_2 --config config.mrstorm.json --output-dir results/replay_source
```

仅运行原 AR-RLS 和 VNS 分配时选用 `config.default.json`，使用 NumPy、SciPy 即可运行离线分配示例。参数说明见 [基础分配说明](算法流程与使用说明.md)。

## 源码与调用顺序

1. `assignment_pipeline/` 按观测帧读取物体，执行 AR-RLS 预测、可达窗口计算和 VNS 分配。选定未来抓取时间和世界系 TCP 后，先以场景标定模型检查抓取及抬升 IK。不可达组合退回任务池。
2. `mr_storm/controller.py` 在任务有效期内以观测时钟更新接近、下降、闭爪和抬升目标。在线读回六轴位置和速度并把第一步指令交给 PhysX。离线用上一步指令更新关节状态。抓取目标来自分配器最近一次有效修订，任务启动后沿用该预测。其他物块按当帧位姿更新为环境障碍，所属任务的目标物从该机械臂的环境碰撞代价中排除。
3. `mr_storm/native.py` 为每台臂创建独立求解器，按同步或异步模式发布计划。执行任务的臂共享策略均值推演的碰撞球轨迹，空闲臂广播实测静止几何。WTA 使用目标位置误差，误差下界为 1e-5 m，空闲臂用 0.01 m。控制目标周期与观测间隔一致，默认 1/30 秒。传送带、地面和方块采用 cuRobo 的 PRIMITIVE 碰撞检查。
4. `mr_storm/mpc_planner.py` 提取自原 `benchmark_sim.py` 中的 CuPlanner、MpcPlanner 和 publish_robot_context。适配了导入、关节状态设备及配置传参。首次求解安排在所有邻臂发布之后。适配层读出原求解器的 feasible 标志，遇到不可行或非有限指令时保持关节、清除热启动并记录 MPC_HOLD。
5. `third_party/curobo/src/curobo/` 包含原 MpcSolver → WrapMpc → ParallelMPPI → ArmReacher、动力学、CUDA FK、采样器、代价函数、状态过滤及 C++/CUDA 扩展。邻域计算保留在 `projects_root/projects/dynamic_obs/dynamic_obs_predictor/`。每轮采样、BEST 选择和跨周期平移热启动由原求解链完成。任务切换时重置。
6. `source_manifest.json` 列出按原始字节复制的文件和 SHA-256。适配代码、提取的类方法及场景模型另行维护。原项目授权文件在 `mr_storm/LICENSE` 和 `third_party/curobo/LICENSE*`。

## 参数和统计

- `mr_storm/configs/O.yml` 为原始代价及采样配置。`config.mrstorm.json` 中的 iterations、particles、horizon 分别覆盖迭代数（含冷启动）、候选数及预测步数，默认 5、80、20。姿态代价与位置代价分别对应 `pose_cfg.weight[0]` 和 `pose_cfg.weight[1]`；当前 `config.mrstorm_intercept_place_static.json` 将其覆盖为 `500` 和 `50`，启动日志中的 `MRSTORM_COST_CONFIG` 会打印最终值。详细计时使用 eager 模式。
- 抓取目标中 TCP X 轴为手指闭合轴。候选朝向会过滤掉闭合轴沿传送带 `+Y` 方向的目标，使手指从物块两侧沿 X 方向闭合，不阻挡物块沿 Y 方向进入夹爪；静态等待位姿也使用垂直于传送带的抓取准备朝向。`intercept_place_static` 采用 VNS 抓取时刻 `T` 的固定倒排时序：在 `T-descent_duration-close_duration` 前到达预测抓取位姿上方 `approach_height`（当前 60 mm），在 `T-close_duration` 前完成下降，并持续闭爪到 `T`。执行阶段不再用实际观测改写拦截目标；未按两个阶段截止时间到位会直接判定失败，避免超过 VNS 可达窗口后继续规划。实际观测只用于抓取确认、物理抬升和后续搬运。
- 当前 `intercept_place_static` 设置 `grasp_offset=3.0 s`、`prediction_horizon=3.6 s`、`planning_lead=0.2 s`。扣除下降 0.6 s 和闭爪 0.2 s 后，从任务开始到预抓取截止有 2.2 s 的运动时间；预测视野比最晚规划抓取时刻多 0.4 s。
- `mr_storm.neighbor_pruning.mode` 可选 full、batched_full、distance、gnn。切换时固定机器人数量、seed 和采样预算。GNN 沿用原项目的参数初始化。
- `mr_storm/configs/ur5.yml` 配套本场景的六轴 UR5 和 90 mm TCP 偏置。碰撞球采用原 UR5e 臂体近似加固定张开夹爪，共 32 个。模型未动态附着被抓方块。在线初始化会核对 cuRobo 与场景标定 FK。
- UR5 初始关节姿态在 `HOME` 基础上将第六腕关节预转 `+π/2`，初始 TCP 位置不变，但手指闭合轴 TCP X 对左臂指向世界 `-X`、对右臂指向 `+X`，均垂直于传送带 `+Y`。场景首次初始化和在线观测重置都使用该抓取准备姿态。
- `joint_trajectories.jsonl` 逐帧记录任务版本、目标、反馈 TCP、首步关节指令和 BEST 加速度预测序列，并额外记录夹爪指令宽度、实测宽度、物块高度及抬升证据。`planning_requests.jsonl` 和 `schedule.csv` 保存修订、取消和调度结果。
- `experiment_summary.csv` 和 `rollout_timings.csv` 复用原计时及质量汇总。per_rollout 是一轮批量 MPPI，per_step 是单臂 MPC，每帧系统规划跨度只覆盖有任务的臂。全体机械臂关节反馈使用同一帧的球面接触计算碰撞帧数。离线末端长度和平滑性来自指令回放，在线来自关节反馈。完整流水线另见 `timings.csv` 的 trajectory_ms。
- `logical_grasp_count` 统计抓取时刻几何可达且 TCP 达到容差的任务。默认位置容差 25 mm、角度容差 0.2 rad。闭爪后的保持和实际夹持成功需要独立接触检测，actual_physical_grasp_count 保持为空；`mr_storm.physical_lift_candidates` 则根据实测夹爪宽度和物块随抬升产生的高度变化给出可复核的物理夹持候选数量。

## 常规测试

```bash
python -m unittest discover -s tests
python -m unittest discover -s projects_root/experiments/tests
```

第一组含源码一致性、URDF 与双臂标定对照、分配逻辑及控制阶段测试。第二组使用原项目邻域剪枝回归测试，环境支持时会执行 Warp CUDA 核。
