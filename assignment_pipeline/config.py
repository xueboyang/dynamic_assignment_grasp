"""可调参数集中定义。单位与耦合约束见 ../算法流程与使用说明.md。

下方“建议”仅是当前场景的调参起点，不是经实验确认的有效范围。
预测输出与可达检测默认共用 0.1s 网格，周期刷新仍为 0.5s。
"""
from dataclasses import dataclass, field, asdict
import math


@dataclass(frozen=True)
class VNSConfig:
    seed: int = 0  # 随机种子：整数；固定种子便于对照，不控制墙钟预算的波动。
    time_limit: float = .05  # s，(0,+∞)；软预算。可试0.01~0.05，须扣除其他阶段耗时。
    max_shakes: int = 18  # 整数>=1；可试5~30，越大允许更多随机扰动。
    max_neighborhood: int = 3  # 整数>=1；随机移除强度上限，实际不超过已选任务数；可先试1~3。
    max_descent_passes: int = 24  # 整数>=1；可试5~30，仍受time_limit软预算约束。
    route_cache_size: int = 4096  # 整数>=1，缓存条目数；可试256~8192，单次求解内有效。


@dataclass(frozen=True)
class PipelineConfig:
    predictor: str = 'ar_rls_average'  # 枚举：ar_rls_average / ar_rls_linear。
    warmup_duration: float = 1.  # s，(0,+∞)；首次就绪还要求有RLS更新，可先试0.5~2。
    prediction_horizon: float = 1.  # s，>=grasp_offset+planning_lead且>0；可先试0.5~1。
    reachability_step: float | None = .1  # s，预测输出/可达间隔；观测间隔的正整数倍；null=旧观测网格。
    update_interval: float = .5  # s，代码允许(0,+∞)；连续覆盖建议Δobs<=T<=prediction_horizon。
    ar_order: int = 2  # 枚举：2 / 4；增加阶数需要更多历史，精度不保证提高。
    ar_step: float = .1  # s，正整数倍Δobs；可先试0.1~0.2，影响历史间距和外推步长。
    forgetting_time: float = 3.  # s，(0,+∞)；可先试1~5；lambda=exp(-实际更新间隔/该值)。
    prior_covariance: float = 1000.  # P0系数，(0,+∞)；可先试100~10000，需与归一化尺度配合。
    rls_update_interval: float | None = None  # null/None=每观测帧；或>=Δobs的整数倍，可先试auto~0.1s。
    task_duration: float = 3.  # s，(0,deadline]且对齐Δobs；按实际任务时长设置，非任意速度旋钮。
    post_task_wait: float = 2.  # s，[0,+∞)且对齐Δobs；仅约束同一机器人，按实际恢复时间设置。
    deadline: float = 15.  # 场景绝对秒数，>=task_duration；实时入口还不超过--seconds。
    grasp_offset: float = 0.  # s，[0,task_duration]且对齐Δobs；与planning_lead之和<=prediction_horizon。
    planning_lead: float = .1  # s，[0,prediction_horizon-grasp_offset]；应覆盖计算/通信/规划延迟。
    pool_batch_size: int = 2  # 整数>=1；可先试1~4，达到此待分配数量触发批次。
    pool_max_wait: float = .5  # s，(0,+∞)；可先试Δobs~update_interval，仅在窗口刷新时检查。
    urgent_seconds: float = .3  # s，(0,+∞)；可先试0.1~prediction_horizon，提前触发紧急任务。
    min_replan_interval: float = .2  # s，(0,+∞)；可先试0.1~0.5，失效重分配可绕过此限流。
    position_deviation_threshold: float = .02  # m，(0,+∞)；按观测噪声和允许抓取误差标定。
    orientation_deviation_threshold: float = .15  # rad，(0,+∞)；SO(3)误差<=pi，阈值>pi不再触发。
    tcp_interval: float = .2  # s，(0,+∞)；可先试0.1~0.5，仅候选抓取时刻，不是控制周期。
    max_tcp_candidates: int = 3  # 整数>=1；可先试1~5，必须包含已选抓取时刻。
    grasp_mode: str = '6dof'  # 枚举：4dof / 6dof。
    grasp_height_offset: float = .005  # m，[0,+∞)；依物块、夹爪及TCP定义标定，不是接近距离。
    max_grasp_tilt: float = math.pi/2  # rad，[0,pi/2]；只允许TCP接近轴向下或水平。
    assume_upright: bool = False  # bool；True仅为缺失姿态时显式假设单位旋转。
    priority_mode: str | None = None  # 枚举：dynamic / static；null时按static_priority_order决定。
    static_priority_order: tuple[str, ...] | str = ()
    static_priority_conflict_radius_m: float | None = None
    vns: VNSConfig = field(default_factory=VNSConfig)

    def __post_init__(self):
        positive = ['warmup_duration','prediction_horizon','update_interval','ar_step','forgetting_time',
                    'prior_covariance','task_duration','deadline','pool_max_wait','urgent_seconds',
                    'min_replan_interval','position_deviation_threshold','orientation_deviation_threshold','tcp_interval']
        if any(not math.isfinite(getattr(self,k)) or getattr(self,k) <= 0 for k in positive):
            raise ValueError('Durations, scales and thresholds must be positive and finite')
        if any(not math.isfinite(v) or v < 0 for v in [self.post_task_wait,self.grasp_offset,self.planning_lead,self.grasp_height_offset]):
            raise ValueError('Wait, offset, planning lead and height offset must be nonnegative')
        if self.grasp_offset > self.task_duration or self.deadline < self.task_duration:
            raise ValueError('Grasp offset must be inside the task and deadline must allow a task')
        if self.grasp_offset+self.planning_lead > self.prediction_horizon:
            raise ValueError('Prediction horizon must cover planning lead plus grasp offset')
        if self.reachability_step is not None:
            step = self.reachability_step
            if not math.isfinite(step) or step <= 0:
                raise ValueError('reachability_step must be positive and finite, or null for the observation grid')
            if self.max_tcp_candidates > 1:
                ratio = self.tcp_interval/step
                if ratio < 1-1e-7 or abs(ratio-round(ratio)) > 1e-7:
                    raise ValueError('tcp_interval must be a positive multiple of reachability_step for multiple candidates')
        if self.predictor not in ('ar_rls_average','ar_rls_linear') or self.ar_order not in (2,4):
            raise ValueError('Use an AR-RLS method and AR order 2 or 4')
        if self.grasp_mode not in ('4dof','6dof') or not 0 <= self.max_grasp_tilt <= math.pi/2:
            raise ValueError('Invalid grasp mode or tilt limit')
        if self.pool_batch_size < 1 or self.max_tcp_candidates < 1:
            raise ValueError('Pool and candidate counts must be positive')
        if self.rls_update_interval is not None and (not math.isfinite(self.rls_update_interval) or self.rls_update_interval <= 0):
            raise ValueError('RLS update interval must be positive or null/auto')
        if self.priority_mode not in (None, 'dynamic', 'static'):
            raise ValueError("priority_mode must be 'dynamic', 'static', or null")
        if (self.static_priority_conflict_radius_m is not None
                and (not math.isfinite(self.static_priority_conflict_radius_m) or self.static_priority_conflict_radius_m <= 0)):
            raise ValueError('static_priority_conflict_radius_m must be positive or null')
        if (not math.isfinite(self.vns.time_limit) or self.vns.time_limit <= 0
                or min(self.vns.max_shakes,self.vns.max_neighborhood,self.vns.max_descent_passes,self.vns.route_cache_size) < 1):
            raise ValueError('Invalid VNS limits')

    def validate_sampling(self, hz):
        if not math.isfinite(hz) or hz <= 0 or abs(self.ar_step*hz-round(self.ar_step*hz)) > 1e-7:
            raise ValueError('AR step must be an integer multiple of the observation interval')
        if self.reachability_step is not None:
            ticks = self.reachability_step*hz
            if ticks < 1-1e-7 or abs(ticks-round(ticks)) > 1e-7:
                raise ValueError('reachability_step must be a positive multiple of the observation interval')
        if self.predictor == 'ar_rls_linear' and math.floor(.3*hz+1e-7)+1 < 5:
            raise ValueError('ar_rls_linear needs at least five observations in its 0.3s derivative window; increase sampling frequency')
        for name in ['task_duration','post_task_wait','grasp_offset']:
            if abs(getattr(self,name)*hz-round(getattr(self,name)*hz)) > 1e-7:
                raise ValueError(f'{name} must align with the observation/execution time grid')
        if self.rls_update_interval is not None:
            if self.rls_update_interval*hz < 1-1e-7 or abs(self.rls_update_interval*hz-round(self.rls_update_interval*hz)) > 1e-7:
                raise ValueError('RLS interval must be an integer multiple of the actual observation interval; use auto for 30Hz')

    def uses_static_priority(self):
        if self.priority_mode == 'dynamic':
            return False
        if self.priority_mode == 'static':
            return True
        return bool(self.static_priority_order)

    def resolve_static_priority_order(self, robot_names):
        """Return this scenario's complete robot cycle; 'auto' follows layout order."""
        names = tuple(robot_names)
        if self.priority_mode == 'dynamic':
            return ()
        if self.static_priority_order == 'auto' or (self.priority_mode == 'static' and not self.static_priority_order):
            return names
        if isinstance(self.static_priority_order, str):
            raise ValueError("static_priority_order must be 'auto' or a list of robot names")
        order = tuple(self.static_priority_order)
        if order and (len(order) != len(names) or set(order) != set(names)):
            raise ValueError('static_priority_order must list every robot exactly once')
        return order

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, values):
        values = dict(values)
        if 'static_priority_order' in values and values['static_priority_order'] != 'auto':
            values['static_priority_order'] = tuple(values['static_priority_order'])
        if 'vns' in values:
            values['vns'] = VNSConfig(**values['vns'])
        return cls(**values)
