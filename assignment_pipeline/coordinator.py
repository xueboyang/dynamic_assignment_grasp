"""Streaming observations -> AR -> windows -> pool/VNS -> sparse planning handoff."""
from time import perf_counter
import numpy as np
from .config import PipelineConfig
from .types import Task, StepResult
from .prediction import PredictionBank
from .reachability import predict_windows, feasible_windows, is_reachable
from .task_pool import TaskPool
from .targets import TargetGenerator
from .vns import VnsSession, solve_schedule

EPS = 1e-6


class AssignmentCoordinator:
    def __init__(self, workspaces, object_ids, sample_hz, config=None, *, planner=None):
        self.config = config or PipelineConfig()
        self.planner = planner
        self.config.validate_sampling(sample_hz)
        self.workspaces, self.object_ids, self.hz = dict(workspaces),set(object_ids),sample_hz
        self.ready = {robot:0. for robot in workspaces}
        self.priority_order = self.config.resolve_static_priority_order(workspaces)
        self.priority_cursor = 0
        self.conflict_neighbors = self._build_conflict_neighbors(workspaces)
        self.bank = PredictionBank(self.config,sample_hz)
        self.pool = TaskPool(self.config)
        self.solver = VnsSession(self.config.vns.seed)
        self.targets = TargetGenerator(self.config)
        self.plan, self.active, self.history = {},{},[]
        self.picked = set()
        self.next_update = 0.
        self.last_time = None
        self.revision = self.task_counter = self.update_count = self.solve_count = 0
        self.external_rejection = False
        self.pending_cancellations = []

    def reject_planned_task(self, task_id, reason='DOWNSTREAM_PLANNING_REJECTED'):
        """Future robot planner may reject a PLANNED request before dispatch."""
        if task_id not in self.plan:
            raise ValueError('Only a not-started task may be rejected through this hook')
        self._cancel(self.plan.pop(task_id),reason)
        self.external_rejection = True

    def _cancel(self, task, reason):
        task.status,task.failure_reason = 'CANCELLED',reason
        if self.planner is not None:
            self.planner.cancel(task.task_id)
        self.pending_cancellations.append(dict(task_id=task.task_id,reason=reason))

    def _pending(self):
        busy = {task.object_id for task in self.active.values()}
        return self.object_ids-self.picked-busy

    def _robot_centers(self, workspaces):
        centers = {}
        for name, ws in workspaces.items():
            if 'base_pose' in ws:
                centers[name] = np.asarray(ws['base_pose'], dtype=float)[:3, 3]
            else:
                centers[name] = np.asarray(ws['object_center_sphere_center'], dtype=float)[:3]
        return centers

    def _build_conflict_neighbors(self, workspaces):
        self.robot_centers = self._robot_centers(workspaces)
        radius = self.config.static_priority_conflict_radius_m
        if not self.priority_order or radius is None:
            return None
        return {name: {other for other in workspaces if other != name
                       and float(np.linalg.norm(self.robot_centers[name]-self.robot_centers[other])) <= radius+EPS}
                for name in workspaces}

    def _pair_distances(self, feasible, samples, now):
        distances = {}
        for (object_id, robot), spans in feasible.items():
            sample = samples.get(object_id)
            if sample is None or len(sample.times) == 0:
                continue
            t_grasp = max(spans[0].start, max(now+self.config.planning_lead, self.ready[robot])+self.config.grasp_offset)
            idx = int(np.argmin(np.abs(sample.times-t_grasp)))
            pos = sample.positions[idx]
            center = self.robot_centers[robot]
            distances[object_id, robot] = float(np.hypot(pos[0]-center[0], pos[1]-center[1]))
        return distances

    def _priority_blocked(self, robot_id):
        if not self.priority_order:
            return False
        if self.conflict_neighbors is None:
            return bool(self.active)
        return any(task.robot_id == robot_id or task.robot_id in self.conflict_neighbors[robot_id]
                   for task in self.active.values())

    def _filter_priority_proposals(self, proposals):
        if not self.priority_order:
            return proposals
        if self.conflict_neighbors is None:
            return proposals[:1]
        blocked = set()
        for task in self.active.values():
            blocked.add(task.robot_id)
            blocked.update(self.conflict_neighbors[task.robot_id])
        kept = []
        for proposal in proposals:
            robot = proposal['robot']
            if robot in blocked:
                continue
            kept.append(proposal)
            blocked.add(robot)
            blocked.update(self.conflict_neighbors[robot])
        return kept

    def _priority_windows(self, feasible, now, pair_distances=None):
        """Only non-conflicting eligible arms in the cyclic order may be dispatched."""
        if not self.priority_order:
            return feasible
        if self.conflict_neighbors is None:
            if self.active:
                return {}
            order = self.priority_order[self.priority_cursor:] + self.priority_order[:self.priority_cursor]
            # Keep the existing reservation until it starts or becomes infeasible.
            reserved = next(iter(self.plan.values()), None)
            if reserved is not None:
                order = (reserved.robot_id,) + tuple(robot for robot in order if robot != reserved.robot_id)
            for robot in order:
                earliest = max(now+self.config.planning_lead, self.ready[robot])+self.config.grasp_offset
                selected = {pair: spans for pair, spans in feasible.items()
                            if pair[1] == robot and any(span.end+EPS >= earliest for span in spans)}
                if selected:
                    return selected
            return {}
        blocked = set()
        for task in self.active.values():
            blocked.add(task.robot_id)
            blocked.update(self.conflict_neighbors[task.robot_id])
        allowed = set()
        for task in self.plan.values():
            if task.robot_id not in blocked:
                allowed.add(task.robot_id)
                blocked.add(task.robot_id)
                blocked.update(self.conflict_neighbors[task.robot_id])
        order = list(self.priority_order[self.priority_cursor:] + self.priority_order[:self.priority_cursor])
        if pair_distances:
            # Prefer arms that have a closer feasible object while keeping cyclic order as tie-breaker.
            best_dist = {}
            for robot in order:
                earliest = max(now+self.config.planning_lead, self.ready[robot])+self.config.grasp_offset
                dists = [pair_distances[pair] for pair, spans in feasible.items()
                         if pair[1] == robot and pair in pair_distances and any(span.end+EPS >= earliest for span in spans)]
                if dists:
                    best_dist[robot] = min(dists)
            rank = {r: idx for idx, r in enumerate(order)}
            order.sort(key=lambda r: (round(best_dist.get(r, float('inf'))/.10) if r in best_dist else 10**9, rank[r]))
        for robot in order:
            if robot in blocked:
                continue
            earliest = max(now+self.config.planning_lead, self.ready[robot])+self.config.grasp_offset
            if any(pair[1] == robot and any(span.end+EPS >= earliest for span in spans)
                   for pair, spans in feasible.items()):
                allowed.add(robot)
                blocked.add(robot)
                blocked.update(self.conflict_neighbors[robot])
        if not allowed:
            return {}
        return {pair: spans for pair, spans in feasible.items() if pair[1] in allowed}

    def _check_execution(self, frame, result):
        now = frame.time
        for task_id,task in list(self.plan.items()):
            if task.start_time > now+EPS:
                continue
            reason = None
            if now > task.start_time+EPS:
                reason = 'MISSED_START_TIME'
            elif task.object_id not in frame.objects or task.object_id in self.picked:
                reason = 'MISSING_OR_ALREADY_PICKED'
            elif self._priority_blocked(task.robot_id):
                reason = 'STATIC_PRIORITY_BUSY'
            elif self.ready[task.robot_id] > now+EPS or now+self.config.task_duration > self.config.deadline+EPS:
                reason = 'ROBOT_BUSY_OR_DEADLINE'
            elif not (task.window.start-EPS <= task.grasp_time <= task.window.end+EPS):
                reason = 'GRASP_TIME_OUTSIDE_REACHABLE_WINDOW'
            elif self.config.grasp_offset == 0 and not is_reachable(frame.objects[task.object_id].pose.position,self.workspaces[task.robot_id]):
                reason = 'ACTUAL_POSITION_NOT_REACHABLE'
            self.plan.pop(task_id)
            if reason:
                self._cancel(task,reason); self.external_rejection = True
                continue
            task.status = 'STARTED_IN_REPLAY'
            self.active[task_id] = task
            self.history.append(task)
            self.ready[task.robot_id] = task.reserved_until
            result.events.append(dict(event='TASK_STARTED_IN_REPLAY',task_id=task_id,time=now))
            if self.priority_order:
                self.priority_cursor = (self.priority_order.index(task.robot_id)+1) % len(self.priority_order)
                result.events.append(dict(event='STATIC_PRIORITY_GRANTED', task_id=task_id,
                                          robot_id=task.robot_id, time=now))
        for task_id,task in list(self.active.items()):
            requires_placement = getattr(self.planner, 'requires_placement', False)
            if (self.planner is not None and not task.grasp_checked
                    and task.object_id not in frame.objects):
                task.failure_reason = 'OBJECT_OBSERVATION_LOST'
            if task.failure_reason is None and not task.grasp_checked and now+EPS >= task.grasp_time:
                observed = frame.objects.get(task.object_id)
                confirmed = bool(observed and is_reachable(observed.pose.position,self.workspaces[task.robot_id]))
                if confirmed and self.planner is not None:
                    confirmed = self.planner.at_grasp(task, observed)
                if confirmed is not None:
                    task.grasp_checked = True
                    task.grasp_confirmed = confirmed
                    if confirmed:
                        if not requires_placement:
                            self.picked.add(task.object_id)
                        result.events.append(dict(event='GEOMETRIC_GRASP_CONFIRMED_IN_REPLAY',task_id=task_id,time=now))
                    else:
                        task.failure_reason = 'TCP_MISSED_INTERCEPTION'

            if task.failure_reason is None and task.grasp_confirmed and requires_placement:
                placed = self.planner.after_grasp(task, frame.objects.get(task.object_id), now)
                if placed is True:
                    task.placement_confirmed = True
                    self.picked.add(task.object_id)
                    task.finish_time = now
                    task.reserved_until = now+self.config.post_task_wait
                    self.ready[task.robot_id] = task.reserved_until
                    result.events.append(dict(event='PHYSICAL_PLACEMENT_CONFIRMED', task_id=task_id,
                                              robot_id=task.robot_id, object_id=task.object_id, time=now))
                elif placed is False or now+EPS >= self.config.deadline:
                    task.failure_reason = task.failure_reason or 'PLACEMENT_NOT_COMPLETED'
                elif now+EPS >= task.finish_time:
                    task.finish_time = min(self.config.deadline, now+1./self.hz)
                    task.reserved_until = task.finish_time+self.config.post_task_wait
                    if task.reserved_until > self.ready[task.robot_id]+EPS:
                        self.ready[task.robot_id] = task.reserved_until
                        if any(queued.robot_id == task.robot_id and queued.start_time < task.reserved_until-EPS
                               for queued in self.plan.values()):
                            self.external_rejection = True

            if task.failure_reason is None and not task.grasp_confirmed:
                grasp_deadline = (min(task.window.end, self.config.deadline)
                                  if requires_placement else task.finish_time)
                if now+EPS >= grasp_deadline:
                    task.failure_reason = 'TCP_MISSED_INTERCEPTION'
                elif requires_placement and now+EPS >= task.finish_time:
                    task.finish_time = min(grasp_deadline, now+1./self.hz)
                    task.reserved_until = task.finish_time+self.config.post_task_wait
                    if task.reserved_until > self.ready[task.robot_id]+EPS:
                        self.ready[task.robot_id] = task.reserved_until
                        if any(queued.robot_id == task.robot_id and queued.start_time < task.reserved_until-EPS
                               for queued in self.plan.values()):
                            self.external_rejection = True

            if task.failure_reason is not None:
                # A failed attempt releases the arm and the object immediately.
                task.status = 'FAILED_IN_REPLAY'
                task.grasp_checked = True
                task.grasp_confirmed = False
                self.picked.discard(task.object_id)
                task.finish_time = now
                task.reserved_until = now
                self.ready[task.robot_id] = now
                self.external_rejection = True
                result.events.append(dict(event='GRASP_FAILED_IN_REPLAY', task_id=task_id,
                                          time=now, reason=task.failure_reason))
            elif task.placement_confirmed if requires_placement else now+EPS >= task.finish_time:
                task.status = 'FINISHED_IN_REPLAY'
            else:
                continue

            self.active.pop(task_id)
            if self.priority_order:
                self.external_rejection = True
                result.events.append(dict(event='STATIC_PRIORITY_RELEASED', task_id=task_id,
                                          robot_id=task.robot_id, time=now, status=task.status))
            if self.planner is not None:
                self.planner.cancel(task_id)
            result.events.append(dict(event='TASK_INTERVAL_ENDED',task_id=task_id,time=now))

    def _reconcile(self, proposals, windows, now):
        previous = {(task.object_id,task.robot_id,round(task.start_time,9)):task for task in self.plan.values()}
        new_plan = {}
        for proposal in proposals:
            key = proposal['object'],proposal['robot'],round(proposal['start'],9)
            window = next(window for window in windows[proposal['object'],proposal['robot']]
                          if window.contains(proposal['grasp']))
            if key in previous:
                task = previous[key]; task.window = window
            else:
                self.task_counter += 1
                task = Task(f'task_{self.task_counter:06d}',proposal['robot'],proposal['object'],
                    proposal['start'],proposal['grasp'],proposal['finish'],
                    proposal['finish']+self.config.post_task_wait,window)
            new_plan[task.task_id] = task
        for task in self.plan.values():
            if task.task_id not in new_plan:
                self._cancel(task,'REOPTIMIZED_NOT_STARTED_TASK')
        self.plan = new_plan

    def step(self, frame):
        now = frame.time
        if self.last_time is not None and now <= self.last_time:
            raise ValueError('Observation frame times must increase')
        if set(frame.objects)-self.object_ids:
            raise ValueError('Unexpected object; register all object IDs when constructing the coordinator')
        self.last_time = now
        result = StepResult(now)
        if self.planner is not None:
            began = perf_counter()
            self.planner.observe(frame)
            result.trajectory_ms = (perf_counter()-began)*1000
        stage_begin = perf_counter()
        deviations = self.bank.deviations(frame,{task.object_id for task in self.plan.values()})
        result.deviation_ms = (perf_counter()-stage_begin)*1000
        stage_begin = perf_counter()
        resets = self.bank.update(frame,self.picked)
        result.model_update_ms = (perf_counter()-stage_begin)*1000
        stage_begin = perf_counter()
        invalid = self.external_rejection
        for task_id,task in list(self.plan.items()):
            reason = ('POSE_DEVIATION' if task.object_id in deviations else
                      'TRACK_GAP_RESET' if task.object_id in resets else
                      'MISSING_OBSERVATION' if task.object_id not in frame.objects else None)
            if reason:
                self.plan.pop(task_id); self._cancel(task,reason); invalid = True
                result.events.append(dict(event=reason,object_id=task.object_id,time=now,
                                          errors=deviations.get(task.object_id)))
        # Existing due tasks were issued on an earlier frame. Check them before
        # rescheduling so a periodic refresh cannot perpetually postpone them.
        self._check_execution(frame,result)
        result.task_check_ms = (perf_counter()-stage_begin)*1000
        invalid = invalid or self.external_rejection
        # update_interval>0；实际刷新只能落在观测帧。连续覆盖建议T_eff<=prediction_horizon。
        # invalid可提前刷新；缩小周期是提高更新频率，不会自动改变任务风险约束。
        periodic = now+EPS >= self.next_update
        if (periodic or invalid) and now <= self.config.deadline-self.config.task_duration+EPS:
            began = perf_counter()
            self.update_count += 1
            self.next_update = now+self.config.update_interval
            stage_begin = perf_counter()
            forecasts = self.bank.snapshot(sorted(self._pending()),now)
            result.object_prediction_ms = (perf_counter()-stage_begin)*1000
            stage_begin = perf_counter()
            windows,samples = predict_windows(forecasts,self.workspaces,self.hz,self.config.deadline,
                                              use_saved_grid=self.config.reachability_step is not None)
            result.reachability_ms = (perf_counter()-stage_begin)*1000
            stage_begin = perf_counter()
            feasible = feasible_windows(windows,self.ready,now,self.config)
            if self.planner is not None:
                feasible = {pair: spans for pair, spans in feasible.items()
                            if self.planner.available(pair, now)}
            result.predictions,result.windows = samples,windows
            for task_id,task in list(self.plan.items()):
                components = feasible.get((task.object_id,task.robot_id),())
                selected = next((window for window in components if window.contains(task.grasp_time)),None)
                if (selected is None or not forecasts[task.object_id].has_time(task.grasp_time)
                        or task.start_time < max(now,self.ready[task.robot_id])-EPS):
                    self.plan.pop(task_id); self._cancel(task,'PREDICTED_WINDOW_INVALID'); invalid = True
                else:
                    task.window = selected
            pair_distances = self._pair_distances(feasible, samples, now)
            feasible = self._priority_windows(feasible, now, pair_distances)
            self.pool.maintain(feasible,{task.object_id for task in self.plan.values()},now)
            result.window_maintenance_ms = (perf_counter()-stage_begin)*1000
            result.prediction_ms = (perf_counter()-began)*1000
            reasons = self.pool.triggers(feasible,self.ready,now,invalid)
            if reasons:
                began = perf_counter()
                fixed_finish = max((task.finish_time for task in self.history),default=0.)
                stage_begin = perf_counter()
                proposals = solve_schedule(feasible,self.ready,now,self.hz,fixed_finish,self.solver,self.config,
                                           pair_distances=pair_distances)
                result.solver_ms = (perf_counter()-stage_begin)*1000
                if self.priority_order:
                    proposals = self._filter_priority_proposals(proposals)
                self._reconcile(proposals,feasible,now)
                self.solve_count += 1
                self.pool.attempted_solve(feasible,{task.object_id for task in self.plan.values()},now)
                result.allocation_ms = (perf_counter()-began)*1000
            result.reasons = (['PERIODIC_PREDICTION'] if periodic else [])+reasons
            self.external_rejection = False
            began = perf_counter()
            tasks = list(self.plan.values())
            sources = {task.object_id:frame.objects[task.object_id].orientation_source for task in tasks}
            assignments, rejected = self.targets.for_tasks(tasks, forecasts, now, sources)
            for rejection in rejected:
                task = self.plan.pop(rejection['task_id'])
                self._cancel(task, 'GRASP_TARGET_REJECTED: '+rejection['reason'])
                self.external_rejection = True
            result.tcp_ms = (perf_counter()-began)*1000
            if self.planner is not None and assignments:
                began = perf_counter()
                failures = self.planner.update(assignments, self.revision+1, now)
                for failure in failures:
                    self.reject_planned_task(failure['task_id'], 'MR_STORM_'+failure['reason'])
                assignments = [item for item in assignments if item['task_id'] in self.plan]
                result.trajectory_ms += (perf_counter()-began)*1000
            if assignments or self.pending_cancellations:
                self.revision += 1
                result.packet = dict(schema_version='1.0',revision=self.revision,generated_at=now,
                    time_domain='scene_seconds',coordinate_frame='WORLD',position_unit='m',quaternion_order='wxyz',
                    prediction_horizon=self.config.prediction_horizon,reasons=result.reasons,
                    cancelled_tasks=list(self.pending_cancellations),assignments=assignments,
                    robot_available_from=dict(self.ready),
                    active_tasks=[dict(task_id=t.task_id,robot_id=t.robot_id,object_id=t.object_id,
                        start_time=t.start_time,grasp_time=t.grasp_time,finish_time=t.finish_time) for t in self.active.values()],
                    execution_semantics='offline geometric replay; not a real robot execution command')
                self.pending_cancellations.clear()
        if self.config.planning_lead == 0:
            stage_begin = perf_counter()
            self._check_execution(frame,result)
            result.task_check_ms += (perf_counter()-stage_begin)*1000
        if result.packet is None and self.pending_cancellations:
            self.revision += 1
            result.packet = dict(schema_version='1.0',revision=self.revision,generated_at=now,
                time_domain='scene_seconds',coordinate_frame='WORLD',position_unit='m',quaternion_order='wxyz',
                prediction_horizon=self.config.prediction_horizon,reasons=['CANCELLATION_ONLY'],
                cancelled_tasks=list(self.pending_cancellations),assignments=[],
                robot_available_from=dict(self.ready),
                active_tasks=[dict(task_id=t.task_id,robot_id=t.robot_id,object_id=t.object_id,
                    start_time=t.start_time,grasp_time=t.grasp_time,finish_time=t.finish_time) for t in self.active.values()],
                execution_semantics='offline geometric replay; not a real robot execution command')
            self.pending_cancellations.clear()
        if self.planner is not None:
            began = perf_counter()
            self.planner.control(frame, self.active, result)
            result.trajectory_ms += (perf_counter()-began)*1000
            if result.packet is not None:
                result.packet['execution_semantics'] = 'Scheduled TCP goals for receding-horizon MPC'
        result.completed = bool(self.object_ids) and self.picked == self.object_ids and not self.active
        return result
