"""The original task-pool triggers, separated from optimization and I/O."""
import math


class TaskPool:
    def __init__(self, config):
        self.config = config
        self.entered, self.attempted = {},set()
        self.last_solve = -math.inf

    def maintain(self, windows, planned_objects, now):
        candidates = {object_id for object_id,robot in windows}-set(planned_objects)
        self.entered = {object_id:self.entered.get(object_id,now) for object_id in sorted(candidates)}

    def triggers(self, windows, ready, now, invalid=False):
        if invalid:
            return ['INVALID_OR_REJECTED_PLAN']  # legacy invalidation bypasses cooldown
        if not self.entered or now-self.last_solve < self.config.min_replan_interval-1e-6:
            return []
        new_tasks = set(self.entered)-self.attempted
        reasons = []
        if len(new_tasks) >= self.config.pool_batch_size:
            reasons.append('POOL_BATCH')
        if any(now-entered >= self.config.pool_max_wait-1e-6 for entered in self.entered.values()):
            reasons.append('POOL_WAIT')
        for object_id in self.entered:
            latest = max(window.end-self.config.grasp_offset for (i,r),segments in windows.items()
                         if i == object_id for window in segments)
            if latest-now <= self.config.urgent_seconds+1e-6:
                reasons.append('URGENT_WINDOW'); break
        idle = any(i in self.entered and window.start-self.config.grasp_offset <= now+1e-6
                   and ready[r] <= now+1e-6 for (i,r),segments in windows.items() for window in segments)
        if idle and (new_tasks or now-self.last_solve >= self.config.pool_max_wait-1e-6):
            reasons.append('IDLE_ROBOT_OPPORTUNITY')
        return reasons

    def attempted_solve(self, windows, planned_objects, now):
        selected = set(planned_objects)
        self.entered = {i:now for i,r in windows if i not in selected}
        self.attempted = set(self.entered)
        self.last_solve = now
