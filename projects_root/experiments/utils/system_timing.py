"""System/world-step timing from aligned per-agent intervals.

Sum measures accumulated scoped time; union measures occupied elapsed time;
span includes intervening gaps. None of these is GPU thread/SM utilization.
Only intervals in the same clock domain may be combined.
"""

import math
import os
from time import perf_counter_ns


def interval_metrics(intervals):
    """Intervals use milliseconds on one common clock; touching endpoints do not overlap."""
    intervals = [(float(start), float(end)) for start, end in intervals
                 if math.isfinite(start) and math.isfinite(end) and end >= start]
    if not intervals:
        return {}
    intervals.sort()
    total = sum(end - start for start, end in intervals)
    start, end = intervals[0]
    union = 0.0
    for next_start, next_end in intervals[1:]:
        if next_start <= end:
            end = max(end, next_end)
        else:
            union += end - start
            start, end = next_start, next_end
    union += end - start
    span = max(end for _, end in intervals) - intervals[0][0]
    active = maximum = 0
    boundaries = [(start, 1) for start, end in intervals if end > start]
    boundaries += [(end, -1) for start, end in intervals if end > start]
    for _, delta in sorted(boundaries):
        active += delta
        maximum = max(maximum, active)
    return {'sum_ms': total, 'active_union_ms': union, 'span_ms': span,
            'overlap_ms': max(0.0, total - union), 'gap_ms': max(0.0, span - union),
            'max_concurrency': maximum, 'parallelism': total / union if union > 0 else None,
            'interval_count': len(intervals)}


def stage_metrics(reports, origin_ns, expected_agents):
    """Return per-world-step totals and iteration-aligned cross-agent groups."""
    groups = {}
    for agent, report in reports:
        for stage in report.get('stages', []):
            keys = [('world_step', None, None, stage['stage']),
                    ('iteration', stage.get('attempt', 0), stage.get('iteration'), stage['stage'])]
            for grouping, attempt, iteration, name in keys:
                # Iteration-null scopes already have a world-step aggregate.
                if grouping == 'iteration' and iteration is None:
                    continue
                key = (grouping, attempt, iteration, name)
                group = groups.setdefault(key, {'agents': set(), 'cpu': [], 'cuda': [], 'calls': 0})
                group['agents'].add(agent)
                group['calls'] += 1
                if 'cpu_start_ns' in stage and 'cpu_end_ns' in stage:
                    group['cpu'].append(((stage['cpu_start_ns'] - origin_ns) / 1e6,
                                         (stage['cpu_end_ns'] - origin_ns) / 1e6))
                if 'cuda_start_offset_ms' in stage and 'cuda_end_offset_ms' in stage:
                    group['cuda'].append((stage['cuda_start_offset_ms'], stage['cuda_end_offset_ms']))
    rows = []
    for (grouping, attempt, iteration, name), group in groups.items():
        row = {'grouping': grouping, 'attempt': attempt, 'iteration': iteration, 'stage': name,
               'observed_agents': len(group['agents']), 'expected_agents': len(expected_agents),
               'agents': sorted(group['agents']), 'complete': group['agents'] == set(expected_agents),
               'scope_count': group['calls']}
        for clock in ('cpu', 'cuda'):
            clock_metrics = interval_metrics(group[clock])
            row[f'{clock}_complete'] = clock_metrics.get('interval_count', 0) == group['calls']
            row.update((f'{clock}_{key}', value) for key, value in clock_metrics.items())
        rows.append(row)
    return rows


class SystemPlanningFrame:
    """One synchronous simulator world step; common GPU reference is same-device only."""

    def __init__(self, world_step, expected_agents, device='cpu', cuda_events=True):
        self.origin_ns = perf_counter_ns()
        self.world_step = world_step
        self.expected_agents = list(expected_agents)
        self.device = str(device)
        self.cuda_reference = None
        self.clock_domain = f'{os.getpid()}:{world_step}:{self.origin_ns}'
        self.calls = []
        self.reports = []
        self.events = []
        if cuda_events and self.device.startswith('cuda'):
            import torch
            self.cuda_reference = torch.cuda.Event(enable_timing=True)
            self.cuda_reference.record(torch.cuda.current_stream(device=device))

    def add_call(self, agent, started_ns, ended_ns, recorder):
        if agent not in self.expected_agents:
            raise ValueError(f'Unexpected planning agent: {agent}')
        report = recorder.last_report
        self.calls.append({'agent': agent,
                           'start_offset_ms': (started_ns - self.origin_ns) / 1e6,
                           'end_offset_ms': (ended_ns - self.origin_ns) / 1e6,
                           'report_step_index': recorder.step_index,
                           'warmup': recorder.step_index < recorder.warmup_steps,
                           'profiled': report is not None})
        if report is not None:
            report['system_world_step'] = self.world_step
            report['system_clock_domain'] = self.clock_domain
            self.reports.append((agent, report))
            if self.cuda_reference is not None and str(recorder.device) == self.device:
                self.events.extend(recorder.last_cuda_events or [])
        recorder.last_cuda_events = None

    def finish(self):
        # Stop the live measurement before GPU timestamp extraction/grouping.
        finished_ns = perf_counter_ns()
        for record, events in self.events:
            # Per-agent profiler already waited for the root end event.
            record['cuda_start_offset_ms'] = self.cuda_reference.elapsed_time(events[0])
            record['cuda_end_offset_ms'] = self.cuda_reference.elapsed_time(events[1])
        calls = interval_metrics([(r['start_offset_ms'], r['end_offset_ms']) for r in self.calls])
        called = {r['agent'] for r in self.calls}
        profiled = {agent for agent, _ in self.reports}
        result = {'world_step': self.world_step, 'clock_domain': self.clock_domain,
                  'measurement_mode': 'aligned_cuda_events' if self.cuda_reference is not None else 'host_only',
                  'expected_agents': len(self.expected_agents), 'called_agents': len(called),
                  'profiled_agents': len(profiled), 'calls_complete': called == set(self.expected_agents),
                  'complete': profiled == set(self.expected_agents),
                  'warmup': any(r['warmup'] for r in self.calls),
                  'agent_loop_wall_ms': (finished_ns - self.origin_ns) / 1e6,
                  'agent_calls': self.calls,
                  'stages': stage_metrics(self.reports, self.origin_ns, self.expected_agents)}
        result.update((f'planning_calls_{key}', value) for key, value in calls.items())
        if calls:
            result['planning_round_wall_ms'] = calls['span_ms']
        return result


def system_frame_rows(stats, context):
    for metadata, frame in stats.get('system_stats', {}).get('planning_round_timing', []):
        yield {**context, **{f'meta.{key}': value for key, value in metadata.items()},
               **{key: value for key, value in frame.items() if key != 'stages'}}


def system_stage_rows(stats, context):
    for metadata, frame in stats.get('system_stats', {}).get('planning_round_timing', []):
        common = {**context, **{f'meta.{key}': value for key, value in metadata.items()},
                  'warmup': frame['warmup'], 'world_step': frame['world_step'],
                  'frame_complete': frame['complete'], 'clock_domain': frame['clock_domain']}
        for row in frame.get('stages', []):
            yield {**common, **row}


def summarize_system_timing(stats):
    if __package__:
        from .timing_results import _percentile
    else:
        from timing_results import _percentile
    values = {}
    for _, frame in stats.get('system_stats', {}).get('planning_round_timing', []):
        if frame.get('warmup', False):
            continue
        if frame.get('calls_complete', False):
            for key, value in frame.items():
                if key in ('agent_loop_wall_ms', 'planning_round_wall_ms') or key.startswith('planning_calls_'):
                    if isinstance(value, (float, int)) and math.isfinite(value):
                        values.setdefault('system_' + key, []).append(value)
        if not frame.get('complete', False):
            continue
        for stage in frame.get('stages', []):
            if not stage.get('complete', False):
                continue
            unit = 'per_world_step' if stage['grouping'] == 'world_step' else 'per_system_iteration'
            for key, value in stage.items():
                clock = key.split('_', 1)[0]
                if (clock in ('cpu', 'cuda') and not key.endswith('_complete')
                        and stage.get(clock + '_complete', False)
                        and isinstance(value, (float, int)) and math.isfinite(value)):
                    name = f"system_timing_{stage['stage']}_{key}_{unit}"
                    values.setdefault(name, []).append(value)
    row = {}
    for key, samples in values.items():
        row.update({key+'_mean': sum(samples)/len(samples), key+'_p95': _percentile(samples, 0.95),
                    key+'_max': max(samples), key+'_samples': len(samples), key+'_total': sum(samples)})
    return row
