"""Per-run metrics adapted from summarize_scale_results.py for this repository.

Unlike the offline reference, this module neither scans/sorts directories nor
loads legacy YAML. The collector supplies the exact saved stats and run metadata.
Missing metrics remain absent; they are never interpreted as zero/success.
"""

import math
from collections import defaultdict
from numbers import Real
import re
from statistics import quantiles

if __package__:
    from .timing_results import summarize_timings
    from .system_timing import summarize_system_timing
else:
    from timing_results import summarize_timings
    from system_timing import summarize_system_timing


RUN_NAME_RE = re.compile(
    r'R_(?P<robot_fam>.+?)_N(?P<n_arms>\d+)_A(?P<alg>[^_]+)'
    r'_T(?P<task_type>[^_]+)_s(?P<seed>\d+)_l(?P<level>\d+)'
)


def run_context(run_dir, meta, run_name=None, status='completed'):
    """One stable ID per experiment directory, including repeats/seeds/variants."""
    row = {'run_id': str(run_dir.resolve()), 'run_dir': str(run_dir.resolve()),
           'run_status': status, 'robot_fam': '', 'n_arms': len(meta.get('cu_agents', [])),
           'alg': '', 'task_type': meta.get('sim_task', {}).get('task_type', ''),
           'seed': meta.get('pose_utils', {}).get('seed', ''),
           'level': meta.get('sim_task', {}).get('level', ''),
           'variant_tag': meta.get('experiment_variant', '')}
    budget = meta.get('mppi_budget')
    if budget:
        row['mppi_n_iters'] = budget['n_iters']
        row['mppi_num_particles'] = budget['num_particles']
        row['mppi_candidates_per_attempt'] = budget['n_iters'] * budget['num_particles']
    match = RUN_NAME_RE.search(run_name or run_dir.name)
    if match:
        row.update(match.groupdict())
        for key in ('n_arms', 'seed', 'level'):
            row[key] = int(row[key])
    return row


def numeric(value):
    if hasattr(value, 'numel') and value.numel() == 1:
        value = value.item()
    if isinstance(value, Real) and math.isfinite(float(value)):
        return float(value)
    return None


def numbers(value):
    if hasattr(value, 'tolist'):
        value = value.tolist()
    number = numeric(value)
    if number is not None:
        return [number]
    if isinstance(value, dict):
        return [n for item in value.values() for n in numbers(item)]
    if isinstance(value, (list, tuple)):
        return [n for item in value for n in numbers(item)]
    return []


def entries_values(entries):
    return [record[1] for record in entries]


def frozen_mppi_rows(stats, context):
    """Flatten only the scalar diagnostics; arrays are retained in stats.pkl."""
    for agent, metrics in stats.items():
        for metadata, report in metrics.get('frozen_mppi', []):
            snapshot = {**context, 'agent': agent, 'world_step': metadata.get('w_step'),
                        'tphysics': metadata.get('tphysics'), 'status': report['status'],
                        'ab_max_cost_delta': report.get('ab_max_cost_delta'),
                        'ab_same_winner': report.get('ab_same_winner')}
            for record in report.get('rows', [report]):
                scalars = {key: value for key, value in record.items()
                           if value is None or isinstance(value, (str, Real))}
                yield {**snapshot, **scalars}


def position_errors(value):
    if hasattr(value, 'tolist'):
        value = value.tolist()
    if isinstance(value, dict):
        return [n for item in value.values() for n in position_errors(item)]
    if isinstance(value, (list, tuple)):
        if len(value) == 2 and all(numeric(v) is not None for v in value):
            return [float(value[0])]
        return [n for item in value for n in position_errors(item)]
    return []


def _link_position_tracks(entries):
    """Read actual link positions from (link poses, target names, target poses)."""
    tracks = defaultdict(list)
    for index, (metadata, value) in enumerate(entries):
        time = numeric(metadata.get('tphysics'))
        if time is None or not isinstance(value, (tuple, list)) or not value:
            continue
        if not isinstance(value[0], dict):
            continue
        for link, pose in value[0].items():
            if not isinstance(pose, (tuple, list)) or not pose:
                continue
            position = pose[0]
            if hasattr(position, 'tolist'):
                position = position.tolist()
            if not isinstance(position, (tuple, list)) or len(position) != 3:
                continue
            xyz = tuple(map(numeric, position))
            if None not in xyz:
                tracks[link].append((index, time, xyz))
    return tracks.values()


def _continuous_segments(track):
    """Do not interpolate across invalid records or a reset of physics time."""
    segment = []
    previous_index = None
    for index, time, position in track:
        if segment and (index != previous_index + 1 or time < segment[-1][0]):
            yield segment
            segment = []
        if segment and time == segment[-1][0]:
            segment[-1] = (time, position)
        else:
            segment.append((time, position))
        previous_index = index
    if segment:
        yield segment


def _midpoint_derivative(series):
    return [((time + next_time) / 2, tuple((b - a) / (next_time - time)
                                          for a, b in zip(value, next_value)))
            for (time, value), (next_time, next_value) in zip(series, series[1:])]


def summarize_end_effector_trajectories(agents):
    """Summarize executed Cartesian trajectories of links with task targets."""
    lengths, speeds, accelerations, jerks, snaps = [], [], [], [], []
    for entries in agents:
        for track in _link_position_tracks(entries):
            segment_lengths = []
            for positions in _continuous_segments(track):
                if len(positions) < 2:
                    continue
                segment_lengths.append(sum(math.dist(p, q) for (_, p), (_, q) in zip(positions, positions[1:])))
                velocity = _midpoint_derivative(positions)
                acceleration = _midpoint_derivative(velocity)
                jerk = _midpoint_derivative(acceleration)
                snap = _midpoint_derivative(jerk)
                speeds.extend(math.hypot(*value) for _, value in velocity)
                accelerations.extend(math.hypot(*value) for _, value in acceleration)
                jerks.extend(math.hypot(*value) for _, value in jerk)
                snaps.extend(math.hypot(*value) for _, value in snap)
            if segment_lengths:
                lengths.append(sum(segment_lengths))

    row = {}
    if lengths:
        row['ee_trajectory_link_count'] = len(lengths)
        row['ee_path_length_total_m'] = sum(lengths)
        row['ee_path_length_mean_m'] = sum(lengths) / len(lengths)
        row['ee_path_length_max_m'] = max(lengths)
    if speeds:
        row['ee_speed_samples'] = len(speeds)
        row['ee_speed_min_mps'] = min(speeds)
        row['ee_speed_max_mps'] = max(speeds)
    if accelerations:
        row['ee_accel_samples'] = len(accelerations)
        row['ee_accel_min_mps2'] = min(accelerations)
        row['ee_accel_max_mps2'] = max(accelerations)
        row['ee_accel_rms_mps2'] = math.sqrt(sum(a ** 2 for a in accelerations) / len(accelerations))
    if jerks:
        row['ee_jerk_samples'] = len(jerks)
        row['ee_jerk_rms_mps3'] = math.sqrt(sum(j ** 2 for j in jerks) / len(jerks))
    if snaps:
        row['ee_snap_samples'] = len(snaps)
        row['ee_snap_rms_mps4'] = math.sqrt(sum(s ** 2 for s in snaps) / len(snaps))
    return row


def summarize_agent(stats):
    row = {}
    row.update(summarize_timings(stats))
    planning = stats.get('total_planning_time', [])
    if planning:
        metadata, value = planning[-1]
        total = numeric(value)
        if total is not None:
            row['final_total_planning_time'] = total
            for source, label in (('a_step', 'agent'), ('w_step', 'world')):
                steps = numeric(metadata.get(source))
                if steps is not None:
                    row[f'planning_{label}_steps'] = steps
                    if steps > 0:
                        row[f'planning_time_per_{label}_step'] = total / steps
            steps = numeric(metadata.get('a_step')) or numeric(metadata.get('w_step'))
            if steps and steps > 0:
                row['planning_time_per_step'] = total / steps
                if total > 0:
                    row['ctrl_freq_est_hz'] = steps / total
    for metric in ('env_cols', 'arm_cols'):
        if stats.get(metric):
            row[f'{metric}_count'] = sum(bool(v) for v in numbers(entries_values(stats[metric])))
    return row


def summarize_run(stats, context):
    """One run row, matching the reference's planning/error/event metric names."""
    row = dict(context)
    task = stats.get('task_stats', {})
    if task.get('arm_err'):
        errors = position_errors(task['arm_err'][-1][1])
        if errors:
            row['final_mean_pos_err'] = sum(errors) / len(errors)
            row['final_max_pos_err'] = max(errors)
        if context.get('task_type') == 'follow':
            tracking = [error for _, frame in task['arm_err']
                        for error in position_errors(frame) if error >= 0.0]
            if tracking:
                count = len(tracking)
                row['tracking_pos_err_samples'] = count
                row['tracking_pos_err_mean_m'] = sum(tracking) / count
                row['tracking_pos_err_rmse_m'] = math.sqrt(sum(error ** 2 for error in tracking) / count)
                row['tracking_pos_err_p95_m'] = (quantiles(tracking, n=20, method='inclusive')[-1]
                                                 if count > 1 else tracking[0])
    for name in ('arm_reached', 'arm_changed', 'arm_picks', 'arm_drops'):
        if name in task:
            row[f'{name}_total'] = len(numbers(entries_values(task[name])))

    agents = []
    all_timing_entries = []
    agent_poses = []
    planned_lengths = []
    frozen_frames = []
    for name, metrics in stats.items():
        # Legacy agents were named '' / '_2' / '_3', not 'agent_*'.
        if name not in ('task_stats', 'system_stats') and (
                str(name).startswith('agent_') or any(k in metrics for k in ('total_planning_time', 'env_cols', 'arm_cols', 'link_target_poses'))):
            agents.append(summarize_agent(metrics))
            all_timing_entries.extend(metrics.get('rollout_timing', []))
            agent_poses.append(metrics.get('link_target_poses', []))
            planned_lengths.extend(numbers(entries_values(metrics.get('planned_ee_path_length_m', []))))
            frozen_frames.extend(entries_values(metrics.get('frozen_mppi', [])))
    row.update(summarize_end_effector_trajectories(agent_poses))
    if planned_lengths:
        row['planned_ee_path_length_mean_m'] = sum(planned_lengths) / len(planned_lengths)
        row['planned_ee_path_length_samples'] = len(planned_lengths)
    if frozen_frames:
        completed = [frame for frame in frozen_frames if frame['status'] == 'ok']
        row['frozen_mppi_snapshots'] = len(frozen_frames)
        row['frozen_mppi_completed'] = len(completed)
        if completed:
            row['frozen_mppi_ab_max_cost_delta'] = max(frame['ab_max_cost_delta'] for frame in completed)
            row['frozen_mppi_ab_same_winner_count'] = sum(frame['ab_same_winner'] for frame in completed)
    # Pool actual observations for global percentiles, not averages of agent P95s.
    row.update(summarize_timings({'rollout_timing': all_timing_entries}))
    keys = dict.fromkeys(key for agent in agents for key in agent)
    for key in keys:
        values = [agent[key] for agent in agents if key in agent]
        row[f'agent_mean_{key}'] = sum(values) / len(values)
        row[f'agent_max_{key}'] = max(values)
    planning = [a for a in agents if 'final_total_planning_time' in a]
    if planning:
        total = sum(a['final_total_planning_time'] for a in planning)
        row['system_agent_count_with_planning_stats'] = len(planning)
        row['system_final_total_planning_time'] = total
        world_steps = [a['planning_world_steps'] for a in planning if a.get('planning_world_steps', 0) > 0]
        if world_steps:
            steps = max(world_steps)
            row['system_planning_world_steps'] = steps
            row['system_planning_time_per_world_step'] = total / steps
            if total > 0:
                row['system_planning_freq_est_hz'] = steps / total
        agent_steps = sum(a.get('planning_agent_steps', 0) for a in planning if a.get('planning_agent_steps', 0) > 0)
        if agent_steps > 0:
            row['system_total_agent_planning_steps'] = agent_steps
            row['system_weighted_planning_time_per_agent_step'] = total / agent_steps

    row.update(summarize_system_timing(stats))
    # Preserve scalar system diagnostics, including future timing/count metrics.
    for metric, entries in stats.get('system_stats', {}).items():
        values = [numeric(v) for v in entries_values(entries)]
        values = [v for v in values if v is not None]
        if values:
            prefix = f'system_{metric}'
            row[f'{prefix}_total'] = sum(values)
            row[f'{prefix}_mean_per_world_step'] = sum(values) / len(values)
            row[f'{prefix}_max_per_world_step'] = max(values)
            row[f'{prefix}_steps'] = len(values)
    return row
