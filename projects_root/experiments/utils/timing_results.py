"""Flatten saved rollout reports and summarize steady-state per-rollout costs."""

import math


def timing_rows(stats, context):
    for agent, metrics in stats.items():
        for metadata, report in metrics.get('rollout_timing', []):
            step = {**context, 'agent': agent,
                    **{f'meta.{key}': value for key, value in metadata.items()},
                    **{key: value for key, value in report.items() if key != 'stages'}}
            for stage in report.get('stages', []):
                yield {**step, **stage}


def _percentile(values, fraction):
    values = sorted(values)
    position = (len(values) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def summarize_timings(metrics):
    """Sum repeated priority calls per iteration, then report per-rollout mean/P95.

    Iteration=None stages are summarized per MPC step (including metrics and
    input handling). Warmup records are preserved in raw CSV but excluded here.
    CPU and CUDA scopes are reported independently; neither is added to the other.
    """
    values = {}
    for _, report in metrics.get('rollout_timing', []):
        if report.get('warmup', False):
            continue
        for key in ('step_wall_ms', 'entry_wait_ms', 'tail_wait_ms', 'input_host_ms',
                    'goal_update_host_ms', 'publish_host_ms'):
            if key in report:
                values.setdefault(f'timing_{key}', []).append(report[key])
        grouped = {}
        per_neighbor = {}
        postprocess_children = {}
        postprocess_parents = []
        for record in report.get('stages', []):
            if record['stage'] == 'robot_collision_postprocess':
                postprocess_parents.append(record)
            elif record['stage'].startswith('postprocess_') and record.get('cpu_ms') is not None:
                parent_id = record.get('parent_id')
                postprocess_children[parent_id] = postprocess_children.get(parent_id, 0.0) + record['cpu_ms']
            if record.get('iteration') is not None and record['stage'] == 'robot_collision_penalty':
                for count in ('candidate_neighbors', 'evaluated_neighbors', 'penalty_active_cells', 'penalty_full_grid'):
                    if count in record:
                        values.setdefault(f'{count}_per_rollout', []).append(record[count])
            if record.get('iteration') is not None and record['stage'] == 'robot_collision_distance':
                for count in ('sphere_pairs_evaluated', 'sphere_pairs_full_grid'):
                    if count in record:
                        values.setdefault(f'{count}_per_rollout', []).append(record[count])
            for clock in ('cpu_ms', 'cuda_ms'):
                value = record.get(clock)
                if value is None:
                    continue
                key = (record.get('attempt', 0), record.get('iteration'), record['stage'], clock)
                grouped[key] = grouped.get(key, 0.0) + value
                if record.get('neighbor_id') is not None and record.get('iteration') is not None:
                    neighbor_key = (*key, record['neighbor_id'])
                    per_neighbor[neighbor_key] = per_neighbor.get(neighbor_key, 0.0) + value
        for record in postprocess_parents:
            children_ms = postprocess_children.get(record.get('id'))
            if children_ms is not None and record.get('cpu_ms') is not None:
                key = (record.get('attempt', 0), record.get('iteration'),
                       'robot_collision_postprocess_unattributed', 'cpu_ms')
                remainder_ms = max(0.0, record['cpu_ms'] - children_ms)
                grouped[key] = grouped.get(key, 0.0) + remainder_ms
        for (_, iteration, stage, clock), value in grouped.items():
            unit = 'per_rollout' if iteration is not None else 'per_step'
            values.setdefault(f'timing_{stage}_{clock}_{unit}', []).append(value)
        for (_, _, stage, clock, _), value in per_neighbor.items():
            values.setdefault(f'timing_{stage}_{clock}_per_neighbor', []).append(value)
    row = {}
    for key, samples in values.items():
        samples = [float(value) for value in samples if math.isfinite(float(value))]
        if samples:
            row[f'{key}_mean'] = sum(samples) / len(samples)
            row[f'{key}_p95'] = _percentile(samples, 0.95)
            row[f'{key}_max'] = max(samples)
            row[f'{key}_samples'] = len(samples)
            row[f'{key}_total'] = sum(samples)
    return row
