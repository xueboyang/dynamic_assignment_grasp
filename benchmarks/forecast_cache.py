"""Compare original from-origin queries against cached forecasts on identical frames.

This is offline causal replay of the recorded live observations, not a new PhysX
run. Observation frequency, AR step, window samples, VNS and TCP settings match.
"""
import argparse
from contextlib import contextmanager
import csv
import json
import math
from pathlib import Path
import platform
import sys
from time import perf_counter
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import scipy
from scipy.spatial.transform import Rotation
from assignment_pipeline import AssignmentCoordinator, PipelineConfig
import assignment_pipeline.coordinator as coordinator_module
from assignment_pipeline.export import new_output_directory
from assignment_pipeline.reachability import split_runs
from analyze_timing_peaks import read_csv, frames_from_rows
from dynamic_grasp_toolkit import Pose
from dynamic_grasp_toolkit.prediction.interface import PoseForecast
from dynamic_grasp_toolkit.prediction._core.online_ar_prediction import ARPrediction


def legacy_predict(self, time):
    """Unmodified numerical loop before the sequence-cache optimization."""
    remaining = time-self.origin_time
    if not np.isfinite(remaining) or remaining < -1e-9 or remaining > self.horizon+1e-9:
        raise ValueError('Time outside AR horizon')
    p = np.array(self.position)
    r = Rotation.from_quat(np.array(self.quaternion)[[1, 2, 3, 0]])
    history = np.array(self.history)
    coefficients = np.array(self.coefficients)
    scales = np.r_[np.full(3, self.config.translation_rate_scale),
                   np.full(3, self.config.rotation_rate_scale)]
    while remaining > 1e-12:
        normalized = history/scales
        rate = (np.sum(coefficients[:, :-1]*normalized.T, axis=1)+coefficients[:, -1])*scales
        dt = min(self.config.model_step, remaining)
        p += rate[:3]*dt
        r = Rotation.from_rotvec(rate[3:]*dt)*r
        history = np.vstack((rate, history[:-1]))
        remaining -= dt
    return Pose(time, p, r.as_quat()[[3, 0, 1, 2]])


def full_pose_windows(forecasts, workspaces, hz, deadline, *, use_saved_grid=False):
    """Original full-pose window path, retained only as a benchmark reference."""
    robots = list(workspaces)
    lower = np.array([workspaces[r]['target_region'][0] for r in robots])
    upper = np.array([workspaces[r]['target_region'][1] for r in robots])
    centers = np.array([workspaces[r]['object_center_sphere_center'] for r in robots])
    radius2 = np.array([workspaces[r]['radius']**2 for r in robots])
    windows, samples = {}, {}
    for name, forecast in forecasts.items():
        first = math.ceil(forecast.origin_time*hz-1e-6)
        last = math.floor(min(deadline, forecast.origin_time+forecast.horizon)*hz+1e-6)
        times = forecast.times if use_saved_grid else np.arange(first, last+1)/hz
        poses = [forecast.predict(float(t)) for t in times]
        points = np.array([p.position for p in poses])[:, None, :]
        mask = np.all((points >= lower)&(points <= upper), axis=2)&(np.sum((points-centers)**2, axis=2) <= radius2)
        samples[name] = poses
        for index, robot in enumerate(robots):
            segments = split_runs(times, mask[:, index])
            if segments:
                windows[name, robot] = segments
    return windows, samples


@contextmanager
def forecast_mode(mode):
    if mode == 'original':
        def original_pose_arrays(self, times):
            poses = [self._kernel.predict(float(t)) for t in times]
            return np.array([p.position for p in poses]), np.array([p.quaternion for p in poses])
        with patch.object(ARPrediction, 'predict', legacy_predict), patch.object(
                PoseForecast, 'predict', lambda self, time: self._kernel.predict(float(time))), patch.object(
                PoseForecast, 'predict_pose_arrays', original_pose_arrays), patch.object(
                coordinator_module, 'predict_windows', full_pose_windows):
            yield
    else:
        yield


def approximately_equal(a, b):
    if isinstance(a, (int, float)) and not isinstance(a, bool):
        return isinstance(b, (int, float)) and math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(approximately_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(approximately_equal(x, y) for x, y in zip(a, b))
    return a == b


def compare_outputs(before, after):
    max_position, max_angle = 0., 0.
    for a, b in zip(before, after):
        if (a.time != b.time or a.reasons != b.reasons or a.windows != b.windows
                or not approximately_equal(a.packet, b.packet)
                or not approximately_equal(a.events, b.events) or a.completed != b.completed
                or a.predictions.keys() != b.predictions.keys()):
            raise AssertionError(f'Downstream behavior differs at t={a.time}')
        for name in a.predictions:
            old, new = a.predictions[name], b.predictions[name]
            if len(old) != len(new):
                raise AssertionError('Different prediction sample counts')
            for p, q in zip(old, new):
                max_position = max(max_position, float(np.linalg.norm(p.position-q.position)))
                max_angle = max(max_angle, float((p.rotation*q.rotation.inv()).magnitude()))
    if len(before) != len(after) or max_position > 1e-10 or max_angle > 1e-10:
        raise AssertionError('Forecast numerical equivalence failed')
    return dict(all_frames_and_packets_equivalent=True, max_position_difference_m=max_position,
                max_orientation_difference_rad=max_angle)


def replay(frames, workspaces, summary, config, mode):
    coordinator = AssignmentCoordinator(workspaces, summary['metadata']['object_names'], summary['sample_hz'], config)
    timings, outputs = [], []
    with forecast_mode(mode):
        for frame in frames:
            began = perf_counter()
            result = coordinator.step(frame)
            elapsed = (perf_counter()-began)*1000
            outputs.append(result)
            timings.append(dict(time=frame.time, step_ms=elapsed, prediction_window_ms=result.prediction_ms,
                vns_ms=result.allocation_ms, tcp_ms=result.tcp_ms, prediction_objects=len(result.predictions),
                object_pose_prediction_ms=result.object_prediction_ms, reachability_ms=result.reachability_ms,
                window_maintenance_ms=result.window_maintenance_ms))
    return dict(mode=mode, logical_grasps=len(coordinator.picked), vns_solves=coordinator.solve_count,
        first_planning=next(row for row in timings if row['prediction_objects']),
        all_frame_p95_ms=float(np.quantile([r['step_ms'] for r in timings], .95)),
        max_ms=max(r['step_ms'] for r in timings),
        total_ms=sum(r['step_ms'] for r in timings), timings=timings), outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--repeats', type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    output = new_output_directory(args.output_dir or args.directory/'forecast_cache_comparison')
    cases = []
    for count in [2, 4, 8, 16]:
        folder = args.directory/f'robots_{count}'
        summary = json.loads((folder/'summary.json').read_text(encoding='utf-8'))
        workspaces = json.loads((folder/'robot_workspaces.json').read_text(encoding='utf-8'))['robots']
        config = PipelineConfig.from_dict({'reachability_step': None, **summary['config']})
        frames = list(frames_from_rows(read_csv(folder/'observed_motion.csv')))
        trials, equivalence = [], []
        for trial in range(args.repeats):
            # Alternate execution order to reduce systematic warmup/order bias.
            modes = ['original', 'cached'] if trial % 2 == 0 else ['cached', 'original']
            results = {}
            for mode in modes:
                row, outputs = replay(frames, workspaces, summary, config, mode)
                row['trial'] = trial; trials.append(row); results[mode] = outputs
            equivalence.append(compare_outputs(results['original'], results['cached']))
        medians = {mode: float(np.median([row['first_planning']['step_ms'] for row in trials if row['mode'] == mode]))
                   for mode in ['original', 'cached']}
        case = dict(robots=count, repetitions_per_mode=args.repeats,
            first_planning_median_ms=medians, speedup=medians['original']/medians['cached'],
            equivalence=equivalence, trials=trials)
        cases.append(case)
        print(json.dumps({k: v for k, v in case.items() if k not in ['trials', 'equivalence']}), flush=True)
    report = dict(scope='Paired offline causal replay, not live PhysX measurements; identical input and config.',
        environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__), cases=cases)
    (output/'comparison.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    rows = [dict(robots=c['robots'], repeats=c['repetitions_per_mode'],
        original_first_planning_median_ms=c['first_planning_median_ms']['original'],
        cached_first_planning_median_ms=c['first_planning_median_ms']['cached'], speedup=c['speedup'],
        all_outputs_equivalent=all(e['all_frames_and_packets_equivalent'] for e in c['equivalence']),
        max_position_difference_m=max(e['max_position_difference_m'] for e in c['equivalence']),
        max_orientation_difference_rad=max(e['max_orientation_difference_rad'] for e in c['equivalence'])) for c in cases]
    with (output/'comparison.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(str(output), flush=True)


if __name__ == '__main__':
    main()
