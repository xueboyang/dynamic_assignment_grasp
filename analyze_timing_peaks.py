"""Audit existing live timings and profile causal replay; no simulator required.

Replay timings are a separate experiment, never replacements for the live run.
Only the current observation frame is handed to the coordinator at each step.
"""
import argparse
import cProfile
import csv
from itertools import groupby
import json
from pathlib import Path
import platform
import pstats
from time import perf_counter

import numpy as np
import scipy
from assignment_pipeline import AssignmentCoordinator, PipelineConfig
from assignment_pipeline.export import new_output_directory
from assignment_pipeline.types import ObjectObservation, ObservationFrame
from dynamic_grasp_toolkit import Pose


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def percentile(values, q):
    return float(np.quantile(values, q)) if values else None


def frames_from_rows(rows):
    for index, group in groupby(rows, key=lambda row: int(row['frame'])):
        objects = {}
        for row in group:
            now = float(row['time_seconds'])
            objects[row['object']] = ObjectObservation(
                Pose(now, [float(row[k]) for k in 'xyz'],
                     [float(row[k]) for k in ['qw', 'qx', 'qy', 'qz']]),
                tuple(float(row[k]) for k in ['vx', 'vy', 'vz']), 'live_physx_wxyz')
            raw = float(row['raw_time_seconds'])
        yield ObservationFrame(index, now, raw, objects)


def profile_rows(profile):
    stats = pstats.Stats(profile)
    result = []
    for (file, line, name), (primitive, calls, self_s, cumulative_s, callers) in stats.stats.items():
        result.append(dict(file=file, line=line, function=name, primitive_calls=primitive,
                           calls=calls, self_ms=self_s*1000, cumulative_ms=cumulative_s*1000))
    return sorted(result, key=lambda row: row['cumulative_ms'], reverse=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    output = new_output_directory(args.output_dir or args.directory/'timing_diagnosis')
    cases, peaks = [], []
    for count in [2, 4, 8, 16]:
        folder = args.directory/f'robots_{count}'
        summary = json.loads((folder/'summary.json').read_text(encoding='utf-8'))
        config = PipelineConfig.from_dict({'reachability_step': None, **summary['config']})
        timing_rows = read_csv(folder/'timings.csv')
        all_steps = [float(row['step_ms']) for row in timing_rows]
        schedule = read_csv(folder/'schedule.csv')
        last_grasp = max(float(row['grasp_time']) for row in schedule)
        planning = [row for row in timing_rows if config.warmup_duration-1e-8 <= float(row['time']) <= last_grasp+1e-8]
        refresh = [row for row in planning if 'PERIODIC_PREDICTION' in row['reasons']]
        row = max(timing_rows, key=lambda row: float(row['step_ms']))
        peak = {key: float(row[key]) for key in ['time', 'step_ms', 'prediction_window_ms', 'vns_ms', 'tcp_generation_ms']}
        peak.update(robots=count, reasons=row['reasons'],
                    other_ms=peak['step_ms']-peak['prediction_window_ms']-peak['vns_ms']-peak['tcp_generation_ms'])
        peaks.append(peak)
        workspace = json.loads((folder/'robot_workspaces.json').read_text(encoding='utf-8'))['robots']
        frames = list(frames_from_rows(read_csv(folder/'observed_motion.csv')))
        metadata = summary['metadata']
        repeats = []
        for trial in range(args.repeats):
            coordinator = AssignmentCoordinator(workspace, metadata['object_names'], summary['sample_hz'], config)
            selected = []
            for frame in frames:
                started = perf_counter()
                result = coordinator.step(frame)
                elapsed = (perf_counter()-started)*1000
                if result.predictions or result.packet is not None:
                    selected.append(dict(time=frame.time, step_ms=elapsed,
                        prediction_window_ms=result.prediction_ms, vns_ms=result.allocation_ms,
                        tcp_generation_ms=result.tcp_ms, prediction_objects=len(result.predictions)))
            repeats.append(dict(trial=trial, planning_frames=selected,
                                logical_grasps=len(coordinator.picked)))
        coordinator = AssignmentCoordinator(workspace, metadata['object_names'], summary['sample_hz'], config)
        profiles = []
        for frame in frames:
            if frame.time > 6.+1e-8:
                break
            if any(abs(frame.time-time) < 1e-8 for time in [1., 5.5, 6.]):
                profile = cProfile.Profile()
                result = profile.runcall(coordinator.step, frame)
                destination = output/f'robots_{count}_t{frame.time:.1f}.prof'
                profile.dump_stats(str(destination))
                functions = profile_rows(profile)
                profiles.append(dict(time=frame.time, prediction_objects=len(result.predictions),
                    sampled_poses=sum(map(len, result.predictions.values())), functions=functions))
                with (output/f'robots_{count}_t{frame.time:.1f}_profile.txt').open('w', encoding='utf-8') as stream:
                    pstats.Stats(profile, stream=stream).sort_stats('cumulative').print_stats(45)
            else:
                coordinator.step(frame)
        cases.append(dict(robots=count, original_live_peak=peak,
            original_live_all_frames=dict(count=len(all_steps), p95_ms=percentile(all_steps,.95),
                p99_ms=percentile(all_steps,.99)),
            original_live_planning_interval=dict(start=config.warmup_duration, end=last_grasp,
                count=len(planning), p95_ms=percentile([float(row['step_ms']) for row in planning],.95)),
            original_live_ready_periodic_frames=dict(count=len(refresh),
                p50_ms=percentile([float(row['step_ms']) for row in refresh],.5),
                p95_ms=percentile([float(row['step_ms']) for row in refresh],.95)),
            original_live_over_budget_frames=[row for row in timing_rows if float(row['step_ms']) > 1000/summary['sample_hz']],
            unprofiled_causal_replay=repeats, profiled_causal_replay=profiles))
        print(json.dumps(dict(robots=count,original_live_peak=peak,
            replay_first_frame_ms=[trial['planning_frames'][0]['step_ms'] for trial in repeats],
            profile_dir=str(output)), ensure_ascii=False), flush=True)
    report = dict(environment=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__),
        scope='Original live measurements unchanged; replay is offline diagnosis, profiler adds overhead.', cases=cases)
    (output/'diagnosis.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    with (output/'original_live_peaks.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(peaks[0])); writer.writeheader(); writer.writerows(peaks)
    print(str(output), flush=True)


if __name__ == '__main__':
    main()
