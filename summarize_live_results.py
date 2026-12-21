"""Audit and tabulate live scene runs without importing Isaac or reading future input."""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path


ALGORITHM_PARTS = (
    'model_update_ms', 'deviation_ms', 'task_check_ms', 'object_pose_prediction_ms',
    'reachability_ms', 'window_maintenance_ms', 'vns_ms', 'tcp_generation_ms', 'trajectory_ms',
)
CAPTURE_PARTS = ('capture_ms', 'algorithm_ms', 'recording_ms', 'audit_receive_ms', 'audit_register_ms')
TIMING_FIELDS = (
    *ALGORITHM_PARTS, 'solver_ms', 'algorithm_other_ms', 'capture_ms', 'recording_ms',
    'audit_receive_ms', 'audit_register_ms', 'observation_other_ms', 'algorithm_ms',
    'observation_processing_ms', 'physics_block_ms', 'frame_with_physics_ms',
)


def timing_tables(count, timings, captures, errors):
    """Join coordinator and live timing rows and summarize comparable frame groups."""
    if not timings or 'model_update_ms' not in timings[0]:
        return [], []
    if len(timings) != len(captures) or any(a['time'] != b['time'] for a, b in zip(timings, captures)):
        errors.append('coordinator and live timing rows do not align')
        return [], []
    allocations = []
    frames = []
    for timing, capture in zip(timings, captures):
        timing = {'trajectory_ms': 0., **timing}
        stages = {key:float(timing[key]) for key in (*ALGORITHM_PARTS, 'solver_ms')}
        stages.update({key:float(capture[key]) for key in (*CAPTURE_PARTS, 'observation_processing_ms', 'physics_block_ms')})
        stages['algorithm_other_ms'] = stages['algorithm_ms']-sum(stages[key] for key in ALGORITHM_PARTS)
        stages['observation_other_ms'] = stages['observation_processing_ms']-sum(stages[key] for key in CAPTURE_PARTS)
        stages['frame_with_physics_ms'] = stages['observation_processing_ms']+stages['physics_block_ms']
        if (min(stages.values()) < -1e-5 or not all(map(math.isfinite, stages.values()))
                or stages['solver_ms'] > stages['vns_ms']+1e-5
                or abs(stages['algorithm_ms']-float(timing['step_ms'])) > 1e-5):
            errors.append('invalid or overlapping detailed pipeline timers')
            return [], []
        row = dict(robots=count, time_s=float(timing['time']), reasons=timing['reasons'],
                   predicted_objects=int(timing['predicted_objects']),
                   predicted_pose_nodes=int(timing['predicted_pose_nodes']), **stages)
        frames.append(row)
        if stages['solver_ms'] > 0:
            allocations.append(row)

    first = next((row for row in frames if row['predicted_objects']), None)
    groups = {
        'all_observations': frames,
        'forecast_with_objects': [row for row in frames if row['predicted_objects']],
        'first_forecast': [first] if first else [],
        'later_forecasts': [row for row in frames if row['predicted_objects'] and row is not first],
        'allocation_calls': allocations,
    }
    stats = []
    for group, rows in groups.items():
        if not rows:
            continue
        for stage in TIMING_FIELDS:
            ranked = sorted(rows, key=lambda row: row[stage])
            values = [row[stage] for row in ranked]
            index = .95*(len(values)-1)
            lo, hi = math.floor(index), math.ceil(index)
            midpoint = len(values)//2
            stats.append(dict(robots=count, group=group, stage=stage, frames=len(values),
                mean_ms=sum(values)/len(values),
                p50_ms=(values[midpoint]+values[(len(values)-1)//2])/2,
                p95_ms=values[lo]+(index-lo)*(values[hi]-values[lo]),
                max_ms=values[-1], peak_time_s=ranked[-1]['time_s']))
    return allocations, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    args = parser.parse_args()
    records = json.loads((args.directory/'live_scene_results.json').read_text(encoding='utf-8'))
    checks,table = [],[]
    allocation_timings, stage_statistics = [], []
    for record in records:
        count = record['robots']
        folder = args.directory/f'robots_{count}'
        summary = json.loads((folder/'summary.json').read_text(encoding='utf-8'))
        metadata = summary['metadata']
        workspaces = json.loads((folder/'robot_workspaces.json').read_text(encoding='utf-8'))
        with (folder/'observed_motion.csv').open(encoding='utf-8-sig',newline='') as stream:
            motion = list(csv.DictReader(stream))
        with (folder/'schedule.csv').open(encoding='utf-8-sig',newline='') as stream:
            tasks = list(csv.DictReader(stream))
        packets = [json.loads(line) for line in (folder/'planning_requests.jsonl').read_text(encoding='utf-8').splitlines()]
        errors = []
        stage_rows = []
        saved_poses = {}
        checked_pose_export = False
        if metadata.get('object_pose_contract'):
            with (folder/'timings.csv').open(encoding='utf-8-sig', newline='') as stream:
                stage_rows = list(csv.DictReader(stream))
            for timing in stage_rows:
                parts = [float(timing[key]) for key in ['object_pose_prediction_ms','reachability_ms','window_maintenance_ms']]
                if min(parts) < 0 or sum(parts) > float(timing['prediction_window_ms'])+1e-5:
                    errors.append('incorrect complete-object-pose/reachability stage timers'); break
            pose_file = folder/'predicted_object_poses.csv'
            if pose_file.exists():
                pose_times = defaultdict(list)
                step = summary['config'].get('reachability_step')
                with pose_file.open(encoding='utf-8-sig', newline='') as stream:
                    for pose in csv.DictReader(stream):
                        quaternion = [float(pose[key]) for key in ['qw','qx','qy','qz']]
                        if (not all(math.isfinite(value) for value in quaternion)
                                or abs(sum(value*value for value in quaternion)-1.) > 1e-7):
                            errors.append('invalid saved object orientation'); break
                        if step is not None:
                            origin, time, object_id = float(pose['observed_at']), float(pose['time']), pose['object_id']
                            pose_times[origin, object_id].append(time)
                            saved_poses[round(origin, 9), object_id, round(time, 9)] = (
                                [float(pose[axis]) for axis in 'xyz'], quaternion)
                if step is not None:
                    checked_pose_export = True
                    if 'predicted_pose_nodes' in stage_rows[0] and len(saved_poses) != sum(
                            int(row['predicted_pose_nodes']) for row in stage_rows):
                        errors.append('predicted pose rows disagree with timed node counts')
                for (origin, _), times in pose_times.items():
                    horizon = min(summary['config']['prediction_horizon'], summary['config']['deadline']-origin)
                    expected_nodes = math.floor(horizon/step+1e-9)+1
                    if len(times) != expected_nodes or any(
                            abs(time-(origin+index*step)) > 1e-9 for index, time in enumerate(times)):
                        errors.append('saved object poses do not match the configured prediction grid')
                        break
        expected_frames = round(metadata['duration_seconds']*summary['sample_hz'])+1
        if len(motion) != expected_frames*metadata['n_objects'] or summary['processed_frames'] != expected_frames:
            errors.append('wrong live input frame/object count')
        if set(workspaces['robots']) != set(metadata['robot_names']) or len(metadata['robot_names']) != count:
            errors.append('robot names/count differ from scene')
        for name in metadata['robot_names']:
            if workspaces['robots'][name]['base_pose'] != metadata['scene_layout']['robots'][name]['base_pose']:
                errors.append('robot base mismatch: '+name)
            if workspaces['robots'][name]['joint_limits'] != metadata['robot_initial_states'][name]['limits']:
                errors.append('joint limit/configuration mismatch: '+name)
        first_positions = {row['object']:[float(row[axis]) for axis in 'xyz'] for row in motion if int(row['frame']) == 0}
        if any(max(abs(a-b) for a,b in zip(first_positions[name],position)) > 1e-6
               for name,position in zip(metadata['object_names'],metadata['initial_positions'])):
            errors.append('physics reset did not restore scene-authored initial positions')
        commanded = summary.get('mr_storm', {}).get('commands', 0)
        if summary['physical_robot_task_execution'] != (commanded > 0):
            errors.append('control flag does not match the number of simulated commands')
        if summary['actual_physical_grasp_count'] is not None:
            errors.append('gripper contact and retention have no physical grasp counter')
        if summary['full_future_csv_required']:
            errors.append('unexpected dependency on a full future trajectory')
        diagnostic = summary.get('prediction_errors', {})
        if diagnostic.get('orientation_diagnostic_enabled') is False and (
                diagnostic.get('orientation_rmse_deg') is not None or diagnostic.get('orientation_scored_predictions') != 0):
            errors.append('disabled orientation audit incorrectly reports angular measurements')
        if 'observation_processing_max_ms' in summary:
            if summary['observation_processing_max_ms']+1e-6 < summary['algorithm_time_max_ms']:
                errors.append('total observation processing time omits coordinator work')
            with (folder/'live_capture_timings.csv').open(encoding='utf-8-sig',newline='') as stream:
                capture_rows = list(csv.DictReader(stream))
                for row in capture_rows:
                    measured = sum(float(row[k]) for k in ['capture_ms','algorithm_ms','recording_ms','audit_receive_ms','audit_register_ms'])
                    if float(row['observation_processing_ms'])+1e-5 < measured:
                        errors.append('observation timing omits a measured stage'); break
            case_allocations, case_stats = timing_tables(count, stage_rows, capture_rows, errors)
            allocation_timings.extend(case_allocations)
            stage_statistics.extend(case_stats)
        if any(abs(float(row['time_seconds'])-int(row['frame'])/summary['sample_hz']) > 1e-6 for row in motion):
            errors.append('input clock does not match the declared stride')
        selected_records,candidate_records = 0,0
        for packet in packets:
            objects = set()
            for assignment in packet['assignments']:
                selected_records += 1
                if assignment['object_id'] in objects:
                    errors.append('duplicate object within one revision')
                objects.add(assignment['object_id'])
                if assignment['task_start_time'] < packet['generated_at']-1e-6:
                    errors.append('request published after task start')
                candidates = assignment['candidate_targets']; candidate_records += len(candidates)
                if len(candidates) > summary['config']['max_tcp_candidates'] or sum(t['selected'] for t in candidates) != 1:
                    errors.append('invalid sparse TCP candidate count/selection')
                lo,hi = assignment['reachable_grasp_window']
                for target in candidates:
                    if checked_pose_export:
                        key = (round(assignment['prediction_origin'], 9), assignment['object_id'], round(target['time'], 9))
                        saved = saved_poses.get(key)
                        if saved is None or any(abs(a-b) > 1e-9 for old, new in zip(
                                saved, (target['object_position_m'], target['object_quaternion_wxyz']))
                                for a, b in zip(old, new)):
                            errors.append('TCP candidate did not use the saved object pose')
                    if not lo-1e-6 <= target['time'] <= hi+1e-6:
                        errors.append('TCP outside selected reachable component')
                    if not assignment['prediction_origin']-1e-6 <= target['time'] <= assignment['prediction_valid_until']+1e-6:
                        errors.append('TCP outside forecast horizon')
                    if abs(math.sqrt(sum(v*v for v in target['tcp_quaternion_wxyz']))-1.) > 1e-7 or target['tcp_transform'][2][2] > 1e-8:
                        errors.append('invalid TCP orientation')
        if selected_records != summary['selected_target_records'] or candidate_records != summary['tcp_candidate_records']:
            errors.append('target counters differ from actual packets')
        confirmed = [task for task in tasks if task['grasp_confirmed_in_replay'] == 'True']
        if len({task['object_id'] for task in confirmed}) != len(confirmed):
            errors.append('object logically grasped more than once')
        for robot in metadata['robot_names']:
            route = sorted((task for task in tasks if task['robot_id'] == robot),key=lambda task:float(task['start_time']))
            if any(float(b['start_time']) < float(a['reserved_until'])-1e-6 for a,b in zip(route,route[1:])):
                errors.append('robot-specific occupancy overlap')
        if any(float(task['finish_time']) > summary['config']['deadline']+1e-6 for task in tasks):
            errors.append('deadline violation')
        checks.append(dict(robots=count,passed=not errors,violations=errors,
                           live_rows=len(motion),observed_frames=expected_frames,
                           input_sha256=hashlib.sha256((folder/'observed_motion.csv').read_bytes()).hexdigest()))
        table.append(dict(robots=count,belts=metadata['n_belts'],objects=metadata['n_objects'],
            seed=metadata['seed'],duration_s=metadata['duration_seconds'],
            observe_every_physics_steps=metadata['observe_every_physics_steps'],observation_hz=summary['sample_hz'],
            observed_frames=summary['processed_frames'],logical_grasps=summary['logical_grasp_count'],
            vns_solves=summary['vns_solves'],planning_revisions=summary['planning_revisions'],
            tcp_candidates=summary['tcp_candidate_records'],logical_last_finish_s=summary['last_finish_time'],
            prediction_samples=summary['prediction_errors'].get('scored_predictions',0),
            position_rmse_mm=summary['prediction_errors'].get('position_rmse_mm'),
            orientation_rmse_deg=summary['prediction_errors'].get('orientation_rmse_deg'),
            algorithm_step_p95_ms=summary['algorithm_time_p95_ms'],
            algorithm_step_max_ms=summary['algorithm_time_max_ms'],
            max_object_pose_prediction_ms=max((float(t['object_pose_prediction_ms']) for t in stage_rows), default=None),
            max_reachability_ms=max((float(t['reachability_ms']) for t in stage_rows), default=None),
            observation_budget_ms=summary['algorithm_observation_budget_ms'],
            observation_budget_misses=summary['algorithm_observation_budget_misses'],
            observation_processing_p95_ms=summary.get('observation_processing_p95_ms'),
            observation_processing_max_ms=summary.get('observation_processing_max_ms'),
            observation_processing_budget_misses=summary.get('observation_processing_budget_misses'),
            physical_robot_task_execution=summary['physical_robot_task_execution'],
            mpc_commands=commanded,actual_physical_grasps='NOT_TESTED',integrity_passed=not errors))
    with (args.directory/'live_scene_results.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(table[0])); writer.writeheader(); writer.writerows(table)
    for filename, rows in [('pipeline_allocation_frames.csv', allocation_timings),
                           ('pipeline_stage_statistics.csv', stage_statistics)]:
        if rows:
            with (args.directory/filename).open('w', encoding='utf-8-sig', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    (args.directory/'integrity_checks.json').write_text(json.dumps(dict(checks=checks,all_passed=all(row['passed'] for row in checks)),
        ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(cases=len(records),all_passed=all(row['passed'] for row in checks),results=table),ensure_ascii=False))
    if not all(row['passed'] for row in checks):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
