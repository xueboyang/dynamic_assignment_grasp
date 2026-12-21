"""Inspect handoff records only; never sends robot commands or invents trajectories."""
import argparse
import json


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('path',help='planning_requests.jsonl emitted by main.py')
args = parser.parse_args()
with open(args.path,encoding='utf-8') as stream:
    for line in stream:
        packet = json.loads(line)
        print(json.dumps(dict(revision=packet['revision'],generated_at=packet['generated_at'],
            cancellations=packet['cancelled_tasks'],tasks=[dict(task_id=task['task_id'],robot=task['robot_id'],
                object=task['object_id'],start=task['task_start_time'],grasp_time=task['grasp_time'],
                tcp_position=task['selected_target']['tcp_position_m'],
                tcp_quaternion_wxyz=task['selected_target']['tcp_quaternion_wxyz'],
                candidate_count=len(task['candidate_targets'])) for task in packet['assignments']]),ensure_ascii=False))
