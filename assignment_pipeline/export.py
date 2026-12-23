"""Versioned downstream handoff and replay diagnostics; all times scene-absolute."""
import csv
import json
from pathlib import Path
from .types import ObjectPoseSequence


def new_output_directory(path):
    base = Path(path).resolve()
    candidate,version = base,2
    while candidate.exists() and any(candidate.iterdir()):
        candidate = base.with_name(base.name+f'-v{version}'); version += 1
    candidate.mkdir(parents=True,exist_ok=True)
    return candidate


class ResultRecorder:
    def __init__(self, include_predictions=False):
        self.include_predictions = include_predictions
        self.packets,self.events,self.windows,self.predictions,self.timings = [],[],[],[],[]

    def consume(self, result, step_ms):
        if result.packet is not None:
            self.packets.append(result.packet)
            self.events.extend(dict(event='TASK_CANCELLED',time=result.time,**item)
                               for item in result.packet['cancelled_tasks'])
        self.events.extend(result.events)
        for (object_id,robot_id),segments in result.windows.items():
            for index,window in enumerate(segments):
                self.windows.append(dict(observed_at=result.time,robot_id=robot_id,object_id=object_id,
                    component=index,earliest_grasp_time=window.start,latest_grasp_time=window.end,
                    feasibility='AABB_AND_SPHERE_ONLY'))
        if self.include_predictions:
            for object_id,poses in result.predictions.items():
                values = (zip(poses.times, poses.positions, poses.quaternions) if isinstance(poses, ObjectPoseSequence)
                          else ((pose.time, pose.position, pose.quaternion) for pose in poses))
                for time, position, quaternion in values:
                    self.predictions.append(dict(observed_at=result.time,object_id=object_id,time=float(time),
                        **dict(zip(['x','y','z'],position)),**dict(zip(['qw','qx','qy','qz'],quaternion))))
        self.timings.append(dict(time=result.time,step_ms=step_ms,prediction_window_ms=result.prediction_ms,
            vns_ms=result.allocation_ms,tcp_generation_ms=result.tcp_ms,trajectory_ms=result.trajectory_ms,
            reasons=';'.join(result.reasons),
            object_pose_prediction_ms=result.object_prediction_ms,reachability_ms=result.reachability_ms,
            window_maintenance_ms=result.window_maintenance_ms,model_update_ms=result.model_update_ms,
            deviation_ms=result.deviation_ms,task_check_ms=result.task_check_ms,solver_ms=result.solver_ms,
            predicted_objects=len(result.predictions),predicted_pose_nodes=sum(map(len,result.predictions.values()))))

    @staticmethod
    def csv(path, rows, fields):
        with path.open('w',encoding='utf-8-sig',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=fields)
            writer.writeheader(); writer.writerows(rows)

    def write(self, directory, coordinator, metadata, processed_frames):
        directory = Path(directory)
        for filename,values in [('planning_requests.jsonl',self.packets),('events.jsonl',self.events)]:
            with (directory/filename).open('w',encoding='utf-8') as stream:
                for value in values:
                    stream.write(json.dumps(value,ensure_ascii=False)+'\n')
        assignments,candidates = [],[]
        for packet in self.packets:
            for assignment in packet['assignments']:
                common = dict(revision=packet['revision'],generated_at=packet['generated_at'],
                    task_id=assignment['task_id'],robot_id=assignment['robot_id'],object_id=assignment['object_id'],
                    task_start_time=assignment['task_start_time'],grasp_time=assignment['grasp_time'],
                    task_finish_time=assignment['task_finish_time'],robot_reserved_until=assignment['robot_reserved_until'])
                selected = assignment['selected_target']
                row = dict(common,**dict(zip(['tcp_x','tcp_y','tcp_z'],selected['tcp_position_m'])),
                    **dict(zip(['tcp_qw','tcp_qx','tcp_qy','tcp_qz'],selected['tcp_quaternion_wxyz'])))
                assignments.append(row)
                for target in assignment['candidate_targets']:
                    candidates.append(dict(common,target_time=target['time'],selected=target['selected'],
                        **dict(zip(['tcp_x','tcp_y','tcp_z'],target['tcp_position_m'])),
                        **dict(zip(['tcp_qw','tcp_qx','tcp_qy','tcp_qz'],target['tcp_quaternion_wxyz']))))
        base = ['revision','generated_at','task_id','robot_id','object_id','task_start_time','grasp_time','task_finish_time','robot_reserved_until']
        pose = ['tcp_x','tcp_y','tcp_z','tcp_qw','tcp_qx','tcp_qy','tcp_qz']
        self.csv(directory/'assignments.csv',assignments,base+pose)
        self.csv(directory/'grasp_pose_candidates.csv',candidates,base+['target_time','selected']+pose)
        schedule = [dict(task_id=task.task_id,robot_id=task.robot_id,object_id=task.object_id,
            start_time=task.start_time,grasp_time=task.grasp_time,finish_time=task.finish_time,
            reserved_until=task.reserved_until,status=task.status,grasp_confirmed_in_replay=task.grasp_confirmed,
            placement_confirmed=task.placement_confirmed, failure_reason=task.failure_reason) for task in coordinator.history]
        self.csv(directory/'schedule.csv',schedule,['task_id','robot_id','object_id','start_time','grasp_time',
            'finish_time','reserved_until','status','grasp_confirmed_in_replay','placement_confirmed','failure_reason'])
        self.csv(directory/'reachable_windows.csv',self.windows,['observed_at','robot_id','object_id','component',
            'earliest_grasp_time','latest_grasp_time','feasibility'])
        self.csv(directory/'timings.csv',self.timings,['time','step_ms','prediction_window_ms','vns_ms','tcp_generation_ms','trajectory_ms','reasons',
            'object_pose_prediction_ms','reachability_ms','window_maintenance_ms','model_update_ms',
            'deviation_ms','task_check_ms','solver_ms','predicted_objects','predicted_pose_nodes'])
        if self.include_predictions:
            self.csv(directory/'predicted_object_poses.csv',self.predictions,['observed_at','object_id','time','x','y','z','qw','qx','qy','qz'])
        confirmed = [task for task in coordinator.history if task.grasp_confirmed]
        if len({task.object_id for task in confirmed}) != len(confirmed):
            raise RuntimeError('Replay confirmed the same object more than once')
        for robot in coordinator.workspaces:
            route = sorted((task for task in coordinator.history if task.robot_id == robot),key=lambda task:task.start_time)
            if any(b.start_time < a.reserved_until-1e-6 for a,b in zip(route,route[1:])):
                raise RuntimeError('Robot task occupancy/cooldown overlap')
        if any(task.finish_time > coordinator.config.deadline+1e-6 for task in coordinator.history):
            raise RuntimeError('Task exceeds deadline')
        summary = dict(config=coordinator.config.to_dict(),metadata=metadata,processed_frames=processed_frames,
            sample_hz=coordinator.hz,rls_effective_interval_s=coordinator.config.rls_update_interval or 1/coordinator.hz,
            forecast_updates=coordinator.update_count,vns_solves=coordinator.solve_count,
            object_count=len(coordinator.object_ids),logical_grasp_count=len(coordinator.picked),
            geometric_grasp_count=sum(event['event']=='GEOMETRIC_GRASP_CONFIRMED_IN_REPLAY' for event in self.events),
            physical_placement_count=sum(task.placement_confirmed for task in coordinator.history),
            started_tasks=len(schedule),planning_revisions=len(self.packets),selected_target_records=len(assignments),
            tcp_candidate_records=len(candidates),last_finish_time=max((task.finish_time for task in coordinator.history),default=0.),
            unpicked_objects=sorted(coordinator.object_ids-coordinator.picked),
            all_tasks_finished_in_replay=bool(coordinator.object_ids) and coordinator.picked == coordinator.object_ids and not coordinator.active,
            active_task_ids=sorted(coordinator.active),remaining_planned_task_ids=sorted(coordinator.plan),
            prediction_diagnostics={key:model.diagnostics() for key,model in coordinator.bank.models.items()},
            cumulative_step_ms=sum(row['step_ms'] for row in self.timings),
            cumulative_prediction_window_ms=sum(row['prediction_window_ms'] for row in self.timings),
            cumulative_object_pose_prediction_ms=sum(row['object_pose_prediction_ms'] for row in self.timings),
            cumulative_reachability_ms=sum(row['reachability_ms'] for row in self.timings),
            cumulative_vns_ms=sum(row['vns_ms'] for row in self.timings),
            cumulative_tcp_generation_ms=sum(row['tcp_generation_ms'] for row in self.timings),
            scope='offline observation replay and geometric dispatch checks; no physical robot command or IK/collision validation')
        if coordinator.planner is not None:
            summary['mr_storm'] = coordinator.planner.write(directory)
            summary['scope'] = 'AR-RLS, VNS and original MR-STORM MPC. Offline feedback uses commanded joint states.'
        (directory/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
        return summary
