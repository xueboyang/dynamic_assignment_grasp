"""Isaac Sim observations, AR-RLS, VNS and optional native MR-STORM control."""
import argparse
import inspect
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
import traceback

THIS = Path(__file__).resolve().parent
sys.path.insert(0,str(THIS))


def reset_for_live_observations(scene):
    import numpy as np
    limits = {name:arm.limits for name,arm in scene.arms.items()}
    for name,position in zip(scene.objects,scene.initial_object_positions):
        scene.objects[name].set_default_state(position=position,orientation=np.array([1.,0.,0.,0.]),
            linear_velocity=np.zeros(3),angular_velocity=np.zeros(3))
    scene.world.reset()
    for name,arm in scene.arms.items():
        original = limits[name]
        arm.initialize(float(original.velocity[0]),float(original.acceleration[0]),float(original.jerk[0]))
        arm.limits = original
        arm.robot.set_joint_velocities(np.zeros(6),joint_indices=arm.arm_ids)
        if len(arm.finger_ids):
            arm.robot.set_joint_positions(np.zeros(len(arm.finger_ids)),joint_indices=arm.finger_ids)
        arm.set_width(.09)
    for name,position in zip(scene.objects,scene.initial_object_positions):
        obj = scene.objects[name]
        obj.set_world_pose(position=position,orientation=np.array([1.,0.,0.,0.]))
        obj.set_linear_velocity(np.zeros(3)); obj.set_angular_velocity(np.zeros(3))


def run_scene(scene, app, output, args, config):
    import numpy as np
    import scipy
    import platform
    from conveyor_scene.calibration import calibrate_arms, export_workspaces, write_json, write_csv
    from assignment_pipeline import AssignmentCoordinator
    from assignment_pipeline.live import ObservationSampler, CausalPredictionAudit
    from assignment_pipeline.export import ResultRecorder

    output.mkdir(parents=True,exist_ok=True)
    preparation_start = perf_counter()
    models = calibrate_arms(scene,False)
    radius = 1.0
    export_workspaces(output,scene.layout,models,radius=radius)
    workspace_data = json.loads((output/'robot_workspaces.json').read_text(encoding='utf-8'))
    reset_for_live_observations(scene)
    physics_dt = float(scene.world.get_physics_dt())
    # Use physics-only steps as the observation clock. In Isaac Sim a combined
    # render/step call follows the render clock and can advance several ticks.
    render_stride = None if args.headless else max(1, round(scene.world.get_rendering_dt()/physics_dt))
    video_stride = round(1 / (physics_dt * args.video_fps)) if args.record_video else None
    if video_stride is not None and abs(video_stride * physics_dt * args.video_fps - 1) > 1e-6:
        raise ValueError('Video FPS must divide the physics frequency')
    sampler = ObservationSampler(physics_dt,args.observe_every_steps)
    config.validate_sampling(sampler.sample_hz)
    steps = round(args.seconds/physics_dt)
    if abs(steps*physics_dt-args.seconds) > 1e-8 or steps % args.observe_every_steps:
        raise ValueError('Duration must align with complete observation intervals')
    recorder = ResultRecorder(args.export_predictions)
    audit = CausalPredictionAudit(sampler.sample_hz, include_orientation=args.audit_orientation)
    origin = float(scene.world.current_time)
    initial_joint_states = {name:dict(q=arm.state()[0].tolist(),dq=arm.state()[1].tolist(),
        tcp=arm.tcp_pose().tolist(),limits={key:np.asarray(value).tolist() for key,value in vars(arm.limits).items()})
        for name,arm in scene.arms.items()}
    planner = None
    if args.planner_options is not None:
        from mr_storm import create_grasp_planner
        planner = create_grasp_planner(
            getattr(scene, 'robot_model', 'ur5'),
            workspace_data['robots'], scene.layout.describe(), config,
            args.planner_options, initial_joint_states, sampler.sample_hz,
            len(scene.objects), scene=scene)
    video = None
    try:
        coordinator = AssignmentCoordinator(workspace_data['robots'], list(scene.objects),
                                            sampler.sample_hz, config, planner=planner)
        if args.record_video:
            from conveyor_scene.video import SimulationVideo
            video = SimulationVideo(scene.layout, output/'simulation.mp4', args.video_fps)
        scene.save(output/'scene_initial.usda')
        metadata = dict(source='LIVE Isaac Sim PhysX observations, not CSV replay',
            robot_model=getattr(scene, 'robot_model', 'ur5'),
            robot_names=list(scene.arms),object_names=list(scene.objects),sample_hz=sampler.sample_hz,
            n_robots=scene.n_robots,n_belts=scene.n_belts,n_objects=len(scene.objects),seed=scene.seed,
            physics_dt=physics_dt,observe_every_physics_steps=args.observe_every_steps,
            render_every_physics_steps=render_stride,
            duration_seconds=args.seconds,scene_time_origin=origin,scene_layout=scene.layout.describe(),
            initial_positions=scene.initial_object_positions.tolist(),object_belts=scene.object_belts,
            preparation_zones=scene.preparation_zones,robot_initial_states=initial_joint_states,
            reachability_radius_source='1 m radius about calibrated robot joint0 centers',
            robot_configuration_source='conveyor_scene.isaac_scene.Scene/ArmUnit and conveyor_scene.layout.build_layout',
            arms_hold_initial_state=planner is None,robot_task_trajectories_executed=False,
            actual_physical_grasp_count=None,planning_pipeline='AR-RLS + VNS + MR-STORM' if planner else 'AR-RLS + VNS',
            forecast_cache='complete object-pose arrays produced in AR stage; downstream lookup only',
            object_pose_contract='AR: predict XYZ+wxyz; reachability: read XYZ; grasp: read XYZ+wxyz then geometric TCP mapping',
            tcp_mapping='all-task batch of saved object arrays; same 24 symmetries and selection rules; direct matrix reuse',
            orientation_audit_enabled=args.audit_orientation,
            workspace_file='robot_workspaces.json',clock_policy='canonical physics tick; actual clock checked each observation',
            preparation_wall_seconds=perf_counter()-preparation_start)
        metadata['environment'] = dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
            platform=platform.platform(),isaac_root=os.environ.get('ISAAC_PATH'))
        write_json(output/'live_scene_config.json',metadata)
        video_error = None
        observations,captures = [],[]
        first_complete = None
        max_clock_error = 0.
        physics_block_ms = 0.
        render_block_ms = 0.
        loop_start = perf_counter()
        for step in range(steps+1):
            if step:
                physics_start = perf_counter()
                scene.world.step(render=False)
                physics_block_ms += (perf_counter()-physics_start)*1000
            if video is not None and video_error is None and step < steps and step % video_stride == 0:
                render_start = perf_counter()
                try:
                    video.capture(scene.world)
                except RuntimeError as exc:
                    video.close()
                    video_error = str(exc)
                    print(f'Video recording stopped: {exc}', file=sys.stderr, flush=True)
                render_block_ms += (perf_counter()-render_start)*1000
            elif step and render_stride is not None and step % render_stride == 0:
                render_start = perf_counter()
                scene.world.render()
                render_block_ms += (perf_counter()-render_start)*1000
            if step % args.observe_every_steps:
                continue
            if not app.is_running():
                raise RuntimeError('SimulationApp stopped before live sampling completed')
            if planner is not None:
                planner.pace()
            processing_start = begin = perf_counter()
            frame = sampler.capture(scene,step,origin)
            capture_ms = (perf_counter()-begin)*1000
            max_clock_error = max(max_clock_error,abs(frame.time-frame.raw_time))
            # Audit previously stored predictions BEFORE this frame updates models.
            begin = perf_counter()
            audit.receive_current(frame)
            audit_receive_ms = (perf_counter()-begin)*1000
            begin = perf_counter()
            result = coordinator.step(frame)
            step_ms = (perf_counter()-begin)*1000
            begin = perf_counter()
            recorder.consume(result,step_ms)
            recording_ms = (perf_counter()-begin)*1000
            begin = perf_counter()
            audit.register(frame,result.predictions)
            audit_register_ms = (perf_counter()-begin)*1000
            if result.completed and first_complete is None:
                first_complete = frame.time
            timing = dict(frame=frame.frame,time=frame.time,raw_time=frame.raw_time,
                capture_ms=capture_ms,algorithm_ms=step_ms,recording_ms=recording_ms,
                audit_receive_ms=audit_receive_ms,audit_register_ms=audit_register_ms,
                physics_block_ms=physics_block_ms,render_block_ms=render_block_ms)
            physics_block_ms = 0.
            render_block_ms = 0.
            captures.append(timing)
            for object_id,observed in frame.objects.items():
                observations.append(dict(frame=frame.frame,time_seconds=frame.time,raw_time_seconds=frame.raw_time,
                    object=object_id,**dict(zip(['x','y','z'],observed.pose.position)),
                    **dict(zip(['qw','qx','qy','qz'],observed.pose.quaternion)),
                    **dict(zip(['vx','vy','vz'],observed.velocity))))
            if result.packet is not None:
                print(json.dumps(dict(event='LIVE_PLANNING_PACKET',robots=scene.n_robots,time=frame.time,
                    revision=result.packet['revision'],assignments=len(result.packet['assignments']),
                    cancellations=len(result.packet['cancelled_tasks']),logical_grasps=len(coordinator.picked)),ensure_ascii=False),flush=True)
            timing['observation_processing_ms'] = (perf_counter()-processing_start)*1000
        loop_wall = perf_counter()-loop_start
        if video is not None:
            metadata['video_recording'] = video.finish()
            if video_error is not None:
                metadata['video_recording']['error'] = video_error
            write_json(output/'live_scene_config.json', metadata)
        metadata.update(maximum_clock_normalization_s=max_clock_error,live_observation_frames=sampler.read_frames,
                        raw_motion_rows=len(observations),algorithm_logical_completion_time=first_complete)
        export_start = perf_counter()
        summary = recorder.write(output,coordinator,metadata,sampler.read_frames)
        summary.update(scope='live PhysX observations and geometric dispatch checks; no physical robot command or IK/collision validation',
            test_mode='LIVE_PHYSICS_PREDICTION_ASSIGNMENT_ONLY',
            physical_robot_task_execution=False,actual_physical_grasp_count=None,
            prediction_errors=audit.describe(),simulation_loop_wall_seconds=loop_wall,
            simulated_seconds=args.seconds,simulation_to_wall_ratio=args.seconds/loop_wall,
            live_capture_frames=sampler.read_frames,full_future_csv_required=False,
            algorithm_time_p95_ms=float(np.quantile([row['algorithm_ms'] for row in captures],.95)),
            algorithm_time_max_ms=max(row['algorithm_ms'] for row in captures),
            algorithm_observation_budget_ms=1000/sampler.sample_hz,
            algorithm_observation_budget_misses=sum(row['algorithm_ms'] > 1000/sampler.sample_hz for row in captures),
            observation_processing_p95_ms=float(np.quantile([row['observation_processing_ms'] for row in captures], .95)),
            observation_processing_max_ms=max(row['observation_processing_ms'] for row in captures),
            observation_processing_budget_misses=sum(row['observation_processing_ms'] > 1000/sampler.sample_hz for row in captures),
            observation_processing_scope='capture + coordinator + recording + prediction audit + per-frame bookkeeping; excludes PhysX stepping/render')
        # These observations are exported only AFTER the online run, not read as input.
        write_csv(output/'observed_motion.csv',observations)
        write_csv(output/'live_capture_timings.csv',captures)
        error_fields = ['origin_time','target_time','object_id','lead','position_error_m','orientation_error_deg',
            *[prefix+'_'+axis for prefix in ['prediction','actual'] for axis in 'xyz'],
            *[prefix+'_q'+axis for prefix in ['prediction','actual'] for axis in 'wxyz']]
        write_csv(output/'prediction_errors.csv',audit.rows,fields=error_fields)
        summary['result_export_ms'] = (perf_counter()-export_start)*1000
        if planner is not None:
            executed = summary['mr_storm'].get('task_commands', summary['mr_storm']['commands']) > 0
            metadata['robot_task_trajectories_executed'] = executed
            write_json(output/'live_scene_config.json', metadata)
            if (args.planner_options or {}).get('execution_mode') == 'intercept_place':
                metadata['physical_placement_count'] = summary['physical_placement_count']
                metadata['physical_lift_candidates'] = summary['mr_storm']['physical_lift_candidates']
                write_json(output/'live_scene_config.json', metadata)
            summary.update(scope='Closed-loop MR-STORM in PhysX with measured task execution',
                           physical_robot_task_execution=executed, test_mode='LIVE_PHYSICS_MR_STORM')
        if not args.no_assignment_plots and (output/'joint_trajectories.jsonl').is_file():
            try:
                from assignment_pipeline.assignment_plots import export_assignment_sequence_plots
                summary['assignment_sequence_plots'] = export_assignment_sequence_plots(
                    output, change_mode=args.assignment_plot_mode
                )
            except Exception as exc:
                summary['assignment_sequence_plots'] = {'error': str(exc)}
        if not args.no_joint_plots and (output/'joint_trajectories.jsonl').is_file():
            try:
                from assignment_pipeline.joint_kinematics_plots import export_joint_kinematics_plots
                summary['joint_kinematics_plots'] = export_joint_kinematics_plots(output)
            except Exception as exc:
                summary['joint_kinematics_plots'] = {'error': str(exc)}
        write_json(output/'summary.json',summary)
        return summary

    finally:
        try:
            if video is not None:
                video.close()
        finally:
            if planner is not None:
                planner.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__,epilog='All parameter ranges, units and coupling constraints are documented in the parameter guide linked from README.md.')
    parser.add_argument('--robots',type=int,nargs='+',choices=[2,4,8,16],default=[2,4,8,16],help='One or more original scene presets; default all four.')
    parser.add_argument('--observe-every-steps',type=int,default=4,
                        help='Integer N>=1; sample_dt=N/120s. Default4 ->30Hz; must divide the configured AR step. With AR0.1s: N=1,2,3,4,6,12; linear AR needs more samples than N=12 provides.')
    parser.add_argument('--seconds',type=float,default=15.,help='s >0 and must permit task_duration; default15. Caps the algorithm deadline.')
    parser.add_argument('--seed',type=int,default=42,help='Integer scene placement seed, default42; VNS seed is configured separately.')
    parser.add_argument('--headless',action='store_true')
    parser.add_argument('--record-video', action='store_true', help='Save RGB frames and, when the encoder is available, an MP4 with each result.')
    parser.add_argument('--video-fps', type=int, default=30, help='Video frames per simulated second, a divisor of 120.')
    parser.add_argument('--robot_model', '--robot-model', dest='robot_model', choices=['ur5', 'UR5', 'er7', 'ER7'], default='ur5',
                        help='Robot model branch: ur5 (default, parallel-jaw gripper) or ER7 (Estun iER7-910-MI with suction tool0803).')
    parser.add_argument('--robot-usd',help='Optional custom robot USD asset path overriding the bundled model asset.')
    parser.add_argument('--warp-cache-dir',type=Path,help='Per-run workspace cache by default; no existing user cache is modified')
    parser.add_argument('--config',type=Path)
    parser.add_argument('--row-spacing', type=float, help='Same-side robot row spacing in meters; overrides JSON (default 1.2)')
    parser.add_argument('--priority-mode', choices=['dynamic', 'static'], help='Priority mode; overrides JSON (dynamic or static)')
    parser.add_argument('--planning-mode', choices=['sync', 'async'], help='MR-STORM coordination mode; overrides JSON')
    parser.add_argument('--neighbor-pruning', choices=['full', 'batched_full', 'distance', 'gnn'], help='Override MR-STORM neighbor mode')
    parser.add_argument('--predictor',choices=['ar_rls_average','ar_rls_linear'])
    parser.add_argument('--update-interval',type=float,help='s >0, default0.5; continuous coverage recommends observation_dt<=T<=prediction_horizon, aligned to observation ticks.')
    parser.add_argument('--prediction-horizon',type=float,help='s >0; >=planning_lead+grasp_offset. Default1; initially test0.5~1.')
    parser.add_argument('--reachability-step',type=float,help='Shared pose output and reachability interval in seconds (default 0.1). Use JSON null for the legacy observation grid.')
    parser.add_argument('--tcp-interval',type=float,help='s >0, default0.2; initially test0.1~0.5. Not a control period.')
    parser.add_argument('--max-tcp-candidates',type=int,help='Integer >=1, default3; initially test1~5.')
    parser.add_argument('--export-predictions',action='store_true')
    parser.add_argument('--audit-orientation',action='store_true',
                        help='Optional orientation error diagnostic from saved quaternions. AR always produces full object poses. Cost is recorded separately and in total observation processing.')
    parser.add_argument('--no-assignment-plots',action='store_true',
                        help='Skip generating chronological workpiece-robot assignment connection figures.')
    parser.add_argument('--assignment-plot-mode',choices=['assign','all'],default='assign',
                        help='assign: emit a figure on each new/reassignment (+ final state); all: every assignment state change.')
    parser.add_argument('--no-joint-plots',action='store_true',
                        help='Skip generating per-robot joint position/velocity/acceleration/jerk/snap curves and CSVs.')
    parser.add_argument('--output-dir',type=Path,default=THIS/'results/live_isaac')
    parser.add_argument('--shutdown-mode',choices=['immediate','graceful'],default='immediate')
    args = parser.parse_args()
    if args.record_video and (args.video_fps < 1 or 120 % args.video_fps):
        parser.error('--video-fps must be a positive divisor of 120')
    from assignment_pipeline import PipelineConfig
    from assignment_pipeline.export import new_output_directory
    from conveyor_scene import ER7_ASSET, UR5_ASSET, normalize_robot_model
    from conveyor_scene.layout import build_layout
    robot_model = normalize_robot_model(args.robot_model)
    args.robot_model = robot_model
    if args.robot_usd is None:
        if robot_model == 'ur5' and not UR5_ASSET.is_file():
            parser.error(f'Missing bundled UR5 asset: {UR5_ASSET}')
        if robot_model == 'er7':
            if not ER7_ASSET.is_file():
                parser.error(f'Missing bundled ER7 URDF asset: {ER7_ASSET}')
            er7_meshes = ER7_ASSET.parent / 'meshes'
            if not er7_meshes.is_dir():
                parser.error(f'Missing ER7 mesh directory: {er7_meshes}. Extract ER7_export/meshes/ from ER7_complete(1).zip into {er7_meshes}.')
    if args.seconds <= 0 or not math.isfinite(args.seconds) or args.observe_every_steps < 1:
        parser.error('Use positive duration and physics-step observation stride')
    values = json.loads(args.config.read_text(encoding='utf-8-sig')) if args.config else {}
    row_spacing = values.pop('row_spacing', None)
    if args.row_spacing is not None:
        row_spacing = args.row_spacing
    for count in args.robots:
        build_layout(count, row_spacing=row_spacing)  # validate presets before starting a costly SDK app
    for name in ['priority_mode','predictor','update_interval','prediction_horizon','reachability_step','tcp_interval','max_tcp_candidates']:
        if getattr(args,name) is not None:
            values[name] = getattr(args,name)
    args.planner_options = values.pop('mr_storm', None)
    if args.planner_options is not None:
        args.planner_options['robot_model'] = robot_model
    if args.planning_mode is not None or args.neighbor_pruning is not None:
        if args.planner_options is None:
            parser.error('MR-STORM options require --config config.mrstorm.json')
        if args.planning_mode is not None:
            args.planner_options['planning_mode'] = args.planning_mode
        if args.neighbor_pruning is not None:
            args.planner_options['neighbor_pruning'] = dict(mode=args.neighbor_pruning)
    values['deadline'] = min(float(values.get('deadline',15.)),args.seconds)
    config = PipelineConfig.from_dict(values)
    config.validate_sampling(120/args.observe_every_steps)
    output = new_output_directory(args.output_dir)
    cache = (args.warp_cache_dir or output/'runtime_cache/warp').resolve()
    cache.mkdir(parents=True,exist_ok=True)
    os.environ['WARP_CACHE_PATH'] = str(cache)
    from isaacsim import SimulationApp
    app_config = {'headless': args.headless}
    if args.record_video:
        app_config['extra_args'] = ['--/rtx/hydra/supportMultiTickRate=false']
    app = SimulationApp(app_config)
    code,records,scene = 0,[],None
    try:
        from isaacsim.core.api import World
        from isaacsim.core.utils.stage import create_new_stage
        from conveyor_scene.isaac_scene import Scene
        source_paths = [Path(__file__).name]
        if args.robot_usd is None:
            source_paths.append((ER7_ASSET if robot_model == 'er7' else UR5_ASSET).relative_to(THIS).as_posix())
        if args.planner_options is not None:
            robot_cfg_rel = 'mr_storm/configs/er7.yml' if robot_model == 'er7' else 'mr_storm/configs/ur5.yml'
            robot_urdf_rel = ('third_party/curobo/src/curobo/content/assets/robot/conveyor/er7.urdf'
                              if robot_model == 'er7' else
                              'third_party/curobo/src/curobo/content/assets/robot/conveyor/ur5.urdf')
            source_paths.extend(['source_manifest.json', 'mr_storm/configs/O.yml', robot_cfg_rel, robot_urdf_rel])
        for folder in ('assignment_pipeline', 'mr_storm', 'conveyor_scene', 'vendor/dynamic_grasp_toolkit'):
            source_paths.extend(path.relative_to(THIS).as_posix() for path in sorted((THIS/folder).rglob('*.py')))
        provenance = dict(configuration=vars(args),pipeline_config=config.to_dict(),warp_cache_path=str(cache),
            source_sha256={name:hashlib.sha256((THIS/name).read_bytes()).hexdigest() for name in source_paths},
            scope='live physics pose prediction, VNS and optional MR-STORM control')
        (output/'provenance.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
        for count in args.robots:
            if scene is not None:
                scene.world.stop(); World.clear_instance(); create_new_stage()
            print(f'BUILDING_LIVE_SCENE robots={count} robot_model={robot_model} row_spacing={row_spacing}',flush=True)
            scene = Scene(asset=args.robot_usd, seed=args.seed, n_robots=count, row_spacing=row_spacing,
                          placement_enabled=(args.planner_options or {}).get('execution_mode') == 'intercept_place',
                          robot_model=robot_model)
            summary = run_scene(scene,app,output/f'robots_{count}',args,config)
            row = dict(robots=count,objects=summary['object_count'],belts=summary['metadata']['n_belts'],
                observation_hz=summary['sample_hz'],observe_every_steps=args.observe_every_steps,
                observed_frames=summary['processed_frames'],logical_grasps=summary['logical_grasp_count'],
                vns_solves=summary['vns_solves'],planning_revisions=summary['planning_revisions'],
                tcp_candidates=summary['tcp_candidate_records'],last_finish=summary['last_finish_time'],
                prediction_errors=summary['prediction_errors'],algorithm_p95_ms=summary['algorithm_time_p95_ms'],
                simulation_wall_seconds=summary['simulation_loop_wall_seconds'],
                physical_robot_task_execution=summary['physical_robot_task_execution'],status='PASS_LIVE_ALGORITHM_TEST')
            if 'mr_storm' in summary:
                row.update(mr_storm=summary['mr_storm'],status='PLANNING_RUN_COMPLETED')
            records.append(row)
            (output/'live_scene_results.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
            print(json.dumps(dict(event='LIVE_SCENE_COMPLETE',**row),ensure_ascii=False),flush=True)
    except BaseException:
        code = 1
        error = traceback.format_exc()
        print(error,file=sys.stderr,flush=True)
        (output/'error.log').write_text(error,encoding='utf-8')
    finally:
        if args.shutdown_mode == 'immediate':
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(code)
        kwargs = {'wait_for_replicator': False}
        if 'exit_code' in inspect.signature(app.close).parameters:
            kwargs['exit_code'] = code
        app.close(**kwargs)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
