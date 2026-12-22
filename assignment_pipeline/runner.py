from pathlib import Path
from time import perf_counter
from .config import PipelineConfig
from .coordinator import AssignmentCoordinator
from .observations import load_case, read_observations
from .export import ResultRecorder


def run_case(case_dir, output_dir, config=None, *, export_predictions=False, planner_options=None):
    config = config or PipelineConfig()
    metadata,workspaces = load_case(case_dir)
    hz = float(metadata['sample_hz'])
    planner = None
    if planner_options is not None:
        from mr_storm import GraspPlanner
        planner = GraspPlanner(workspaces, metadata.get('scene_layout'), config, planner_options,
                               metadata.get('robot_initial_states'), hz, len(metadata['object_names']))
    coordinator = AssignmentCoordinator(workspaces,metadata['object_names'],hz,config,planner=planner)
    recorder = ResultRecorder(export_predictions)
    processed = 0
    max_clock_adjustment = 0.
    stream = read_observations(case_dir,hz,assume_upright=config.assume_upright)
    try:
        for frame in stream:
            if frame.time > config.deadline+1e-6:
                break
            max_clock_adjustment = max(max_clock_adjustment,abs(frame.time-frame.raw_time))
            if planner is not None:
                planner.pace()
            began = perf_counter()
            result = coordinator.step(frame)
            step_ms = (perf_counter()-began)*1000
            recorder.consume(result,step_ms)
            processed += 1
            if result.completed:
                break
    finally:
        stream.close()
        if planner is not None:
            planner.close()
    Path(output_dir).mkdir(parents=True,exist_ok=True)
    metadata = dict(metadata,integration_clock_policy='frame/sample_hz; only recorded floating-point jitter normalized',
                    maximum_timestamp_adjustment_s=max_clock_adjustment)
    return recorder.write(output_dir,coordinator,metadata,processed)
