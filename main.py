"""Standalone entry point; original dynamic_assignment and simulator stay unchanged."""
import argparse
import csv
import json
from pathlib import Path
import sys

from assignment_pipeline.config import PipelineConfig
from assignment_pipeline.demo import generate_demo
from assignment_pipeline.export import new_output_directory
from assignment_pipeline.runner import run_case


def main():
    if hasattr(sys.stdout,'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__,epilog='参数说明见算法流程与使用说明.md。')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--case-dir',type=Path)
    source.add_argument('--data-dir',type=Path,help='Dataset directory containing index.csv')
    source.add_argument('--demo',action='store_true',help='Default when no input is specified')
    parser.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parent/'results/demo')
    parser.add_argument('--config',type=Path)
    parser.add_argument('--priority-mode', choices=['dynamic', 'static'], help='Priority mode; overrides JSON (dynamic or static)')
    parser.add_argument('--planning-mode', choices=['sync', 'async'], help='MR-STORM coordination mode; overrides JSON')
    parser.add_argument('--neighbor-pruning', choices=['full', 'batched_full', 'distance', 'gnn'], help='Override MR-STORM neighbor mode')
    parser.add_argument('--predictor',choices=['ar_rls_average','ar_rls_linear'])
    parser.add_argument('--prediction-horizon',type=float,help='s >0; >=planning_lead+grasp_offset. Default1; initially test0.5~1.')
    parser.add_argument('--reachability-step',type=float,help='Shared pose output and reachability interval in seconds (default 0.1). Use JSON null for the legacy observation grid.')
    parser.add_argument('--update-interval',type=float,help='s >0; default0.5. For continuous coverage use observation_dt<=T<=prediction_horizon, aligned to observation ticks.')
    parser.add_argument('--tcp-interval',type=float,help='s >0; sparse target spacing, default0.2; initially test0.1~0.5.')
    parser.add_argument('--max-tcp-candidates',type=int,help='Integer >=1; default3; initially test1~5.')
    parser.add_argument('--grasp-mode',choices=['4dof','6dof'],help='Default6dof; 4dof fixes TCP approach vertically downward.')
    parser.add_argument('--grasp-offset',type=float,help='s in[0,task_duration], aligned to observation ticks; offset+planning_lead<=prediction_horizon.')
    parser.add_argument('--assume-upright',action='store_true')
    parser.add_argument('--export-predictions',action='store_true')
    parser.add_argument('--limit-cases',type=int,default=None,help='Integer >=1, or omit to run all indexed cases.')
    args = parser.parse_args()
    values = json.loads(args.config.read_text(encoding='utf-8-sig')) if args.config else {}
    for key in ['priority_mode','predictor','prediction_horizon','reachability_step','update_interval','tcp_interval','max_tcp_candidates','grasp_mode','grasp_offset']:
        if getattr(args,key) is not None:
            values[key] = getattr(args,key)
    if args.assume_upright:
        values['assume_upright'] = True
    planner_options = values.pop('mr_storm', None)
    if args.planning_mode is not None or args.neighbor_pruning is not None:
        if planner_options is None:
            parser.error('MR-STORM options require --config config.mrstorm.json')
        if args.planning_mode is not None:
            planner_options['planning_mode'] = args.planning_mode
        if args.neighbor_pruning is not None:
            planner_options['neighbor_pruning'] = dict(mode=args.neighbor_pruning)
    config = PipelineConfig.from_dict(values)
    output = new_output_directory(args.output_dir)
    if args.data_dir:
        with (args.data_dir/'index.csv').open(encoding='utf-8-sig',newline='') as stream:
            index = list(csv.DictReader(stream))
        if args.limit_cases is not None:
            if args.limit_cases < 1:
                parser.error('--limit-cases must be positive')
            index = index[:args.limit_cases]
        cases = [(args.data_dir/row['case'],output/row['case']) for row in index]
    elif args.case_dir:
        cases = [(args.case_dir,output)]
    else:
        cases = [(generate_demo(output/'input_demo', calibrated=planner_options is not None),output)]
    summaries = []
    for case_dir,result_dir in cases:
        summary = run_case(case_dir,result_dir,config,export_predictions=args.export_predictions,
                           planner_options=planner_options)
        summaries.append(dict(case=str(case_dir.resolve()),output=str(result_dir.resolve()),
            logical_grasps=summary['logical_grasp_count'],objects=summary['object_count'],
            vns_solves=summary['vns_solves'],planning_revisions=summary['planning_revisions']))
        if 'mr_storm' in summary:
            summaries[-1]['mr_storm'] = summary['mr_storm']
        print(json.dumps(summaries[-1],ensure_ascii=False),flush=True)
    (output/'run_manifest.json').write_text(json.dumps(dict(config=config.to_dict(),cases=summaries),
        ensure_ascii=False,indent=2),encoding='utf-8')
    print('结果目录：'+str(output),flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
