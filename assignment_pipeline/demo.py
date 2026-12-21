"""Generate a local, reproducible end-to-end example, explicitly synthetic."""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def generate_demo(directory, hz=50, duration=15., *, calibrated=False):
    root = Path(directory)
    group = root/'robots_2'
    case = group/'trial_000'
    case.mkdir(parents=True,exist_ok=True)
    workspaces = {'left':dict(target_region=[[.2,-1,.1],[.6,1,.4]],
                    object_center_sphere_center=[.4,0,0],radius=2.),
                  'right':dict(target_region=[[.4,-1,.1],[.8,1,.4]],
                    object_center_sphere_center=[.6,0,0],radius=2.)}
    workspace = dict(robots=workspaces)
    if calibrated:
        source = Path(__file__).resolve().parents[1]/'conveyor_scene'/'demo_calibration.json'
        workspace = json.loads(source.read_text(encoding='utf-8'))
    (group/'robot_workspaces.json').write_text(json.dumps(workspace,indent=2),encoding='utf-8')
    objects = [f'object_{i}' for i in range(4)]
    metadata = dict(source='Synthetic constant belt motion' if calibrated else 'Synthetic irregular motion',
        robot_names=list(workspaces),object_names=objects,sample_hz=hz,workspace_file='../robot_workspaces.json',
        duration_seconds=duration)
    (case/'metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    fields = ['frame','time_seconds','object','x','y','z','qw','qx','qy','qz','vx','vy','vz']
    with (case/'motion.csv').open('w',encoding='utf-8',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=fields); writer.writeheader()
        for frame in range(round(duration*hz)+1):
            now = frame/hz
            for i,object_id in enumerate(objects):
                phase = .2*i
                position = [.34+.1*i+.02*np.sin(2*now+phase),-.6+.05*now,.207]
                velocity = [.04*np.cos(2*now+phase),.05,0.]
                quaternion = Rotation.from_euler('xyz',[.05*np.sin(now+phase),.15*now,.03*np.sin(.7*now)]).as_quat()[[3,0,1,2]]
                if calibrated:
                    position = [.40+.2*(i%2), -.65+.30*(i//2)+.05*now, .205]
                    velocity = [0., .05, 0.]
                    quaternion = np.array([1., 0., 0., 0.])
                writer.writerow(dict(frame=frame,time_seconds=now,object=object_id,
                    **dict(zip(['x','y','z'],position)),**dict(zip(['qw','qx','qy','qz'],quaternion)),
                    **dict(zip(['vx','vy','vz'],velocity))))
    return case
