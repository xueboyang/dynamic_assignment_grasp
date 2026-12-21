import csv
import json
from pathlib import Path
import numpy as np


def write_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
    temporary.replace(path)


def write_csv(path, rows, fields=None):
    rows = list(rows)
    with Path(path).open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]) if rows else fields or [])
        writer.writeheader(); writer.writerows(rows)


def coarse_mask(positions, centers, radius, bounds, offset=.125):
    """[time, robot, object] instantaneous matching gate; not IK feasibility."""
    p, c = np.asarray(positions), np.asarray(centers)
    inside = np.all((p >= bounds[0]) & (p <= bounds[1]), axis=-1)
    delta = p[:, None, :, :]+[0., 0., offset]-c[None, :, None, :]
    return inside[:, None, :] & (np.linalg.norm(delta, axis=-1) <= radius)


def export_workspaces(directory, layout, models, radius=1., height=.205, resolution=.025):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    robots = list(models)
    centers = np.array([models[n].points[0] for n in robots])
    lo, hi = layout.target_region
    xs = np.arange(lo[0], hi[0]+resolution*.01, resolution)
    ys = np.arange(lo[1], hi[1]+resolution*.01, resolution)
    xx, yy = np.meshgrid(xs, ys)
    points = np.stack([xx, yy, np.full_like(xx, height)], axis=-1)
    masks = coarse_mask(points.reshape(1, -1, 3), centers, radius, (lo, hi))[0].reshape(len(robots), len(ys), len(xs))
    np.savez_compressed(directory/'workspace_xy.npz', robot_names=np.array(robots), x=xs, y=ys,
        object_center_z=height, reachable_mask=masks)
    rows, definitions = [], {}
    for i, name in enumerate(robots):
        m = models[name]
        object_center = centers[i]-[0., 0., .125]
        definitions[name] = dict(base_pose=layout.robots[name].tolist(),
            pregrasp_sphere_center=centers[i].tolist(), object_center_sphere_center=object_center.tolist(),
            radius=radius, target_region=[lo.tolist(), hi.tolist()], pregrasp_offset=[0., 0., .125],
            axes=m.axes.tolist(), points=m.points.tolist(), home=m.home.tolist(), q_ref=m.q_ref.tolist(),
            joint_limits={k: v.tolist() for k, v in vars(m.limits).items()})
        rows.append(dict(robot=name, base_x=layout.robots[name][0, 3], base_y=layout.robots[name][1, 3],
            sphere_x=object_center[0], sphere_y=object_center[1], sphere_z=object_center[2], radius=radius,
            region_x_min=lo[0], region_x_max=hi[0], region_y_min=lo[1], region_y_max=hi[1],
            region_z_min=lo[2], region_z_max=hi[2], grid_object_z=height,
            xy_grid_reachable_points=int(masks[i].sum())))
    write_json(directory/'robot_workspaces.json', dict(
        scope='Current matching coarse workspace, not an IK/collision/arrival certificate',
        formula='region_low <= object_center <= region_high AND norm(object_center+[0,0,0.125]-joint0_center) <= radius',
        coordinate_frame='world', units='metres', xy_grid_resolution=resolution, robot_names=robots, robots=definitions,
        layout=layout.describe()))
    write_csv(directory/'robot_workspaces.csv', rows)
    return robots, centers


def calibrate_arms(scene, render):
    for _ in range(120):
        scene.world.step(render=render)
    models = {name: arm.calibrate() for name, arm in scene.arms.items()}
    references = {name: arm.state()[0] for name, arm in scene.arms.items()}
    for name, arm in scene.arms.items():
        probe = references[name]+np.array([.02, -.02, .02, .01, -.01, .02])
        arm.robot.set_joint_positions(probe, joint_indices=arm.arm_ids)
        arm.command(probe, np.zeros(6))
    scene.world.step(render=render)
    for name, arm in scene.arms.items():
        if np.max(abs(arm.tcp_pose()-models[name].fk(arm.state()[0]))) > .005:
            raise RuntimeError(f'{name}: USD kinematics calibration failed FK validation')
    for name, arm in scene.arms.items():
        arm.robot.set_joint_positions(references[name], joint_indices=arm.arm_ids)
        arm.command(references[name], np.zeros(6))
    scene.world.step(render=render)
    return {name: arm.calibrate() for name, arm in scene.arms.items()}
