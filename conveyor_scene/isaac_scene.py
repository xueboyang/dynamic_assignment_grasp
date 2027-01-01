"""Isaac Sim Core API scene/adapters; import only AFTER SimulationApp starts."""
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Gf, Usd, UsdGeom, UsdPhysics, PhysxSchema, UsdLux, UsdShade
from isaacsim.core.api import World
from isaacsim.core.api.objects import DynamicCuboid
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.utils.stage import add_reference_to_stage, get_current_stage
from isaacsim.core.utils.types import ArticulationAction
from dynamic_grasp_toolkit import Pose
from pathlib import Path
from . import UR5_ASSET, ER7_ASSET, normalize_robot_model
from .kinematics import SerialArm, UR5_READY, ER7_READY, transform
from .kinematics import Limits
from .placement import BOX_SIZE, CONVEYOR_DIRECTION
from .layout import build_layout, place_objects, build_placement_zones

ARM_NAMES = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
             'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
ER7_ARM_NAMES = ['joint_1', 'joint_2', 'joint_3', 'joint_4', 'joint_5', 'joint_6']
_ER7_FLANGE_TO_SUCTION = transform(
    Rotation.from_euler('xyz', [-0.785398, 0.0, 0.0]).as_matrix(),
    np.array([0.005246, 0.1274113, 0.155152]),
)
_ER7_LINK6_TO_SUCTION = transform(np.eye(3), np.array([0.0, 0.0, 0.08])) @ _ER7_FLANGE_TO_SUCTION


def _import_urdf_to_usd(urdf_path, dest_usd=None):
    """Convert a URDF file once via Isaac Sim's URDFImporter and return the USD path."""
    import omni.kit.commands
    urdf_path = Path(urdf_path).resolve()
    usd_path = Path(dest_usd).resolve() if dest_usd is not None else urdf_path.with_name(urdf_path.stem + '_runtime.usd')
    usd_path.parent.mkdir(parents=True, exist_ok=True)
    status, import_config = omni.kit.commands.execute('URDFCreateImportConfig')
    if not status or import_config is None:
        raise RuntimeError('Failed to create Isaac Sim URDF import config')
    import_config.merge_fixed_joints = False
    import_config.fix_base = True
    import_config.make_default_prim = True
    import_config.self_collision = False
    import_config.create_physics_scene = False
    drive_type = None
    for mod_name in ('isaacsim.asset.importer.urdf', 'omni.importer.urdf'):
        try:
            mod = __import__(mod_name, fromlist=['_urdf'])
            enum_cls = mod._urdf.UrdfJointTargetType
            drive_type = getattr(enum_cls, 'JOINT_DRIVE_POSITION', enum_cls(1))
            break
        except Exception:
            continue
    if drive_type is not None:
        import_config.default_drive_type = drive_type
    elif hasattr(import_config, 'set_default_drive_type'):
        import_config.set_default_drive_type(1)
    import_config.default_drive_strength = 800.0
    import_config.default_position_drive_damping = 80.0
    status, imported = omni.kit.commands.execute(
        'URDFParseAndImportFile',
        urdf_path=urdf_path.as_posix(),
        import_config=import_config,
        dest_path=usd_path.as_posix(),
    )
    if not status:
        raise RuntimeError(f'Failed to import URDF via Isaac Sim URDFImporter: {urdf_path}')
    return usd_path.as_posix()


def world_matrix(prim):
    # Gf stores translation in the last ROW; NumPy uses column vectors.
    return np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T


def set_pose(xform, matrix):
    q = Rotation.from_matrix(matrix[:3, :3]).as_quat()
    xform.AddTranslateOp().Set(Gf.Vec3d(*matrix[:3, 3]))
    xform.AddOrientOp().Set(Gf.Quatf(float(q[3]), Gf.Vec3f(*q[:3])))


def rigid_box(stage, path, matrix, size, mass=0.1, color=(0.3, 0.3, 0.3), kinematic=False):
    body = UsdGeom.Xform.Define(stage, path)
    parent = body.GetPrim().GetParent()
    local = np.linalg.inv(world_matrix(parent)) @ matrix if parent.IsA(UsdGeom.Xform) else matrix
    set_pose(body, local)
    rb = UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    rb.CreateKinematicEnabledAttr(kinematic)
    UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(mass)
    shape = UsdGeom.Cube.Define(stage, path+'/shape')
    shape.CreateSizeAttr(1.)
    shape.AddScaleOp().Set(Gf.Vec3f(*size))
    shape.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
    return body.GetPrim()


def attach_joint(stage, path, kind, body0, body1, frame0, frame1=np.eye(4)):
    joint = kind.Define(stage, path)
    joint.CreateBody0Rel().SetTargets([body0.GetPath()])
    joint.CreateBody1Rel().SetTargets([body1.GetPath()])
    for index, frame in [(0, frame0), (1, frame1)]:
        quat = Rotation.from_matrix(frame[:3, :3]).as_quat()
        getattr(joint, f'CreateLocalPos{index}Attr')().Set(Gf.Vec3f(*frame[:3, 3]))
        getattr(joint, f'CreateLocalRot{index}Attr')().Set(Gf.Quatf(float(quat[3]), Gf.Vec3f(*quat[:3])))
    joint.CreateCollisionEnabledAttr(False)
    return joint


def add_grid_background(stage, extent=15., spacing=.5, major_every=4):
    """Add a lightweight, render-only lab grid above the collision floor."""
    root = UsdGeom.Xform.Define(stage, '/World/GridBackground')
    count = int(extent/spacing)
    minor = [i*spacing for i in range(-count, count+1) if i % major_every]
    major = [i*spacing for i in range(-count, count+1) if not i % major_every]

    def lines(name, coordinates, width, z, color):
        points, indices, half = [], [], width/2
        for index, coordinate in enumerate(coordinates):
            offset = index*8
            low, high = -extent, extent
            # One quad along X and one along Y for each grid coordinate.
            points.extend([Gf.Vec3f(low, coordinate-half, z),
                           Gf.Vec3f(high, coordinate-half, z),
                           Gf.Vec3f(high, coordinate+half, z),
                           Gf.Vec3f(low, coordinate+half, z)])
            indices.extend([offset, offset+1, offset+2, offset+3])
            offset += 4
            points.extend([Gf.Vec3f(coordinate-half, low, z),
                           Gf.Vec3f(coordinate+half, low, z),
                           Gf.Vec3f(coordinate+half, high, z),
                           Gf.Vec3f(coordinate-half, high, z)])
            indices.extend([offset, offset+1, offset+2, offset+3])
        mesh = UsdGeom.Mesh.Define(stage, root.GetPath().AppendChild(name))
        mesh.CreatePointsAttr(points)
        mesh.CreateFaceVertexCountsAttr([4]*(len(points)//4))
        mesh.CreateFaceVertexIndicesAttr(indices)
        mesh.CreateSubdivisionSchemeAttr('none')
        mesh.CreateDoubleSidedAttr(True)
        mesh.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        mesh.CreateExtentAttr([Gf.Vec3f(-extent, -extent, z),
                               Gf.Vec3f(extent, extent, z)])

    lines('minor', minor, .008, .002, (.18, .23, .28))
    lines('major', major, .018, .003, (.32, .42, .50))


class ArmUnit:
    """One robot arm (UR5 or ER7) with its mounted parallel-jaw gripper."""
    def __init__(self, world, asset, prim_path, base_pose, *, robot_model='ur5', scene_objects=None):
        self.world = world
        self.stage = stage = get_current_stage()
        self.prim_path = prim_path
        self.robot_model = normalize_robot_model(robot_model)
        self.arm_names = ER7_ARM_NAMES if self.robot_model == 'er7' else ARM_NAMES
        self.ready_q = ER7_READY if self.robot_model == 'er7' else UR5_READY
        self.has_fingers = True
        self._scene_objects = scene_objects
        self._suction_joint_path = prim_path + '/suction_attach_joint'
        self._attached_object = None
        self._suction_on = False
        add_reference_to_stage(asset, prim_path)
        robot_prim = stage.GetPrimAtPath(prim_path)
        UsdGeom.Xformable(robot_prim).MakeMatrixXform().Set(Gf.Matrix4d(base_pose.T.tolist()))
        children = list(Usd.PrimRange(robot_prim))
        # World-fixed joints need their world-side anchor transformed too.
        for prim in children:
            if prim.IsA(UsdPhysics.FixedJoint):
                fixed = UsdPhysics.FixedJoint(prim)
                for side, other in [(0, 1), (1, 0)]:
                    if (not getattr(fixed, f'GetBody{side}Rel')().GetTargets()
                            and getattr(fixed, f'GetBody{other}Rel')().GetTargets()):
                        pos = getattr(fixed, f'GetLocalPos{side}Attr')().Get()
                        rot = getattr(fixed, f'GetLocalRot{side}Attr')().Get()
                        frame = base_pose @ transform(
                            Rotation.from_quat([*rot.GetImaginary(), rot.GetReal()]).as_matrix(), np.array(pos))
                        quat = Rotation.from_matrix(frame[:3, :3]).as_quat()
                        getattr(fixed, f'CreateLocalPos{side}Attr')().Set(Gf.Vec3f(*frame[:3, 3]))
                        getattr(fixed, f'CreateLocalRot{side}Attr')().Set(
                            Gf.Quatf(float(quat[3]), Gf.Vec3f(*quat[:3])))
        joints = {p.GetName(): p for p in children if p.IsA(UsdPhysics.RevoluteJoint)}
        if any(n not in joints for n in self.arm_names):
            raise RuntimeError(f'{self.robot_model.upper()} joint names missing; available: {list(joints)}')
        self.joints = [UsdPhysics.RevoluteJoint(joints[n]) for n in self.arm_names]
        if self.robot_model == 'er7':
            for idx, joint in enumerate(self.joints):
                stiffness, damping, max_force = (2500.0, 200.0, 450.0) if idx < 3 else (800.0, 70.0, 150.0)
                drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), 'angular')
                drive.CreateTypeAttr('force')
                drive.CreateStiffnessAttr(stiffness)
                drive.CreateDampingAttr(damping)
                drive.CreateMaxForceAttr(max_force)
        wrist = stage.GetPrimAtPath(self.joints[-1].GetBody1Rel().GetTargets()[0])
        self.wrist_prim = wrist
        if self.has_fingers:
            tool_name = 'tool0' if self.robot_model == 'ur5' else 'flange'
            tools = [p for p in children if p.GetName() == tool_name]
            if tools:
                self.tool_frame = tools[0]
                tool_world = world_matrix(self.tool_frame)
                self.tcp_offset = transform(np.eye(3), [0, 0, 0.09])
            elif self.robot_model == 'er7':
                self.tool_frame = wrist
                tool_world = world_matrix(wrist) @ transform(np.eye(3), [0, 0, 0.08])
                self.tcp_offset = transform(np.eye(3), [0, 0, 0.17])
            else:
                self.tool_frame = wrist
                tool_world = world_matrix(self.tool_frame)
                self.tcp_offset = transform(np.eye(3), [0, 0, 0.09])
            palm_z = 0.022 if self.robot_model == 'er7' else 0.0
            palm_world = tool_world @ transform(np.eye(3), [0.0, 0.0, palm_z])
            palm = rigid_box(stage, prim_path+'/gripper_palm', palm_world,
                             (0.13, 0.04, 0.03), mass=0.18)
            attach_joint(stage, prim_path+'/gripper_mount', UsdPhysics.FixedJoint,
                         wrist, palm, np.linalg.inv(world_matrix(wrist)) @ palm_world)
            # Two independently driven prismatic fingers form the same articulation.
            for name, x, lower, upper in [('left', -0.051, 0., 0.045), ('right', 0.051, -0.045, 0.)]:
                local = transform(np.eye(3), [x, 0, 0.08 - palm_z])
                finger = rigid_box(stage, prim_path+'/'+name+'_finger', palm_world @ local,
                                   (0.012, 0.035, 0.06), mass=0.05, color=(0.1, 0.2, 0.8))
                joint = attach_joint(stage, prim_path+'/'+name+'_finger_joint',
                                     UsdPhysics.PrismaticJoint, palm, finger, local)
                joint.CreateAxisAttr('X')
                joint.CreateLowerLimitAttr(lower); joint.CreateUpperLimitAttr(upper)
                drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), 'linear')
                drive.CreateTypeAttr('force')
                drive.CreateStiffnessAttr(3000.); drive.CreateDampingAttr(100.)
                drive.CreateMaxForceAttr(40.); drive.CreateTargetPositionAttr(0.)
        else:
            # ER7 with bundled tool0803: resolve suction_tcp_link directly, or fall back to flange/link_6 offset.
            suction_prims = [p for p in children if p.GetName() == 'suction_tcp_link']
            flange_prims = [p for p in children if p.GetName() == 'flange']
            if suction_prims:
                self.tool_frame = suction_prims[0]
                self.tcp_offset = np.eye(4)
            elif flange_prims:
                self.tool_frame = flange_prims[0]
                self.tcp_offset = _ER7_FLANGE_TO_SUCTION.copy()
            else:
                self.tool_frame = wrist
                self.tcp_offset = _ER7_LINK6_TO_SUCTION.copy()
        self.robot = world.scene.add(SingleArticulation(prim_path, name=prim_path.rsplit('/', 1)[-1]))

    def initialize(self, max_velocity, max_acceleration, max_jerk):
        """Called once after the shared World.reset initializes all robots."""
        self.arm_ids = np.array([self.robot.get_dof_index(n) for n in self.arm_names])
        if self.has_fingers:
            self.finger_ids = np.array([self.robot.get_dof_index(n+'_finger_joint') for n in ['left', 'right']])
        else:
            self.finger_ids = np.array([], dtype=int)
            self.release_suction()
        self.robot.set_joint_positions(self.ready_q, joint_indices=self.arm_ids)
        self.command(self.ready_q, np.zeros(6))
        self.set_width(0.09)
        properties = self.robot.dof_properties
        lower = properties['lower'][self.arm_ids].copy()
        upper = properties['upper'][self.arm_ids].copy()
        self.limits = Limits(lower, upper, np.full(6, max_velocity),
                             np.full(6, max_acceleration), np.full(6, max_jerk))

    def state(self):
        return (self.robot.get_joint_positions()[self.arm_ids].copy(),
                self.robot.get_joint_velocities()[self.arm_ids].copy())

    def command(self, positions, velocities):
        self.robot.apply_action(ArticulationAction(joint_positions=np.asarray(positions),
                                joint_velocities=np.asarray(velocities), joint_indices=self.arm_ids))

    def release_suction(self):
        if self.stage.GetPrimAtPath(self._suction_joint_path).IsValid():
            self.stage.RemovePrim(self._suction_joint_path)
        self._attached_object = None
        self._suction_on = False

    def set_width(self, width):
        if not 0 <= width <= 0.09:
            raise ValueError('Gripper width must lie in [0, 0.09] m')
        if self.has_fingers:
            travel = (0.09-width)/2
            self.robot.apply_action(ArticulationAction(joint_positions=np.array([travel, -travel]),
                                                     joint_indices=self.finger_ids))
            return
        want_suction = (width < 0.06)
        self._suction_on = want_suction
        if not want_suction:
            if self._attached_object is not None:
                self.release_suction()
            return
        if self._attached_object is None and self._scene_objects:
            tcp_pos = self.tcp_pose()[:3, 3]
            best_name, best_obj, best_dist = None, None, 0.065
            for obj_name, obj in self._scene_objects.items():
                pos, _ = obj.get_world_pose()
                dist = float(np.linalg.norm(np.asarray(pos, float) - tcp_pos))
                if dist < best_dist:
                    best_name, best_obj, best_dist = obj_name, obj, dist
            if best_obj is not None:
                wrist_w = world_matrix(self.wrist_prim)
                obj_w = world_matrix(best_obj.prim)
                attach_joint(self.stage, self._suction_joint_path, UsdPhysics.FixedJoint,
                             self.wrist_prim, best_obj.prim, np.linalg.inv(wrist_w) @ obj_w)
                self._attached_object = best_name

    def width(self):
        if self.has_fingers:
            fingers = self.robot.get_joint_positions()[self.finger_ids]
            return float(0.09-fingers[0]+fingers[1])
        if self._attached_object is not None:
            return 0.050
        return 0.036 if self._suction_on else 0.090

    def tcp_pose(self):
        return world_matrix(self.tool_frame) @ self.tcp_offset

    def calibrate(self):
        axes, points = [], []
        for joint in self.joints:
            body = self.stage.GetPrimAtPath(joint.GetBody0Rel().GetTargets()[0])
            rot = joint.GetLocalRot0Attr().Get()
            local = transform(Rotation.from_quat([*rot.GetImaginary(), rot.GetReal()]).as_matrix(),
                              np.array(joint.GetLocalPos0Attr().Get()))
            frame = world_matrix(body) @ local
            axes.append(frame[:3, 'XYZ'.index(joint.GetAxisAttr().Get())])
            points.append(frame[:3, 3])
        return SerialArm(axes, points, self.tcp_pose(), self.state()[0], self.limits)

class Scene:
    """Configurable UR5/ER7 columns with parallel conveyors between them."""
    def __init__(self, asset=None, belt_speed=0.06, max_velocity=2., max_acceleration=5.,
                 max_jerk=35., seed=None, n_robots=2, n_belts=None, n_objects=None, *,
                 layout_variant='standard', row_spacing=None, placement_enabled=False,
                 robot_model='ur5'):
        self.robot_model = normalize_robot_model(robot_model)
        self.layout = build_layout(n_robots, n_belts, row_spacing=row_spacing, variant=layout_variant)
        if placement_enabled:
            self.layout.placement_zones = build_placement_zones(self.layout.robots, row_spacing=self.layout.row_spacing)
        self.n_robots, self.n_belts = self.layout.n_robots, self.layout.n_belts
        self.seed = int(np.random.SeedSequence().entropy) if seed is None else seed
        self.initial_object_positions, memberships, self.preparation_zones = place_objects(self.layout, n_objects, self.seed)
        self.object_belts = {f'workpiece_{i}': belt for i, belt in enumerate(memberships)}
        print(f'Placement seed: {self.seed}; robot_model={self.robot_model}; object positions: {self.initial_object_positions.tolist()}', flush=True)
        self.world = World(stage_units_in_meters=1., physics_dt=1/120, rendering_dt=1/60)
        self.stage = stage = get_current_stage()
        # A local static floor also works when only the robot USD is installed.
        ground = UsdGeom.Cube.Define(stage, '/World/ground')
        ground.CreateSizeAttr(1.)
        ground.AddTranslateOp().Set(Gf.Vec3d(0., 0., -.05))
        ground.AddScaleOp().Set(Gf.Vec3f(30., 30., .1))
        ground.CreateDisplayColorAttr([Gf.Vec3f(.055, .075, .095)])
        UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
        add_grid_background(stage)
        if asset is None:
            if self.robot_model == 'er7':
                if not ER7_ASSET.is_file():
                    raise FileNotFoundError(f'Missing bundled ER7 URDF asset: {ER7_ASSET}')
                asset = _import_urdf_to_usd(ER7_ASSET)
            else:
                if not UR5_ASSET.is_file():
                    raise FileNotFoundError(f'Missing bundled UR5 asset: {UR5_ASSET}')
                asset = UR5_ASSET.as_posix()
        elif str(asset).lower().endswith('.urdf'):
            asset = _import_urdf_to_usd(asset)
        self.objects = {}
        prim_prefix = '/World/ER7_' if self.robot_model == 'er7' else '/World/UR5_'
        self.arms = {name: ArmUnit(self.world, asset, prim_prefix+name, pose,
                                   robot_model=self.robot_model, scene_objects=self.objects)
                     for name, pose in self.layout.robots.items()}
        self.surfaces = []
        for index, (center, size) in enumerate(self.layout.belts):
            path = '/World/conveyor'+(f'_{index}' if index else '')
            belt = rigid_box(stage, path, transform(np.eye(3), center),
                             size, kinematic=True, color=(0.08, 0.12, 0.14))
            surface = PhysxSchema.PhysxSurfaceVelocityAPI.Apply(belt)
            surface.CreateSurfaceVelocityAttr(Gf.Vec3f(*(CONVEYOR_DIRECTION * belt_speed)))
            self.surfaces.append(surface)
        self.surface = self.surfaces[0]  # Legacy single-belt adapter.
        for name, zone in self.layout.placement_zones.items():
            rigid_box(stage, '/World/placement_'+name,
                      transform(np.eye(3), zone['center']), zone['size'],
                      kinematic=True, color=(.18, .32, .22))
        colors = [(0.85, 0.35, 0.07), (0.1, 0.7, 0.3), (0.1, 0.4, 0.9), (0.7, 0.2, 0.7)]
        for i in range(len(self.initial_object_positions)):
            color = colors[i % len(colors)]
            name = f'workpiece_{i}'
            obj = self.world.scene.add(DynamicCuboid(
                prim_path='/World/'+name, name=name, position=self.initial_object_positions[i],
                scale=BOX_SIZE, mass=0.08, color=np.array(color)))
            PhysxSchema.PhysxRigidBodyAPI.Apply(obj.prim).CreateSleepThresholdAttr(0.)
            self.objects[name] = obj
        material = UsdShade.Material.Define(stage, '/World/grip_material')
        physics_material = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        physics_material.CreateStaticFrictionAttr(1.2)
        physics_material.CreateDynamicFrictionAttr(1.)
        physics_material.CreateRestitutionAttr(0.)
        for p in Usd.PrimRange(stage.GetPrimAtPath('/World')):
            if p.HasAPI(UsdPhysics.CollisionAPI):
                UsdShade.MaterialBindingAPI.Apply(p).Bind(material, materialPurpose='physics')
        UsdLux.DomeLight.Define(stage, '/World/light').CreateIntensityAttr(1200.)
        self.world.reset()
        for arm in self.arms.values():
            arm.initialize(max_velocity, max_acceleration, max_jerk)

    def observe(self, time, object_id='workpiece_0'):
        position, quaternion = self.objects[object_id].get_world_pose()
        return Pose(time, position, quaternion)

    def motion(self, time, object_id='workpiece_0'):
        obj = self.objects[object_id]
        return self.observe(time, object_id), obj.get_linear_velocity().copy(), obj.get_angular_velocity().copy()

    def state(self, arm_id='left'):
        return self.arms[arm_id].state()

    def command(self, positions, velocities, arm_id='left'):
        self.arms[arm_id].command(positions, velocities)

    def set_width(self, width, arm_id='left'):
        self.arms[arm_id].set_width(width)

    def width(self, arm_id='left'):
        return self.arms[arm_id].width()

    def tcp_pose(self, arm_id='left'):
        return self.arms[arm_id].tcp_pose()

    def calibrate(self, arm_id='left'):
        return self.arms[arm_id].calibrate()

    def save(self, path):
        self.stage.Flatten().Export(str(path))
