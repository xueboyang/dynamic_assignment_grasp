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
from . import UR5_ASSET
from .kinematics import SerialArm, UR5_READY, transform
from .kinematics import Limits
from .placement import BOX_SIZE, CONVEYOR_DIRECTION
from .layout import build_layout, place_objects, build_placement_zones

ARM_NAMES = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
             'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']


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
    """One UR5 and gripper; all kinematics and commands stay arm-specific."""
    def __init__(self, world, asset, prim_path, base_pose):
        self.world = world
        self.stage = stage = get_current_stage()
        self.prim_path = prim_path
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
        if any(n not in joints for n in ARM_NAMES):
            raise RuntimeError(f'UR5 joint names missing; available: {list(joints)}')
        self.joints = [UsdPhysics.RevoluteJoint(joints[n]) for n in ARM_NAMES]
        tools = [p for p in children if p.GetName() == 'tool0']
        # Last joint body1 is wrist_3_link; tool0 is an optional fixed frame.
        wrist = stage.GetPrimAtPath(self.joints[-1].GetBody1Rel().GetTargets()[0])
        self.tool_frame = tools[0] if tools else wrist
        tool_world = world_matrix(self.tool_frame)
        palm = rigid_box(stage, prim_path+'/gripper_palm', tool_world,
                         (0.13, 0.04, 0.03), mass=0.18)
        attach_joint(stage, prim_path+'/gripper_mount', UsdPhysics.FixedJoint,
                     wrist, palm, np.linalg.inv(world_matrix(wrist)) @ tool_world)
        # Two independently driven prismatic fingers form the same articulation.
        for name, x, lower, upper in [('left', -0.051, 0., 0.045), ('right', 0.051, -0.045, 0.)]:
            local = transform(np.eye(3), [x, 0, 0.08])
            finger = rigid_box(stage, prim_path+'/'+name+'_finger', tool_world @ local,
                               (0.012, 0.035, 0.06), mass=0.05, color=(0.1, 0.2, 0.8))
            joint = attach_joint(stage, prim_path+'/'+name+'_finger_joint',
                                 UsdPhysics.PrismaticJoint, palm, finger, local)
            joint.CreateAxisAttr('X')
            joint.CreateLowerLimitAttr(lower); joint.CreateUpperLimitAttr(upper)
            drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), 'linear')
            drive.CreateTypeAttr('force')
            drive.CreateStiffnessAttr(3000.); drive.CreateDampingAttr(100.)
            drive.CreateMaxForceAttr(40.); drive.CreateTargetPositionAttr(0.)
        self.tcp_offset = transform(np.eye(3), [0, 0, 0.09])
        self.robot = world.scene.add(SingleArticulation(prim_path, name=prim_path.rsplit('/', 1)[-1]))

    def initialize(self, max_velocity, max_acceleration, max_jerk):
        """Called once after the shared World.reset initializes all robots."""
        self.arm_ids = np.array([self.robot.get_dof_index(n) for n in ARM_NAMES])
        self.finger_ids = np.array([self.robot.get_dof_index(n+'_finger_joint') for n in ['left', 'right']])
        self.robot.set_joint_positions(UR5_READY, joint_indices=self.arm_ids)
        self.command(UR5_READY, np.zeros(6))
        self.set_width(0.09)
        # Read actual authored limits; UR5 drive maxVelocity alone is insufficient
        # to specify acceleration and jerk, which are explicit planning settings.
        # SingleArticulation exposes limits through its structured public
        # dof_properties array; get_dof_limits belongs to the batched view.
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

    def set_width(self, width):
        if not 0 <= width <= 0.09:
            raise ValueError('Gripper width must lie in [0, 0.09] m')
        travel = (0.09-width)/2
        self.robot.apply_action(ArticulationAction(joint_positions=np.array([travel, -travel]),
                                                 joint_indices=self.finger_ids))

    def width(self):
        fingers = self.robot.get_joint_positions()[self.finger_ids]
        return float(0.09-fingers[0]+fingers[1])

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
    """Configurable UR5 columns with parallel conveyors between them."""
    def __init__(self, asset=None, belt_speed=0.06, max_velocity=2., max_acceleration=5.,
                 max_jerk=35., seed=None, n_robots=2, n_belts=None, n_objects=None, *,
                 layout_variant='standard', row_spacing=None, placement_enabled=False):
        self.layout = build_layout(n_robots, n_belts, row_spacing=row_spacing, variant=layout_variant)
        if placement_enabled:
            self.layout.placement_zones = build_placement_zones(self.layout.robots, row_spacing=self.layout.row_spacing)
        self.n_robots, self.n_belts = self.layout.n_robots, self.layout.n_belts
        self.seed = int(np.random.SeedSequence().entropy) if seed is None else seed
        self.initial_object_positions, memberships, self.preparation_zones = place_objects(self.layout, n_objects, self.seed)
        self.object_belts = {f'workpiece_{i}': belt for i, belt in enumerate(memberships)}
        print(f'Placement seed: {self.seed}; object positions: {self.initial_object_positions.tolist()}', flush=True)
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
            if not UR5_ASSET.is_file():
                raise FileNotFoundError(f'Missing bundled UR5 asset: {UR5_ASSET}')
            asset = UR5_ASSET.as_posix()
        self.arms = {name: ArmUnit(self.world, asset, '/World/UR5_'+name, pose)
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
        self.objects = {}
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
