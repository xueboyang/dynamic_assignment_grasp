"""SDK-independent scene geometry; planning policies do not live here."""
from dataclasses import dataclass, field
import numpy as np
from .placement import BELT_CENTER, BELT_SIZE, PREPARATION_BOUNDS_XY, sample_object_positions

PRESETS = {2: (1, 1), 4: (2, 2), 8: (3, 2, 3), 16: (4, 4, 4, 4)}
LAYOUT_VARIANTS = ('standard', 'compact16')
COMPACT16_ROW_SPACING_M = .85


@dataclass
class SceneLayout:
    n_robots: int
    n_belts: int
    columns: tuple
    robots: dict
    belts: list
    station_y: np.ndarray
    target_region: tuple
    variant: str = 'standard'
    row_spacing: float = 1.2
    placement_zones: dict = field(default_factory=dict)

    def describe(self):
        return dict(n_robots=self.n_robots, n_belts=self.n_belts, columns=list(self.columns),
            variant=self.variant, row_spacing_m=self.row_spacing,
            robots={name: {'base_pose': pose.tolist()} for name, pose in self.robots.items()},
            belts=[dict(index=i, center=c.tolist(), size=s.tolist()) for i, (c, s) in enumerate(self.belts)],
            station_y=self.station_y.tolist(), target_region=[v.tolist() for v in self.target_region],
            placement_zones=self.placement_zones)


def build_placement_zones(robots, row_spacing=1.2):
    """A passive receiving platform on the robot side of the conveyor."""
    compact = row_spacing is not None and float(row_spacing) < 1.12
    x_off = .20 if compact else .18
    x_size = .18 if compact else .22
    y_off = min(.38, float(row_spacing) * .355) if compact else .38
    y_size = .20 if compact else .32
    slot_step = .065 if compact else .09
    zones = {}
    for name, base in robots.items():
        base = np.asarray(base)
        center = (base @ np.array([x_off, y_off, .05, 1.]))[:3]
        slots = [(base @ np.array([x_off, y_off+offset, .17, 1.]))[:3].tolist()
                 for offset in (0., -slot_step, slot_step)]
        zones[name] = dict(center=center.tolist(), size=[x_size, y_size, .10],
                           slots=slots, surface_z_m=float(center[2]+.05))
    return zones


def build_layout(n_robots=2, n_belts=None, row_spacing=None, *, variant='standard'):
    """Robot columns bracket parallel +Y belts, 1 m apart in X.

    Keep the original left/right names and bases for the 2/4 robot presets.
    Interior columns are staggered when they contain fewer robots.
    """
    if isinstance(n_robots, bool) or n_robots not in PRESETS:
        raise ValueError('n_robots must be 2, 4, 8 or 16')
    if variant not in LAYOUT_VARIANTS or (variant == 'compact16' and n_robots != 16):
        raise ValueError('Layout variant must be standard or compact16 (16 robots only)')
    columns = PRESETS[n_robots]
    expected = len(columns)-1
    if n_belts is None:
        n_belts = expected
    if isinstance(n_belts, bool) or n_belts != expected:
        raise ValueError(f'{n_robots} robots require n_belts={expected}, columns={columns}')
    if row_spacing is None:
        row_spacing = COMPACT16_ROW_SPACING_M if variant == 'compact16' else 1.2
    # Preparation zones move with the stations and must stay disjoint.
    min_spacing = float(np.ptp(PREPARATION_BOUNDS_XY[:, 1]))
    if not np.isfinite(row_spacing) or row_spacing < min_spacing:
        raise ValueError(f'Row spacing must be at least {min_spacing:g} m for {variant}')
    stations = np.arange(max(columns), dtype=float)*row_spacing
    robots = {}
    for column, count in enumerate(columns):
        ys = np.linspace(0., stations[-1], count) if count == len(stations) else (np.arange(count)+.5)*row_spacing
        for row, y in enumerate(ys):
            if n_robots <= 4:
                name = ('left' if column == 0 else 'right')+(f'_{row}' if row else '')
            else:
                name = f'robot_c{column}_r{row}'
            faces_left = column == len(columns)-1 or (column > 0 and row % 2 == 0)
            pose = np.eye(4)
            if faces_left:
                # Exact same pi rotation as the legacy scene (including tiny sin(pi)).
                c, s = np.cos(np.pi), np.sin(np.pi)
                pose[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
            pose[:3, 3] = [float(column), float(y), 0.]
            robots[name] = pose
    # Preserve left,right iteration order, then append the copied pair.
    if n_robots == 4:
        robots = {name: robots[name] for name in ('left', 'right', 'left_1', 'right_1')}
    belts = []
    for i in range(n_belts):
        center, size = BELT_CENTER.copy(), BELT_SIZE.copy()
        center[0] += i
        center[1] = stations[-1]/2
        size[1] += stations[-1]
        belts.append((center, size))
    region = (np.array([.32, -.85, .18]), np.array([.68+(n_belts-1), stations[-1]+.85, .26]))
    return SceneLayout(n_robots, n_belts, columns, robots, belts, stations, region, variant, float(row_spacing))


def place_objects(layout, count=None, seed=None):
    """Random, non-overlapping upstream prep zones for each longitudinal station.

    Balance object counts across belts and stations. The first legacy two-box
    station uses the original seed unchanged; other zones have independent seeds.
    """
    count = layout.n_robots if count is None else count
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise ValueError('n_objects must be a positive integer')
    zones = layout.n_belts*len(layout.station_y)
    children = np.random.SeedSequence(seed).spawn(zones)
    positions, memberships, preparations = [], [], []
    for belt in range(layout.n_belts):
        per_belt = count//layout.n_belts+int(belt < count % layout.n_belts)
        for station, y in enumerate(layout.station_y):
            amount = per_belt//len(layout.station_y)+int(station < per_belt % len(layout.station_y))
            index = belt*len(layout.station_y)+station
            offset = np.array([float(belt), y, 0.])
            bounds = PREPARATION_BOUNDS_XY+offset[:2]
            preparations.append(dict(belt=belt, station=station, bounds_xy=bounds.tolist()))
            if amount:
                local_seed = seed if index == 0 else int(children[index].generate_state(1, dtype=np.uint64)[0])
                positions.extend(sample_object_positions(amount, local_seed)+offset)
                memberships.extend([belt]*amount)
    return np.array(positions), memberships, preparations
