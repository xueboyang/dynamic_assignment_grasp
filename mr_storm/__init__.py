"""Load this project's MR-STORM and cuRobo sources exclusively."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
CUROBO_SRC = ROOT / 'third_party' / 'curobo' / 'src'
for name, location in [('projects_root', ROOT), ('curobo', CUROBO_SRC)]:
    existing = sys.modules.get(name)
    if existing is not None and (not getattr(existing, '__file__', None)
                                 or Path(existing.__file__).resolve().parent != location/name):
        raise RuntimeError(f'{name} is already loaded from another project. Use a fresh Python process.')
    if not sys.path or sys.path[0] != str(location):
        sys.path.insert(0, str(location))

from .controller import GraspPlanner
from .er7_controller import ER7GraspPlanner


def create_grasp_planner(robot_model, *args, **kwargs):
    """Instantiate the controller matching robot_model ('ur5' or 'er7')."""
    if str(robot_model).strip().lower() == 'er7':
        return ER7GraspPlanner(*args, **kwargs)
    return GraspPlanner(*args, **kwargs)


__all__ = ['GraspPlanner', 'ER7GraspPlanner', 'create_grasp_planner']
