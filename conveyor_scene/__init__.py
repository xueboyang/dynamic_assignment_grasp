"""Multi-conveyor layout and calibrated UR5 / Estun ER7 scene adapters."""
from pathlib import Path


UR5_ASSET = Path(__file__).resolve().parent / 'assets' / 'ur5.usd'
ER7_ASSET = Path(__file__).resolve().parent / 'assets' / 'er7' / 'er7_single_with_tool0803.urdf'


def normalize_robot_model(name: str | None) -> str:
    model = 'ur5' if name is None else str(name).strip().lower()
    if model not in ('ur5', 'er7'):
        raise ValueError(f"Unsupported robot_model '{name}'; expected 'ur5' or 'ER7'")
    return model
