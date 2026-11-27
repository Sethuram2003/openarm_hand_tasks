"""USD assets used by openarm_hand_tasks (all under assets/data/).

* artery_forceps/       NVIDIA SimReady "instrument_artery_forceps_b01"
* steriling_container/  NVIDIA SimReady "container_system_sterilising_e01"
      Both from huggingface.co/datasets/nvidia/simready-assets, licence CC-BY-4.0
      (credit NVIDIA wherever you publish results or the repo).
* seattle_lab_table/    Isaac Sim prop Props/Mounts/SeattleLabTable
* robot/                OpenArm bimanual + Wuji Hand 2.2 glove hands, exported from Isaac Sim
"""

from pathlib import Path

ASSETS_DIR: Path = Path(__file__).resolve().parent / "data"

OPENARM_HAND_USD: Path = (
    ASSETS_DIR / "robot" / "openarm_w_hand" / "openarm_hand.usda"
)

ARTERY_FORCEPS_USD: Path = (
    ASSETS_DIR / "artery_forceps" / "sm_instrument_artery_forceps_b01_01.usd"
)

STERILIZING_CONTAINER_USD: Path = (
    ASSETS_DIR / "steriling_container" / "sm_container_system_sterilising_e01_01.usd"
)

STERILIZING_CONTAINER_OPEN_USD: Path = (
    ASSETS_DIR / "steriling_container" / "container_open_kinematic.usda"
)

TABLE_INSTANCEABLE_USD: Path = (
    ASSETS_DIR / "seattle_lab_table" / "table_instanceable.usd"
)

__all__ = [
    "ASSETS_DIR",
    "OPENARM_HAND_USD",
    "ARTERY_FORCEPS_USD",
    "STERILIZING_CONTAINER_USD",
    "STERILIZING_CONTAINER_OPEN_USD",
    "TABLE_INSTANCEABLE_USD",
]


def validate_assets() -> None:
    """Raise FileNotFoundError listing every USD file above that is not on disk."""
    missing = []
    for name in __all__:
        value = globals()[name]
        if isinstance(value, Path) and value.suffix in {".usd", ".usda", ".usdc"}:
            if not value.exists():
                missing.append(f"  {name}: {value}")
    if missing:
        raise FileNotFoundError(
            "Missing openarm_hand_tasks assets:\n" + "\n".join(missing)
        )