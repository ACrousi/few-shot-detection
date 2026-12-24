"""Platform-neutral application paths."""
from pathlib import Path
import os

PROJECT = Path(os.environ.get("FEW_SHOT_HOME", Path(__file__).resolve().parents[3])).resolve()
ARTIFACTS = PROJECT / 'artifacts'
CASES_DIR = PROJECT / 'data/gallery'
