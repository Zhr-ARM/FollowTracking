"""Package-relative model locations, independent of the working directory."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / 'models'
YOLO = MODELS / 'yolo'
NANOTRACK = MODELS / 'nanotrack'
