"""Shared locations for pipeline inputs and generated outputs."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "data" / "inputs"
OUTPUT_DIR = ROOT / "outputs"
