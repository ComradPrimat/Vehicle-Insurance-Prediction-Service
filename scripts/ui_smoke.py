"""Alias for the local UI integration test."""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).with_name("check_web.py")))
