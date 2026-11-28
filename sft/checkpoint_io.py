"""Load trusted MiniPLE checkpoints on any OS (owner: P3).

The supplied full pretraining checkpoints pickle pathlib.PosixPath objects
(training arguments). On Windows these cannot be instantiated, so torch.load
fails with "cannot instantiate 'PosixPath' on your system". While loading, map
PosixPath to WindowsPath; the file bytes and the weights are untouched.

Only load trusted instructor/self-produced checkpoints (pickle).
"""
from __future__ import annotations

from pathlib import Path
import pathlib
import platform

import torch


def load_trusted_checkpoint(path: Path) -> dict:
    if platform.system() != "Windows":
        return torch.load(path, map_location="cpu", weights_only=False)
    original = pathlib.PosixPath
    pathlib.PosixPath = pathlib.WindowsPath
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    finally:
        pathlib.PosixPath = original
