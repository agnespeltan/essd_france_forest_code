"""Command-line plumbing shared by the numbered scripts."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import Any

from lib.config import load_config
from lib.constants import PACKAGE_ROOT


def parse_config(doc: str | None,
                 add_args: Callable[[argparse.ArgumentParser], None] | None = None,
                 ) -> tuple[dict[str, Any], argparse.Namespace]:
    """Parse ``--config`` (default ``config.yaml`` next to the scripts) plus extra options."""
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=PACKAGE_ROOT / "config.yaml")
    if add_args is not None:
        add_args(p)
    args = p.parse_args()
    return load_config(args.config), args
