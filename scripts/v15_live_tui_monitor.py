#!/usr/bin/env python3
"""Thin CLI entrypoint delegating to `mars_titan.ops.v15_live_tui_monitor`."""

from __future__ import annotations

from mars_titan.ops.v15_live_tui_monitor import main

if __name__ == "__main__":
    raise SystemExit(main())
