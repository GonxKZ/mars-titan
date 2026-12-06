"""MARS-TITAN V15 Beyond-SOTA Foundations Package.

Keep this package root intentionally lightweight: do NOT eagerly import sibling
subpackages (`contracts`, `data_pipeline`, `rl_worlds`, `kernels`, `stats`) so
independent components can be imported cleanly in isolation.
"""

from __future__ import annotations

__version__ = "15.0.0-tier-a"

__all__ = ["__version__"]
