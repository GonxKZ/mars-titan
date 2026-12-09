"""Single campaign launcher for the V13 runs (DGX GB10 and Colab RTX PRO 6000 nodes)."""

from mars_titan.training.campaign_v13.jobs import JobSpec, build_node_queue

__all__ = ["JobSpec", "build_node_queue"]
