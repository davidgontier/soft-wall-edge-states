"""Edge states of tight-binding models with soft walls."""

from .models import Chain, honeycomb, ssh
from .spectrum import bulk_bands, edge_states, gaps, spectral_flow

__version__ = "1.0.0"
__all__ = [
    "Chain",
    "bulk_bands",
    "edge_states",
    "gaps",
    "honeycomb",
    "spectral_flow",
    "ssh",
]
