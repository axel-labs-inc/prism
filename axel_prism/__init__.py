"""Axel Prism — zero-dependency 3D GPU tensor microscope and live telemetry tap."""

from .tap import PrismTap, decode_q8, encode_q8

__version__ = "1.2.0"
__all__ = ["PrismTap", "encode_q8", "decode_q8", "__version__"]
