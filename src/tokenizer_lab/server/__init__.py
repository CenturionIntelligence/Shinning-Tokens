"""Local UI server: loopback-only explorer, cache management and benchmark runs."""

from .web import LabServer, adapter, serve

__all__ = ["LabServer", "adapter", "serve"]
