"""Errors raised by the video engine."""

from __future__ import annotations


class FreeVideoError(RuntimeError):
    """A free video could not be made (missing key, every free service exhausted, bad option)."""


__all__ = ["FreeVideoError"]
