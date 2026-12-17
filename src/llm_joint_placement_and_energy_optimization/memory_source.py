"""Stub interface for future Colab-derived memory-profile data."""

from __future__ import annotations

from collections.abc import Mapping


class ColabMemoryLoader:
    """Placeholder for a future read-only Colab memory data adapter."""

    def load(self, parameters: Mapping[str, object]) -> Mapping[str, object]:
        """Return memory coefficients for ``parameters`` once implemented."""
        del parameters
        raise NotImplementedError("Colab memory loading has not been implemented.")
