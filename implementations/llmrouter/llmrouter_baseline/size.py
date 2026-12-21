"""Model-size parsing, faithfully ported from upstream LLMRouter.

Upstream source: ``llmrouter/models/largest_llm/router.py::parse_size`` (the
identical helper also appears in ``smallest_llm/router.py``).
"""

from __future__ import annotations


def parse_size(size_str: str) -> float:
    """Parse a model-size string into billions of parameters.

    Supported suffixes: ``K`` (thousands), ``M`` (millions), ``B`` (billions),
    ``T`` (trillions). A raw numeric string is treated as billions. Unparseable
    input returns ``0.0`` (matching upstream behaviour).

    This is a 1:1 port of upstream ``parse_size``; the only difference is
    typing (upstream's ``size_str`` is already a ``str``).
    """
    size_str = str(size_str).strip().upper()
    try:
        if size_str.endswith("K"):
            return float(size_str[:-1]) / 1e6
        elif size_str.endswith("M"):
            return float(size_str[:-1]) / 1e3
        elif size_str.endswith("B"):
            return float(size_str[:-1])
        elif size_str.endswith("T"):
            return float(size_str[:-1]) * 1e3
        else:
            # Treat a raw numeric string as billions directly.
            return float(size_str)
    except Exception:
        return 0.0
