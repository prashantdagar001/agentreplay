"""Token prices, used to estimate the cost of each LLM step.

Prices change often, so Agent Replay ships with none built in: set the ones you use with
:func:`set_pricing`. Steps for models without a price simply have no cost.
"""

from __future__ import annotations

_PRICES: dict[str, tuple[float, float]] = {}


def set_pricing(model: str, input_per_million: float, output_per_million: float) -> None:
    """Set USD prices per million input and output tokens for ``model``.

    A price set for ``"gpt-4o"`` also applies to ``"gpt-4o-2024-08-06"`` (prefix match).
    """
    _PRICES[model] = (input_per_million, output_per_million)


def clear_pricing() -> None:
    _PRICES.clear()


def cost_for(
    model: str | None, input_tokens: int | None, output_tokens: int | None
) -> float | None:
    if not model or (input_tokens is None and output_tokens is None):
        return None
    price = _PRICES.get(model)
    if price is None:
        matches = [m for m in _PRICES if model.startswith(m)]
        if not matches:
            return None
        price = _PRICES[max(matches, key=len)]
    in_price, out_price = price
    return ((input_tokens or 0) * in_price + (output_tokens or 0) * out_price) / 1_000_000
