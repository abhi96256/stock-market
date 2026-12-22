"""Transaction cost and breakeven accuracy math."""

from dataclasses import dataclass


@dataclass(frozen=True)
class BreakevenReport:
    """Summary of cost impact and required win-rate."""

    typical_move_pct: float
    round_trip_cost_pct: float
    cost_share_pct: float
    breakeven_accuracy: float
    recommended_threshold: float


def calculate_breakeven_accuracy(
    typical_move: float,
    round_trip_cost: float,
    edge_buffer: float = 0.015,
) -> BreakevenReport:
    """Compute breakeven accuracy using p = 0.5 + Cost / (2 * Move).

    Args:
        typical_move: Expected absolute move over the holding horizon (e.g. 0.0028 for 0.28%).
        round_trip_cost: Total round-trip cost as fraction (e.g. 0.0005 for 0.05%).
        edge_buffer: Extra probability margin above breakeven before taking a trade.
    """
    if typical_move <= 0:
        raise ValueError("typical_move must be positive.")

    breakeven = 0.5 + round_trip_cost / (2.0 * typical_move)
    breakeven = min(max(breakeven, 0.5), 1.0)
    recommended = min(breakeven + edge_buffer, 0.95)

    return BreakevenReport(
        typical_move_pct=typical_move * 100.0,
        round_trip_cost_pct=round_trip_cost * 100.0,
        cost_share_pct=(round_trip_cost / typical_move) * 100.0,
        breakeven_accuracy=breakeven,
        recommended_threshold=recommended,
    )
