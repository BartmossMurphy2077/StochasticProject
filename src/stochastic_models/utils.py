"""Shared inputs for the Amazon option experiments."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class AmazonCallCase:
    spot: float
    strike: float
    volatility: float
    rate: float = 0.03
    maturity: float = 1.0

    @property
    def barrier(self) -> float:
        return round(1.30 * self.spot, 2)


def amazon_call_case(start: Path) -> tuple[Path, pd.DataFrame, AmazonCallCase]:
    """Find the checkout from a notebook's cwd and calibrate the common case."""
    relative_data = Path("notebooks", "data", "amzn_2024_closes.csv")
    start = start.resolve()
    for root in (start, *start.parents):
        if (root / relative_data).is_file():
            break
    else:
        raise FileNotFoundError("Start from the checkout containing the bundled Amazon closes")

    history = pd.read_csv(root / relative_data, parse_dates=["date"])
    closes = history["close_usd"].to_numpy(dtype=float)
    if closes.size < 3 or not np.all(np.isfinite(closes)) or np.any(closes <= 0):
        raise ValueError("Historical closes must contain at least three finite positive prices")
    dates = history["date"]
    if dates.isna().any() or dates.duplicated().any() or not dates.is_monotonic_increasing:
        raise ValueError("Historical dates must be valid and strictly increasing")

    log_returns = np.diff(np.log(closes))
    volatility = float(log_returns.std(ddof=1) * np.sqrt(252))
    # Three selected student-ID digits, divided by 2.5.
    case = AmazonCallCase(spot=float(closes[-1]), strike=250 / 2.5, volatility=volatility)
    return root, history, case
