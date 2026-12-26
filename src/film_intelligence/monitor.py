"""When to stop trusting the model.

A list can grow worse without anybody noticing, since a member who finds nothing doesn't complain. The signal is
therefore the advantage over the simple rule: how many more members the model helps than the popularity list does, in
the same month and on the same members. A quiet month hurts both, whereas an old model only hurts itself.
"""

from __future__ import annotations

import pandas as pd


def verdict(months: pd.DataFrame, promised: float, share: float = 0.5) -> pd.DataFrame:
    """Adds what to do. `promised` is the advantage of the exam, and less than `share` of it calls for a new training.

    The alarm rings only when even the upper end of the 95% range lies below the limit, so that chance alone seldom
    rings it. Between the two it says that the next month should be watched closely.
    """
    out = months.copy()
    limit = share * promised
    out["limit"] = limit
    out["verdict"] = "trust"
    out.loc[out["gain_low"] < limit, "verdict"] = "watch closely"
    out.loc[out["gain_high"] < limit, "verdict"] = "learn again"
    return out
