"""Every path and every choice a person might want to change, in one place."""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path

ROOT = Path(os.environ.get("FILMS_HOME", Path(__file__).resolve().parents[2]))
SQL = ROOT / "sql"
RAW = Path(os.environ.get("FILMS_RAW", ROOT / "data" / "raw"))
ARTIFACTS = Path(os.environ.get("FILMS_ARTIFACTS", ROOT / "artifacts"))
REPORTS = Path(os.environ.get("FILMS_REPORTS", ROOT / "reports"))
STORE = ARTIFACTS / "store"
WAREHOUSE = ARTIFACTS / "warehouse.duckdb"

SEED = 7

# Days are counted from here, so that a date fits into two bytes.
DAY_ZERO = date(1999, 1, 1)


def day(text: str) -> int:
    """The number of a date such as 2005-09-01."""
    return (date.fromisoformat(text) - DAY_ZERO).days


# Everything is chosen on July and August 2005. September and October are the exam. The comparison of the models was
# run on them once, and the test with new members twice (see `onboard` in pipeline.py).
# November and December serve only to watch the model grow old, since the contest held back many of their ratings.
VALIDATION = ("2005-07-01", "2005-09-01")
TEST = ("2005-09-01", "2005-11-01")
RENEWED = "2005-11-01"  # the day on which everything is learnt again, to see whether this brings the advantage back

LOVED = 4  # a film is loved with four or five stars, as in the first version of the project
SLOTS = 10  # films a member sees at a time
ENOUGH_HISTORY = 5  # ratings before a member's list is judged; members with fewer are studied on their own

# BETA and SEGMENTS were chosen among several values on July and August 2005 (see notebook 3). The other sizes are the
# first version's or ordinary ones, which fit the computer, and weren't compared.
D_STARS = 32  # numbers per member and film in the ALS, as in the first version
RIDGE = 0.05  # the lambda of the first version, now multiplied by how many ratings a member or film has
D = 64  # numbers in a position of the encoder-decoder
BETA = 0.004  # how strongly positions are drawn towards the bells of the segments (0.02 and 0.1 were worse)
STEPS = 3000
JOINT_STEPS = 900
SEGMENTS = 8
RULE_FILMS = 4000  # the films that rules and network are about; they carry 95% of all love
LIMIT = 0.05  # no film on more than one list in twenty: the choice of the decision stage
