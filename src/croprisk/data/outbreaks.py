"""Load and validate the outbreak-labels CSV.

Warns loudly whenever loaded rows are tagged `synthetic_placeholder` (see
`data/external/SYNTHETIC_DATA_NOTICE.md`) so it stays impossible to silently
report metrics against fabricated labels.
"""

import pandas as pd

from croprisk.config import settings
from croprisk.logging_config import get_logger

logger = get_logger(__name__)

REQUIRED_COLUMNS = {"date", "location_id", "state", "county", "lat", "lon", "host", "source"}


def load_outbreaks(path=None) -> pd.DataFrame:
    path = path or settings.outbreaks_csv
    df = pd.read_csv(path, parse_dates=["date"])

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"outbreaks CSV missing required columns: {sorted(missing)}")

    synthetic_mask = df["source"] == "synthetic_placeholder"
    if synthetic_mask.any():
        logger.warning(
            "%d/%d outbreak rows are SYNTHETIC PLACEHOLDER data, not real USABlight "
            "reports -- see data/external/SYNTHETIC_DATA_NOTICE.md. Do not report these "
            "metrics as the resume claim.",
            synthetic_mask.sum(),
            len(df),
        )

    return df.sort_values("date").reset_index(drop=True)
