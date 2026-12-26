"""The one train/validation/test split rule for the whole team (notebook section 17).

Rule
----
* An outcome becomes KNOWN on a date: a cancellation on its cancellation date, a no-show on the arrival date,
  a completed stay on the departure date.
* TEST  = bookings with arrival on or after CUTOFF (the last six months of arrivals).
* TRAIN = bookings that arrive before CUTOFF AND whose outcome was already known before CUTOFF.
* EXCLUDED = stays that began before CUTOFF but finished after it (their outcome was not yet known).
* Inside TRAIN, the same rule one step earlier (VALID_CUTOFF, three months before) gives
  'fit' (use to train while tuning) and 'valid' (use to compare settings). Never tune on the test set.

Never split at random: a random split lets the model see the future.
"""
import numpy as np
import pandas as pd

CUTOFF = pd.Timestamp("2025-07-01")
VALID_CUTOFF = CUTOFF - pd.DateOffset(months=3)


def outcome_known_on(df):
    """Date on which each booking's outcome became known."""
    status = df["Booking_Status"]
    known = pd.to_datetime(df["Scheduled_Departure_Date"])                                  # completed stay
    known = known.where(status != "Cancelled", pd.to_datetime(df["Cancellation_Date"]))     # cancelled
    known = known.where(status != "No-show", pd.to_datetime(df["Scheduled_Arrival_Date"]))  # no-show
    return known


def _side(arrival, known_on, cutoff):
    return np.select([arrival >= cutoff, (arrival < cutoff) & (known_on < cutoff)], ["after", "before"], default="gap")


def assign_split(df, cutoff=CUTOFF, valid_cutoff=VALID_CUTOFF):
    """Returns a table (same index as df) with: known_on, split (train/test/excluded), train_part (fit/valid/gap for training rows, otherwise the same as split)."""
    arrival = pd.to_datetime(df["Scheduled_Arrival_Date"])
    known_on = outcome_known_on(df)

    side = _side(arrival, known_on, cutoff)
    split = pd.Series(np.select([side == "after", side == "before"], ["test", "train"], default="excluded"), index=df.index)

    v_side = _side(arrival, known_on, valid_cutoff)
    part = split.copy()                                  # test and excluded rows keep their split name
    in_train = split == "train"
    part[in_train & (v_side == "before")] = "fit"
    part[in_train & (v_side == "after")] = "valid"
    part[in_train & (v_side == "gap")] = "gap"
    return pd.DataFrame({"known_on": known_on, "split": split, "train_part": part})
