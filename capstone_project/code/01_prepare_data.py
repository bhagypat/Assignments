"""
01_prepare_data.py   (Member 1: data preparation)

What it does
    1. Loads the three Domain 15 CSV files from the 'data' folder.
    2. Audits every column against the data dictionary: keep, keep for analysis only, or drop (with a verified reason).
    3. Cleans text labels, fills blanks without hiding them (flag columns), parses dates.
    4. Runs consistency checks (Booked = Listed x (1 - Discount), net revenue identity, and so on).
    5. Adds the outcome labels and the shared train / validation / test split (common/split.py).
    6. Saves  data/processed/bookings_clean.csv  and  data/processed/column_audit.csv.

Who uses the output
    * Member 1's 02_features.py (booking-time features only).
    * Members 3 and 4 need the columns that are known only AFTER the outcome (revenue, satisfaction), so they are kept
      here and tagged "analysis only" in column_audit.csv. They must never become model inputs: 02_features.py enforces this.

Run from anywhere:   python code/01_prepare_data.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))       # so 'common' is found however the script is started
from common.paths import data_dir, processed_dir
from common.split import CUTOFF, VALID_CUTOFF, assign_split

AT_BOOKING = "At booking / recorded booking attribute"
POST_OUTCOME = "After cancellation, arrival, stay, or settlement"
ADMIN = "Extraction / administration"
DATE_COLS = ["Booking_Date", "Scheduled_Arrival_Date", "Scheduled_Departure_Date", "Cancellation_Date"]


def banner(text):
    print("\n" + "=" * 88 + f"\n{text}\n" + "=" * 88)


DATA, OUT = data_dir(), processed_dir()

# --------------------------------------------------------------------------------------------------
banner("1. Load")
bookings = pd.read_csv(DATA / "Hospitality_Tourism.csv", low_memory=False)
dictionary = pd.read_csv(DATA / "Hospitality_Tourism_Data_Dictionary.csv")
label = dictionary[dictionary["Dataset"] == "Hospitality_Tourism.csv"].set_index("Column")["Information_Availability"]

assert set(label.index) == set(bookings.columns), "dictionary and data columns differ"
assert bookings["Booking_ID"].is_unique, "duplicate Booking_ID"
print(f"{bookings.shape[0]:,} bookings x {bookings.shape[1]} columns; data folder: {DATA}")
print(label.value_counts().to_string())

# --------------------------------------------------------------------------------------------------
banner("2. Column audit: what we keep and what we drop (every drop is checked, not assumed)")
arrival = pd.to_datetime(bookings["Scheduled_Arrival_Date"])
booked_on = pd.to_datetime(bookings["Booking_Date"])

duplicates = {   # column: (the column it copies, True if the copy is exact on every row)
    "Reservation_Reference": ("Booking_ID", bookings["Reservation_Reference"].eq(bookings["Booking_ID"]).all()),
    "Customer_Profile_Code": ("Guest_ID", bookings["Customer_Profile_Code"].eq(bookings["Guest_ID"]).all()),
    "Advance_Booking_Days": ("Lead_Time_Days", bookings["Advance_Booking_Days"].eq(bookings["Lead_Time_Days"]).all()),
    "Scheduled_Stay_Hours": ("Scheduled_Nights x 24", bookings["Scheduled_Stay_Hours"].eq(bookings["Scheduled_Nights"] * 24).all()),
    "Arrival_Month": ("month of Scheduled_Arrival_Date", bookings["Arrival_Month"].eq(arrival.dt.month).all()),
}
constants = ["Hotel_Group", "Country", "Currency"]
for col, (copies, exact) in duplicates.items():
    assert exact, f"{col} is not an exact copy of {copies}"
for col in constants:
    assert bookings[col].nunique() == 1, f"{col} is not constant"

legacy = "Legacy_Marketing_Code"
legacy_rates = (bookings["Booking_Status"] != "Completed").groupby(bookings[legacy]).mean() * 100
print(f"{legacy}: non-completion rate is {legacy_rates.min():.1f}% to {legacy_rates.max():.1f}% across codes")

drop = {}
for col in label.index[label == ADMIN]:
    drop[col] = "administrative column (data dictionary)"
for col, (copies, _) in duplicates.items():
    drop[col] = f"exact copy of {copies} (verified)"
for col in constants:
    drop[col] = f"constant: only '{bookings[col].iloc[0]}' (verified)"
drop[legacy] = (f"legacy marketing code; non-completion only {legacy_rates.min():.1f}%-{legacy_rates.max():.1f}% "
                f"across its {bookings[legacy].nunique()} codes, so it carries no signal")

rows = []
for col in bookings.columns:
    if col in drop:
        action, reason = "drop", drop[col]
    elif label[col] == POST_OUTCOME:
        action, reason = "keep: analysis only", "known only after the outcome; never a model input"
    else:
        action, reason = "keep: booking-time", "known at booking"
    rows.append((col, label[col], action, reason))
audit = pd.DataFrame(rows, columns=["column", "dictionary_label", "action", "reason"])
print(audit["action"].value_counts().to_string())

# --------------------------------------------------------------------------------------------------
banner("3. Clean")
df = bookings.drop(columns=list(drop)).copy()

for col in df.columns:                                           # stray spaces such as 'ota ' and 'gold '
    if df[col].dtype == object or pd.api.types.is_string_dtype(df[col].dtype):    # works on pandas 2 and 3, also with blanks
        df[col] = df[col].str.strip()


def map_labels(series, mapping, name):
    """Standardise spelling; stop if an unexpected label appears instead of silently turning it into a blank."""
    mapped = series.str.lower().map(mapping)
    unexpected = series.notna() & mapped.isna()
    assert not unexpected.any(), f"unexpected {name} labels: {series[unexpected].unique()}"
    return mapped


df["Booking_Channel"] = map_labels(df["Booking_Channel"], {"ota": "OTA", "direct": "Direct", "corporate": "Corporate",
                                                           "travel agent": "Travel Agent"}, "Booking_Channel")
assert df["Booking_Channel"].notna().all()

# Membership: 67% blank. We call blank and 'none' the same: 'No membership' (the plain word 'None' is read by pandas as missing).
df["membership_missing"] = df["Membership_Tier"].isna().astype(int)
df["Membership_Tier"] = map_labels(df["Membership_Tier"], {"silver": "Silver", "gold": "Gold", "none": "No membership"},
                                   "Membership_Tier").fillna("No membership")

df["Guest_Segment"] = df["Guest_Segment"].fillna("Unknown")
df["Meal_Plan"] = df["Meal_Plan"].fillna("Unknown")
df["special_requests_missing"] = df["Special_Requests_Count"].isna().astype(int)
df["Special_Requests_Count"] = df["Special_Requests_Count"].fillna(0)

# Survey non-response is flagged, never filled: a missing score is not a score of zero.
df["survey_missing"] = ((df["Booking_Status"] == "Completed") & df["Guest_Satisfaction_Score"].isna()).astype(int)

for col in DATE_COLS:
    df[col] = pd.to_datetime(df[col])

print("Booking_Channel :", df["Booking_Channel"].value_counts().to_dict())
print("Membership_Tier :", df["Membership_Tier"].value_counts().to_dict(), "| blanks flagged:", int(df["membership_missing"].sum()))
print("Guest_Segment   :", df["Guest_Segment"].value_counts().to_dict())
print("Meal_Plan       :", df["Meal_Plan"].value_counts().to_dict())
print(f"Special requests blank: {int(df['special_requests_missing'].sum())} (set to 0 and flagged)")
print(f"Completed stays with no satisfaction score: {int(df['survey_missing'].sum()):,} (flagged, not filled)")

# --------------------------------------------------------------------------------------------------
banner("4. Consistency checks")
checks = {
    "Lead_Time_Days = arrival - booking date": (df["Scheduled_Arrival_Date"] - df["Booking_Date"]).dt.days.eq(df["Lead_Time_Days"]),
    "Scheduled_Nights = departure - arrival": (df["Scheduled_Departure_Date"] - df["Scheduled_Arrival_Date"]).dt.days.eq(df["Scheduled_Nights"]),
    "Booked rate = Listed x (1 - Discount)": (df["Listed_Room_Rate_INR"] * (1 - df["Discount_Pct"] / 100) - df["Booked_Room_Rate_INR"]).abs() < 0.02,
    "Booked value = rate x nights x rooms": (df["Booked_Room_Rate_INR"] * df["Scheduled_Nights"] * df["Rooms_Booked"] - df["Booked_Value_INR"]).abs() < 1,
    "Net = realized + fees - commission - acquisition": (df["Realized_Room_Revenue_INR"] + df["Cancellation_NoShow_Fee_INR"]
                                                         - df["Channel_Commission_INR"] - df["Acquisition_Cost_INR"]
                                                         - df["Net_Revenue_After_Channel_Costs_INR"]).abs() < 1,
    "Commission = % x (room revenue + fees)": ((df["Realized_Room_Revenue_INR"] + df["Cancellation_NoShow_Fee_INR"])
                                               * df["Channel_Commission_Pct"] / 100 - df["Channel_Commission_INR"]).abs() < 1,
    "Cancellation date present only when Cancelled": df["Cancellation_Date"].notna().eq(df["Booking_Status"] == "Cancelled"),
}
failed = []
for name, ok in checks.items():
    print(f"  {'OK   ' if ok.all() else 'FAIL '} {name}: {ok.mean() * 100:.2f}% of rows")
    if not ok.all():
        failed.append(name)
assert not failed, f"consistency checks failed: {failed}"

cancelled = df[df["Booking_Status"] == "Cancelled"]
print(f"  Info: {int((cancelled['Cancellation_Date'] < cancelled['Booking_Date']).sum())} cancellations dated before the booking date, "
      f"{int((cancelled['Cancellation_Date'] == cancelled['Booking_Date']).sum())} on the same day, "
      f"{int((cancelled['Cancellation_Date'] > cancelled['Scheduled_Arrival_Date']).sum())} after the arrival date")

# --------------------------------------------------------------------------------------------------
banner("5. Outcome labels and the shared split")
df["outcome"] = df["Booking_Status"]
df["y_cancelled"] = (df["outcome"] == "Cancelled").astype(int)
df["y_noshow"] = (df["outcome"] == "No-show").astype(int)
df["y_noncompleted"] = (df["outcome"] != "Completed").astype(int)
df = df.join(assign_split(df))

lead = ["Booking_ID", "Guest_ID", "split", "train_part", "known_on", "outcome", "y_cancelled", "y_noshow", "y_noncompleted"]
df = df[lead + [c for c in df.columns if c not in lead]]

print(f"Test starts {CUTOFF.date()}; validation inside training starts {VALID_CUTOFF.date()}")
part = np.where(df["split"] == "train", "train (" + df["train_part"] + ")", df["split"])
summary = df.assign(part=part).groupby("part")["outcome"].value_counts().unstack(fill_value=0)
summary["total"] = summary.sum(axis=1)
summary["non-completion %"] = ((summary["Cancelled"] + summary["No-show"]) / summary["total"] * 100).round(1)
print(summary.to_string())

# --------------------------------------------------------------------------------------------------
banner("6. Save")
df.to_csv(OUT / "bookings_clean.csv", index=False)
audit.to_csv(OUT / "column_audit.csv", index=False)
print(f"{OUT / 'bookings_clean.csv'}   ({df.shape[0]:,} rows x {df.shape[1]} columns)")
print(f"{OUT / 'column_audit.csv'}   (one row per original column: kept or dropped, and why)")
print("\nNext: python code/02_features.py")
