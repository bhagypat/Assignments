"""
02_features.py   (Member 1: feature engineering)

What it does
    1. Reads data/processed/bookings_clean.csv (made by 01_prepare_data.py) and the room-inventory file.
    2. Builds ONLY features that were known at booking time (the list is in FEATURES below).
    3. Proves it: every source column must be labelled "At booking" in the data dictionary (or be historical inventory).
       The one exception is documented where it is used (demand pressure).
    4. Saves
          data/processed/features_train.csv    (split = train; train_part = fit or valid, for tuning)
          data/processed/features_test.csv     (split = test; use ONCE, for the final score)
          data/processed/feature_dictionary.csv (what each feature is, where it comes from)

Notes for Member 2 (models)
    * Each file holds: IDs and dates, the labels (outcome, y_cancelled, y_noshow, y_noncompleted), then the features.
    * Text features (Hotel_ID, Booking_Channel, ...) are left as text. Encode them inside your model pipeline, fitted on training rows only.
    * Tune on train_part == 'valid' after fitting on 'fit'. Rows with train_part == 'gap' can be ignored.
    * Net revenue is deliberately NOT here. expected_margin_inr is the safe, at-booking version.

Run from anywhere:   python code/02_features.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.paths import data_dir, processed_dir

AT_BOOKING = "At booking / recorded booking attribute"
POST_OUTCOME = "After cancellation, arrival, stay, or settlement"
DATES = ["Booking_Date", "Scheduled_Arrival_Date", "Scheduled_Departure_Date", "Cancellation_Date", "known_on"]
CATEGORY_FEATURES = ["Hotel_ID", "Location_Type", "Guest_Segment", "Membership_Tier", "Booking_Channel", "Room_Category",
                     "Meal_Plan", "Deposit_Type", "lead_band", "season"]


def banner(text):
    print("\n" + "=" * 88 + f"\n{text}\n" + "=" * 88)


DATA, OUT = data_dir(), processed_dir()
bk = pd.read_csv(OUT / "bookings_clean.csv", low_memory=False, parse_dates=DATES)
inventory = pd.read_csv(DATA / "Hospitality_Tourism_Room_Availability.csv", parse_dates=["Stay_Date"])
audit = pd.read_csv(OUT / "column_audit.csv")
label = audit.set_index("column")["dictionary_label"]

# --------------------------------------------------------------------------------------------------
banner("1. Feature list: name, group, source columns, meaning")
# (feature, group, source columns in the original data, meaning)
FEATURES = [
    ("Lead_Time_Days", "booking", ["Lead_Time_Days"], "days between booking and arrival"),
    ("lead_band", "booking", ["Lead_Time_Days"], "lead time band: 0-7, 8-14, 15-30, 31-60, 61+ days"),
    ("Scheduled_Nights", "booking", ["Scheduled_Nights"], "nights per room"),
    ("Rooms_Booked", "booking", ["Rooms_Booked"], "rooms in the reservation"),
    ("Room_Category", "booking", ["Room_Category"], "Standard, Deluxe or Suite"),
    ("Meal_Plan", "booking", ["Meal_Plan"], "meal plan (Unknown if blank)"),
    ("Deposit_Type", "booking", ["Deposit_Type"], "No Deposit, Refundable or Non-refundable"),
    ("Booking_Channel", "booking", ["Booking_Channel"], "OTA, Direct, Corporate or Travel Agent"),
    ("Hotel_ID", "place", ["Hotel_ID"], "hotel identifier"),
    ("Location_Type", "place", ["Location_Type"], "Business, Leisure or Mixed"),
    ("Adults", "party", ["Adults"], "adults in the reservation"),
    ("Children", "party", ["Children"], "children in the reservation"),
    ("party_size", "party", ["Adults", "Children"], "adults + children"),
    ("has_children", "party", ["Children"], "1 if any children"),
    ("Guest_Segment", "guest", ["Guest_Segment"], "Leisure, Business, Family, Group (Unknown if blank)"),
    ("Membership_Tier", "guest", ["Membership_Tier"], "Silver, Gold or No membership"),
    ("membership_missing", "guest", ["Membership_Tier"], "1 if the membership field was blank in the source"),
    ("Special_Requests_Count", "guest", ["Special_Requests_Count"], "special requests (0 if blank)"),
    ("special_requests_missing", "guest", ["Special_Requests_Count"], "1 if the field was blank in the source"),
    ("Prior_Completed_Stays", "history", ["Prior_Completed_Stays"], "guest's completed stays before this booking (provided; checked in notebook section 15)"),
    ("Prior_Cancellations", "history", ["Prior_Cancellations"], "guest's cancellations before this booking (provided)"),
    ("prior_bookings", "history", ["Prior_Completed_Stays", "Prior_Cancellations"], "completed stays + cancellations before this booking"),
    ("prior_cancel_share", "history", ["Prior_Completed_Stays", "Prior_Cancellations"], "cancellations / prior bookings (0 if no history)"),
    ("Discount_Pct", "price", ["Discount_Pct"], "discount on the listed rate"),
    ("Booked_Room_Rate_INR", "price", ["Booked_Room_Rate_INR"], "discounted rate per room per night"),
    ("Booked_Value_INR", "price", ["Booked_Value_INR"], "rate x nights x rooms"),
    ("Channel_Commission_Pct", "price", ["Channel_Commission_Pct"], "assumed commission rate of the channel"),
    ("Acquisition_Cost_INR", "price", ["Acquisition_Cost_INR"], "recorded acquisition cost of the booking"),
    ("expected_margin_inr", "price", ["Booked_Value_INR", "Channel_Commission_Pct", "Acquisition_Cost_INR"],
     "booked value x (1 - commission %) - acquisition cost. Known at booking; NOT net revenue"),
    ("arrival_month", "calendar", ["Scheduled_Arrival_Date"], "month of arrival (1-12)"),
    ("arrival_dow", "calendar", ["Scheduled_Arrival_Date"], "day of week of arrival (0 = Monday)"),
    ("arrival_is_weekend", "calendar", ["Scheduled_Arrival_Date"], "1 if arrival is Saturday or Sunday"),
    ("season", "calendar", ["Scheduled_Arrival_Date"], "India seasons (our assumption): Winter Dec-Feb, Summer Mar-May, Monsoon Jun-Sep, Post-monsoon Oct-Nov"),
    ("rooms_reserved_at_booking", "demand", ["Hotel_ID", "Room_Category", "Rooms_Booked", "Booking_Date", "Scheduled_Arrival_Date",
                                             "Scheduled_Departure_Date"],
     "rooms of the same hotel and room type already reserved (and not yet cancelled) for the arrival night on the day of this booking"),
    ("available_rooms_arrival_night", "demand", ["Hotel_ID", "Room_Category", "Scheduled_Arrival_Date"],
     "rooms available that night (room-inventory file)"),
    ("demand_pressure", "demand", ["Hotel_ID", "Room_Category", "Rooms_Booked", "Booking_Date", "Scheduled_Arrival_Date",
                                   "Scheduled_Departure_Date"], "rooms reserved at booking / rooms available that night; blank where history is incomplete"),
]
# Cancellation_Date is labelled 'after the outcome'. It is read ONLY to ask "had that other booking already been cancelled
# on the day we are scoring?", which is known on that day. It never describes the booking being scored.
TIME_SAFE_EXCEPTION = {"Cancellation_Date": "demand: compared with the scored booking's own booking date only"}

for name, group, sources, _ in FEATURES:
    for src in sources:
        assert label[src] == AT_BOOKING, f"LEAKAGE: feature '{name}' uses '{src}', labelled '{label[src]}'"
print(f"{len(FEATURES)} features, all built from columns labelled '{AT_BOOKING}' or from historical inventory.")
print(f"Documented exception: {TIME_SAFE_EXCEPTION}")

# --------------------------------------------------------------------------------------------------
banner("2. Build the features")
f = pd.DataFrame(index=bk.index)
for col in ["Lead_Time_Days", "Scheduled_Nights", "Rooms_Booked", "Room_Category", "Meal_Plan", "Deposit_Type", "Booking_Channel",
            "Hotel_ID", "Location_Type", "Adults", "Children", "Guest_Segment", "Membership_Tier", "membership_missing",
            "Special_Requests_Count", "special_requests_missing", "Prior_Completed_Stays", "Prior_Cancellations", "Discount_Pct",
            "Booked_Room_Rate_INR", "Booked_Value_INR", "Channel_Commission_Pct", "Acquisition_Cost_INR"]:
    f[col] = bk[col]

f["lead_band"] = pd.cut(bk["Lead_Time_Days"], [-1, 7, 14, 30, 60, 10**6], labels=["0-7", "8-14", "15-30", "31-60", "61+"]).astype(str)
f["party_size"] = bk["Adults"] + bk["Children"]
f["has_children"] = (bk["Children"] > 0).astype(int)
f["prior_bookings"] = bk["Prior_Completed_Stays"] + bk["Prior_Cancellations"]
f["prior_cancel_share"] = (bk["Prior_Cancellations"] / f["prior_bookings"].replace(0, np.nan)).fillna(0)
f["expected_margin_inr"] = bk["Booked_Value_INR"] * (1 - bk["Channel_Commission_Pct"] / 100) - bk["Acquisition_Cost_INR"]

arrival = bk["Scheduled_Arrival_Date"]
f["arrival_month"] = arrival.dt.month
f["arrival_dow"] = arrival.dt.dayofweek
f["arrival_is_weekend"] = (arrival.dt.dayofweek >= 5).astype(int)
f["season"] = arrival.dt.month.map({12: "Winter", 1: "Winter", 2: "Winter", 3: "Summer", 4: "Summer", 5: "Summer",
                                    6: "Monsoon", 7: "Monsoon", 8: "Monsoon", 9: "Monsoon", 10: "Post-monsoon", 11: "Post-monsoon"})

# --- demand pressure ------------------------------------------------------------------------------------
# For each booking i: add up the rooms of every OTHER booking j of the same hotel and room type that
#   (a) was made before i,   (b) covers i's arrival night,   (c) had not been cancelled on or before i's booking date.
# Only dates up to i's own booking date are used, so nothing from the future leaks in.
reserved = np.zeros(len(bk))
for _, g in bk.groupby(["Hotel_ID", "Room_Category"]):
    pos = bk.index.get_indexer(g.index)
    booked, arr = g["Booking_Date"].to_numpy(), g["Scheduled_Arrival_Date"].to_numpy()
    dep, canc, rooms = g["Scheduled_Departure_Date"].to_numpy(), g["Cancellation_Date"].to_numpy(), g["Rooms_Booked"].to_numpy()
    made_before = booked[None, :] < booked[:, None]
    covers_night = (arr[None, :] <= arr[:, None]) & (arr[:, None] < dep[None, :])
    still_active = np.isnat(canc)[None, :] | (canc[None, :] > booked[:, None])
    reserved[pos] = ((made_before & covers_night & still_active) * rooms[None, :]).sum(axis=1)

# the data starts on the first booking date, so early arrivals are missing the bookings made before that
history_complete_from = bk["Booking_Date"].min() + pd.Timedelta(days=int(bk["Lead_Time_Days"].max()))
complete = arrival >= history_complete_from

available = bk[["Hotel_ID", "Room_Category", "Scheduled_Arrival_Date"]].merge(
    inventory.rename(columns={"Stay_Date": "Scheduled_Arrival_Date"})[["Hotel_ID", "Room_Category", "Scheduled_Arrival_Date", "Available_Rooms"]],
    on=["Hotel_ID", "Room_Category", "Scheduled_Arrival_Date"], how="left")
assert len(available) == len(bk) and available["Available_Rooms"].notna().all(), "inventory join lost or duplicated rows"

f["rooms_reserved_at_booking"] = np.where(complete, reserved, np.nan)
f["available_rooms_arrival_night"] = available["Available_Rooms"].to_numpy()
f["demand_pressure"] = f["rooms_reserved_at_booking"] / f["available_rooms_arrival_night"]
print(f"Demand pressure is blank for the {int((~complete).sum()):,} bookings arriving before {history_complete_from.date()} "
      f"(bookings made before {bk['Booking_Date'].min().date()} are not in the data).")


def verify_demand_pressure(sample=200, seed=0):
    """Recompute demand pressure with a plain, independent pandas filter for random bookings and compare."""
    for i in np.random.default_rng(seed).choice(len(bk), sample, replace=False):
        r = bk.iloc[i]
        mask = ((bk["Hotel_ID"] == r["Hotel_ID"]) & (bk["Room_Category"] == r["Room_Category"])
                & (bk["Booking_Date"] < r["Booking_Date"])
                & (bk["Scheduled_Arrival_Date"] <= r["Scheduled_Arrival_Date"]) & (r["Scheduled_Arrival_Date"] < bk["Scheduled_Departure_Date"])
                & (bk["Cancellation_Date"].isna() | (bk["Cancellation_Date"] > r["Booking_Date"])))
        assert bk.loc[mask, "Rooms_Booked"].sum() == reserved[i], f"demand pressure mismatch at row {i}"


verify_demand_pressure()
print("Demand pressure re-checked on 200 random bookings with an independent calculation: OK")

assert set(f.columns) == {name for name, *_ in FEATURES}, "FEATURES list and the built columns differ"
after_outcome = set(label.index[label == POST_OUTCOME]) | {"outcome", "split", "known_on"}
assert not (set(f.columns) & after_outcome), f"after-the-outcome columns among the features: {set(f.columns) & after_outcome}"
f = f[[name for name, *_ in FEATURES]]

# --------------------------------------------------------------------------------------------------
banner("3. Sanity checks")
print("Missing values per feature (only those with any):")
missing = f.isna().sum()
print(missing[missing > 0].to_string() if (missing > 0).any() else "  none")
corr = bk["y_noncompleted"].corr(f["expected_margin_inr"])
print(f"\nCorrelation of non-completion with expected_margin_inr: {corr:+.3f} (net revenue would be about -0.47: that is the leak)")
print(f"Demand pressure: median {f['demand_pressure'].median():.2f}, 95th percentile {f['demand_pressure'].quantile(0.95):.2f}, "
      f"max {f['demand_pressure'].max():.2f}")

# --------------------------------------------------------------------------------------------------
banner("4. Save")
meta = bk[["Booking_ID", "Guest_ID", "Booking_Date", "Scheduled_Arrival_Date", "split", "train_part", "outcome",
           "y_cancelled", "y_noshow", "y_noncompleted"]]
table = pd.concat([meta, f], axis=1)
train, test = table[table["split"] == "train"], table[table["split"] == "test"]
train.to_csv(OUT / "features_train.csv", index=False)
test.to_csv(OUT / "features_test.csv", index=False)

kinds = {c: ("text" if c in CATEGORY_FEATURES else "number") for c in f.columns}
pd.DataFrame([(n, g, kinds[n], ", ".join(s), m) for n, g, s, m in FEATURES],
             columns=["feature", "group", "type", "source_columns", "meaning"]).to_csv(OUT / "feature_dictionary.csv", index=False)

print(f"features_train.csv : {len(train):,} rows ({(train['train_part'] == 'fit').sum():,} fit, {(train['train_part'] == 'valid').sum():,} valid, "
      f"{(train['train_part'] == 'gap').sum():,} gap)")
print(f"features_test.csv  : {len(test):,} rows ({int(test['y_cancelled'].sum()):,} cancelled, {int(test['y_noshow'].sum()):,} no-show)")
print(f"feature_dictionary.csv : {len(FEATURES)} features")
print(f"{(table['split'] == 'excluded').sum()} bookings are in neither file (stays that straddle the cutoff).")
print("\nNext: Member 2 trains on train_part == 'fit', tunes on 'valid', and scores features_test.csv once.")
