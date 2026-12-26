"""
Project StayWise: data analysis walkthrough (Group 15, Domain 15: Hospitality & Tourism)

Reproduces every number in the pre-submission paper from the three Domain 15 CSV files.
Keep the files in a folder called 'data' (next to this script or one level above it); it is found automatically.
Charts are saved in the 'figures' (or 'figure') folder next to 'data'. Then run:
    python Group15_Domain15_Analysis.py
Needs: pandas, numpy, matplotlib.  Results print to the screen.
"""

# ========================================================================================
# # Project StayWise: data analysis walkthrough
# Group 15 · Domain 15: Hospitality & Tourism (HorizonStay Hotels)
#
# This notebook reproduces every number in our pre-submission paper from the three CSV files we were given,
# and explains each result in plain language so the whole team can speak to it.
#
# Tip: run the cells in order from the top, or use Kernel > Restart & Run All. Later sections reuse numbers from earlier ones.
#
# How to run it. Keep the three files (Hospitality_Tourism.csv, Hospitality_Tourism_Room_Availability.csv,
# Hospitality_Tourism_Data_Dictionary.csv) in a folder called data. The notebook finds it automatically, whether data
# sits next to the notebook or one level above it (for example project/code/ for the notebook and project/data/ for the files).
# Charts are saved in the figures (or figure) folder next to data. Then Run all.
# If your folders have other names, set DATA_DIR by hand in the first code cell.
# It needs only pandas, numpy and matplotlib.
#
# How each section is laid out
# - The paper says: the sentence or number from our document.
# - What the code does: one line on the method.
# - How to read it: what to tell the team.
#
# Suggested 25-minute walkthrough: sections 2-3 (what we may use and what is messy), 6-8 (the cancellation story),
# 9 (the money), 10-11 (occupancy and guests), then 13 (the paper-vs-data check). Sections 14-19 are the extra checks we added
# after the instructor's feedback: leakage, guest history, negative net revenue, test-set size and pilot size.
#
# Everything here uses only the data provided for Domain 15. No model is trained yet: the instructor said no implementation is needed for the proposal.
# ========================================================================================

# ========================================================================================
# ## 1. Setup and load the three files
#
# The paper says: we examined 17,661 reservations from 6,216 guests, plus 13,158 daily room-inventory records.
#
# What the code does: loads the three files. R is a small dictionary where we collect every number we compute,
# so sections 13 and 19 can compare them with the paper.
#
# How to read it:
# - Hospitality_Tourism.csv is the main table: one row per booking, 54 columns.
# - Hospitality_Tourism_Room_Availability.csv has room counts per hotel, day and room type (capacity).
# - Hospitality_Tourism_Data_Dictionary.csv explains each column and when it becomes known.
# ========================================================================================
print("\n" + "=" * 88 + "\n1. Setup and load the three files\n" + "=" * 88)

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from IPython.display import display
except ImportError:            # plain Python script
    display = print

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 140)
plt.rcParams.update({"figure.figsize": (7.5, 3.6), "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10})
BLUE, GREY = "#2F6EBA", "#9AA5B1"

# --- find the data folder automatically -------------------------------------------------------
# Works for:  project/data + project/code/this_file   (data one level up)
#             project/data + project/this_file         (data next to the file)
# If your folders are named differently, set it by hand, e.g.  DATA_DIR = Path("../my_data_folder")
try:
    HERE = Path(__file__).resolve().parent      # running as a .py script
except NameError:
    HERE = Path.cwd()                           # running inside Jupyter

CSV = "Hospitality_Tourism.csv"
search = [HERE / "data", HERE.parent / "data", HERE.parent.parent / "data", HERE, HERE.parent]
DATA_DIR = next((d for d in search if (d / CSV).exists()), None)
if DATA_DIR is None:
    raise FileNotFoundError(
        f"Could not find {CSV}. Looked in:\n  " + "\n  ".join(str(d) for d in search)
        + "\nPut the three Domain 15 CSV files in a 'data' folder, or set DATA_DIR by hand above.")

# --- charts go to a 'figures' (or 'figure') folder next to the data folder ------------------------
BASE = DATA_DIR.parent if DATA_DIR.name == "data" else DATA_DIR
FIG_DIR = next((BASE / n for n in ("figures", "figure") if (BASE / n).exists()), BASE / "figures")
FIG_DIR.mkdir(exist_ok=True)
print("Reading data from: .../" + DATA_DIR.resolve().parent.name + "/" + DATA_DIR.name)      # short form: no personal folders in the output
print("Saving charts to : .../" + FIG_DIR.resolve().parent.name + "/" + FIG_DIR.name)

bookings = pd.read_csv(DATA_DIR / "Hospitality_Tourism.csv", low_memory=False)
inventory = pd.read_csv(DATA_DIR / "Hospitality_Tourism_Room_Availability.csv")
dictionary = pd.read_csv(DATA_DIR / "Hospitality_Tourism_Data_Dictionary.csv")

R = {}   # every number we compute is stored here, then checked against the paper in sections 13 and 19
R["bookings"] = len(bookings)
R["inventory_rows"] = len(inventory)

print(f"bookings  : {bookings.shape[0]:,} rows x {bookings.shape[1]} columns")
print(f"inventory : {inventory.shape[0]:,} rows x {inventory.shape[1]} columns")
print(f"dictionary: {dictionary.shape[0]} rows")
display(bookings.head(3).T)

# ========================================================================================
# ## 2. The data dictionary and the leakage map
#
# The paper says: "12 columns are known only after a stay ends ... so predictions use booking-time fields only."
#
# What the code does: reads the dictionary's Information_Availability column and counts how many columns
# fall into each group.
#
# How to read it:
# - Known at booking: safe to use when we predict whether a booking will complete.
# - Known only after the stay (12 columns): these reveal the answer. For example Actual_Nights is zero for a
#   cancelled booking, so a model using it would look brilliant and be useless. This is data leakage.
# - Administrative / legacy: codes with no business meaning, to be ignored.
# - Notice that the "after the stay" list includes Booking_Status itself: that is the outcome we want to predict, so it is the target, never an input.
#
# This is the single most important rule in the project, and the instructor's hint about "when information becomes available".
# ========================================================================================
print("\n" + "=" * 88 + "\n2. The data dictionary and the leakage map\n" + "=" * 88)

avail = dictionary[dictionary["Dataset"] == "Hospitality_Tourism.csv"]
POST = "After cancellation, arrival, stay, or settlement"
ADMIN = "Extraction / administration"

print(avail["Information_Availability"].value_counts().to_string())

post_cols = avail.loc[avail["Information_Availability"] == POST, "Column"].tolist()
admin_cols = avail.loc[avail["Information_Availability"] == ADMIN, "Column"].tolist()
R["post_outcome_cols"] = len(post_cols)

print("\nKnown only AFTER the outcome (never use to predict at booking time):")
print(post_cols)
print("\nAdministrative / legacy columns (ignore):")
print(admin_cols)

# ========================================================================================
# ## 3. Data-quality audit
#
# The paper says (Section 2): membership is 67% blank, text has stray spaces, some columns are duplicated, constant or legacy
# codes; 4,154 bookings show negative net revenue; about 35% of completed stays have no satisfaction score.
# The instructor also warned that the data has intentionally redundant columns.
#
# What the code does: runs each check once and prints the evidence.
#
# How to read it:
# - No duplicate rows or repeated booking IDs: good, each row is a real, separate booking.
# - Stray spaces such as 'ota ' would make one channel look like two. We fix this in section 4.
# - Blank membership (67%) may simply mean "no membership", but the data also has explicit none labels, so we must
#   confirm what blank means before we decide.
# - Duplicate columns (Lead_Time_Days = Advance_Booking_Days) carry no new information.
# - Our two formula checks pass on every row: booked rate = listed rate x (1 - discount), and net revenue = realized + fees
#   - commission - acquisition cost. This tells us we understand how the money columns are built.
# - Negative net revenue looks odd, but the breakdown by booking status explains it: every one of the 4,154 is a cancelled or no-show booking that earned nothing yet still carried a small acquisition cost. The negative sign is expected, not an error.
# ========================================================================================
print("\n" + "=" * 88 + "\n3. Data-quality audit\n" + "=" * 88)

R["dup_rows"] = int(bookings.duplicated().sum())
R["dup_ids"] = int(bookings["Booking_ID"].duplicated().sum())
print(f"duplicate rows: {R['dup_rows']} | repeated Booking_IDs: {R['dup_ids']}")

# stray spaces in text labels
for col in ["Booking_Channel", "Membership_Tier"]:
    s = bookings[col].dropna()
    padded = int((s != s.str.strip()).sum())
    R[f"padded_{col}"] = padded
    print(f"{col}: {padded} values with stray spaces -> {sorted(s[s != s.str.strip()].unique())[:6]}")

# blanks
missing = (bookings.isna().mean() * 100).round(1).sort_values(ascending=False)
print("\nColumns with blanks (% of rows):")
display(missing[missing > 0].to_frame("% blank"))
R["membership_blank_pct"] = bookings["Membership_Tier"].isna().mean() * 100

# constant and duplicated information
constant = [c for c in bookings.columns if bookings[c].nunique(dropna=True) <= 1]
lead_same = bool((bookings["Lead_Time_Days"] == bookings["Advance_Booking_Days"]).all())
hours_same = bool(((bookings["Scheduled_Stay_Hours"] - bookings["Scheduled_Nights"] * 24).abs() < 1e-6).all())
print("\nConstant / empty columns:", constant)
print("Lead_Time_Days == Advance_Booking_Days on every row:", lead_same)
print("Scheduled_Stay_Hours == Scheduled_Nights x 24 on every row:", hours_same)

# do we understand how the money columns are built?
booked_ok = (((bookings["Listed_Room_Rate_INR"] * (1 - bookings["Discount_Pct"] / 100))
              - bookings["Booked_Room_Rate_INR"]).abs() < 1).mean()
net_calc = (bookings["Realized_Room_Revenue_INR"] + bookings["Cancellation_NoShow_Fee_INR"]
            - bookings["Channel_Commission_INR"] - bookings["Acquisition_Cost_INR"])
net_ok = ((net_calc - bookings["Net_Revenue_After_Channel_Costs_INR"]).abs() < 1).mean()
print(f"\nBooked = Listed x (1 - Discount) holds on {booked_ok:.1%} of rows")
print(f"Net = Realized + Fee - Commission - Acquisition holds on {net_ok:.1%} of rows")

# negative net revenue
neg = bookings["Net_Revenue_After_Channel_Costs_INR"] < 0
R["negative_net"] = int(neg.sum())
print(f"\nBookings with negative net revenue: {R['negative_net']:,}")
print(bookings.loc[neg, "Booking_Status"].value_counts().to_string())

# survey coverage among completed stays
done = bookings[bookings["Booking_Status"] == "Completed"]
R["survey_response_pct"] = done["Guest_Satisfaction_Score"].notna().mean() * 100
print(f"\nCompleted stays with a satisfaction score: {R['survey_response_pct']:.1f}% "
      f"(so {100 - R['survey_response_pct']:.1f}% have none)")

# ========================================================================================
# ## 4. Clean the data
#
# What the code does: fixes the stray spaces in channel and membership labels, shows blank guest segment as
# Unknown, and creates the helper columns we use below: non_completed (cancelled or no-show), cancelled, and
# simple bands for lead time and discount.
#
# How to read it: after this step there are exactly four channels (OTA, Direct, Corporate, Travel Agent), so numbers
# by channel add up properly. We keep a separate cleaned table df and never overwrite the original bookings.
# ========================================================================================
print("\n" + "=" * 88 + "\n4. Clean the data\n" + "=" * 88)

df = bookings.copy()

channel_map = {"ota": "OTA", "direct": "Direct", "corporate": "Corporate", "travel agent": "Travel Agent"}
df["Booking_Channel"] = df["Booking_Channel"].str.strip().str.lower().map(channel_map)
df["Membership_Tier"] = (df["Membership_Tier"].str.strip().str.lower()
                         .map({"silver": "Silver", "gold": "Gold", "none": "None"}).fillna("Blank"))
df["Guest_Segment"] = df["Guest_Segment"].fillna("Unknown")

df["non_completed"] = (df["Booking_Status"] != "Completed").astype(int)   # cancelled + no-show
df["cancelled"] = (df["Booking_Status"] == "Cancelled").astype(int)
df["lead_bucket"] = pd.cut(df["Lead_Time_Days"], [-1, 7, 14, 30, 60, 10**6],
                           labels=["0-7", "8-14", "15-30", "31-60", "61+"])
df["discount_bucket"] = pd.cut(df["Discount_Pct"], [-1, 0, 10, 15, 100],
                               labels=["0%", "1-10%", "11-15%", "16%+"])

assert df["Booking_Channel"].notna().all(), "unexpected channel label"
print(df["Booking_Channel"].value_counts().to_string())

# ========================================================================================
# ## 5. The business at a glance
#
# The paper says: HorizonStay runs six hotels in India (two business, two leisure, two mixed; 22 rooms each) ...
# 17,661 reservations (2024-2025) from 6,216 guests.
#
# What the code does: summarises hotels, room counts, guests and date ranges.
#
# How to read it: the six hotels are small and similar in size, so differences between them are not just about size.
# Bookings were made from mid-2023, and stays run from January 2024 to December 2025.
# ========================================================================================
print("\n" + "=" * 88 + "\n5. The business at a glance\n" + "=" * 88)

hotels = df.groupby("Hotel_ID")["Location_Type"].first()
first_day = inventory["Stay_Date"].min()
rooms = inventory[inventory["Stay_Date"] == first_day].groupby("Hotel_ID")["Physical_Rooms"].sum()
overview = pd.DataFrame({"location_type": hotels, "rooms": rooms, "bookings": df.groupby("Hotel_ID").size()})
display(overview)

R["hotels"] = df["Hotel_ID"].nunique()
R["rooms_min"], R["rooms_max"] = int(rooms.min()), int(rooms.max())
R["guests"] = df["Guest_ID"].nunique()
print(f"\nHotels: {R['hotels']} | rooms per hotel: {R['rooms_min']}-{R['rooms_max']} | unique guests: {R['guests']:,}")
print(f"Bookings made : {df['Booking_Date'].min()} to {df['Booking_Date'].max()}")
print(f"Arrivals      : {df['Scheduled_Arrival_Date'].min()} to {df['Scheduled_Arrival_Date'].max()}")
print(f"Data snapshot : {df['Snapshot_Date'].unique()[0]}")

# ========================================================================================
# ## 6. How many bookings never complete?
#
# The paper says: 27.1% of bookings never complete (23.7% cancelled, 3.4% no-show).
#
# What the code does: counts each booking outcome. We call cancelled + no-show non-completion: the booking
# was made but the stay never happened.
#
# How to read it: more than one booking in four falls through. A cancelled room that is not resold, and a no-show that
# blocks a room, are both lost revenue. This is our primary objective: predict, at booking time, which bookings are at risk.
# ========================================================================================
print("\n" + "=" * 88 + "\n6. How many bookings never complete?\n" + "=" * 88)

status = df["Booking_Status"].value_counts()
display(pd.DataFrame({"bookings": status, "share_%": (status / len(df) * 100).round(1)}))

R["noncomp_pct"] = df["non_completed"].mean() * 100
R["cancelled_pct"] = df["cancelled"].mean() * 100
R["noshow_pct"] = (df["Booking_Status"] == "No-show").mean() * 100
print(f"Non-completion: {R['noncomp_pct']:.1f}% (cancelled {R['cancelled_pct']:.1f}% + no-show {R['noshow_pct']:.1f}%)")

fig, ax = plt.subplots(figsize=(5.5, 3.2))
order = ["Completed", "Cancelled", "No-show"]
vals = [status[k] / len(df) * 100 for k in order]
ax.bar(order, vals, color=[GREY, BLUE, BLUE])
for i, v in enumerate(vals):
    ax.text(i, v + 1, f"{v:.1f}%", ha="center")
ax.set_ylabel("% of bookings")
ax.set_title("What happens to a booking")
plt.tight_layout(); plt.savefig(FIG_DIR / "01_outcomes.png", dpi=150); plt.close()

# ========================================================================================
# ## 7. When do cancellations arrive?
#
# The paper says: a third of cancellations come within 7 days of arrival, leaving little time to resell the room.
#
# What the code does: for each cancelled booking, counts the days between the cancellation date and the arrival date.
#
# How to read it: the later a cancellation arrives, the harder it is to resell the room. So a model that flags
# risky bookings early is worth more than one that only confirms a cancellation after the fact.
# ========================================================================================
print("\n" + "=" * 88 + "\n7. When do cancellations arrive?\n" + "=" * 88)

canc = df[df["Booking_Status"] == "Cancelled"].copy()
canc["days_before_arrival"] = (pd.to_datetime(canc["Scheduled_Arrival_Date"])
                               - pd.to_datetime(canc["Cancellation_Date"])).dt.days

R["canc_within7_pct"] = (canc["days_before_arrival"] <= 7).mean() * 100
R["canc_median_days"] = float(canc["days_before_arrival"].median())
print(f"Cancelled bookings: {len(canc):,}")
print(f"Cancelled within 7 days of arrival: {R['canc_within7_pct']:.1f}%")
print(f"Median cancellation time: {R['canc_median_days']:.0f} days before arrival")

fig, ax = plt.subplots()
ax.hist(canc["days_before_arrival"].clip(upper=90), bins=range(0, 92, 2), color=BLUE)
ax.axvline(7, color="black", ls="--", lw=1)
ax.text(8, ax.get_ylim()[1] * 0.9, "7 days", fontsize=9)
ax.set_xlabel("Days between cancellation and arrival (90 = 90 or more)")
ax.set_ylabel("Cancelled bookings")
ax.set_title("Cancellations often arrive with little time to resell")
plt.tight_layout(); plt.savefig(FIG_DIR / "02_cancellation_timing.png", dpi=150); plt.close()

# ========================================================================================
# ## 8. Who is most likely not to complete?
#
# The paper says: non-completion is 35% for OTA vs 20-22% for other channels, 44% for lead times over 60 days vs about
# 20% within 14 days, and 33% without a deposit vs 14% for non-refundable bookings. Cancellations stay near 24% at every
# discount level.
#
# What the code does: for each factor, groups the bookings and shows the share that did not complete.
#
# How to read it:
# - Channel: OTA bookings fall through far more often than the other channels.
# - Lead time: the further ahead someone books, the more likely they are to drop out.
# - Deposit: a deposit (especially non-refundable) strongly protects the booking.
# - Discount: the rate is flat across discount levels, so discounting does not obviously explain cancellations.
#
# These are raw rates, not proof of cause: channel, lead time and deposit may all overlap. That is why we need a model
# later to separate them.
# ========================================================================================
print("\n" + "=" * 88 + "\n8. Who is most likely not to complete?\n" + "=" * 88)

def risk_table(col):
    t = df.groupby(col, observed=True).agg(bookings=("non_completed", "size"),
                                           non_completed=("non_completed", "sum"),
                                           cancelled=("cancelled", "sum"))
    t["non_completion_%"] = (t["non_completed"] / t["bookings"] * 100).round(1)
    t["cancelled_%"] = (t["cancelled"] / t["bookings"] * 100).round(1)
    return t

by_channel = risk_table("Booking_Channel").loc[["OTA", "Direct", "Corporate", "Travel Agent"]]
by_lead = risk_table("lead_bucket")
by_deposit = risk_table("Deposit_Type").loc[["No Deposit", "Refundable", "Non-refundable"]]
by_discount = risk_table("discount_bucket")

for name, t in [("By channel", by_channel), ("By lead time (days)", by_lead),
                ("By deposit type", by_deposit), ("By discount given", by_discount)]:
    print(name)
    display(t)

R["ota_noncomp"] = by_channel.loc["OTA", "non_completion_%"]
R["other_noncomp_min"] = by_channel.drop("OTA")["non_completion_%"].min()
R["other_noncomp_max"] = by_channel.drop("OTA")["non_completion_%"].max()
R["lead61_noncomp"] = by_lead.loc["61+", "non_completion_%"]
R["lead_le14_noncomp"] = df.loc[df["Lead_Time_Days"] <= 14, "non_completed"].mean() * 100
R["nodeposit_noncomp"] = by_deposit.loc["No Deposit", "non_completion_%"]
R["nonrefund_noncomp"] = by_deposit.loc["Non-refundable", "non_completion_%"]
R["discount_cancel_min"] = by_discount["cancelled_%"].min()
R["discount_cancel_max"] = by_discount["cancelled_%"].max()

fig, axes = plt.subplots(2, 2, figsize=(9, 6))
for ax, (t, title) in zip(axes.ravel(), [(by_channel, "Booking channel"), (by_lead, "Lead time (days)"),
                                         (by_deposit, "Deposit type"), (by_discount, "Discount given")]):
    vals = t["non_completion_%"]
    spread = vals.max() - vals.min()                      # highlight only when the differences are real
    colors = [BLUE if (spread > 5 and v == vals.max()) else GREY for v in vals]
    ax.bar([str(i) for i in t.index], vals, color=colors)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.8, f"{v:.0f}%", ha="center", fontsize=9)
    ax.set_title(title, fontsize=10)
    ax.set_ylim(0, 55)
    ax.set_ylabel("% not completed")
plt.suptitle("Share of bookings that never complete, by factor", y=1.0)
plt.tight_layout(); plt.savefig(FIG_DIR / "03_risk_factors.png", dpi=150); plt.close()

# ========================================================================================
# ## 9. Where does the money go?
#
# The paper says: ₹305M was booked but only ₹218.7M realized (₹9.6M recovered through fees). OTA brings 45% of bookings
# at 18% commission: ₹9.8k net per booking vs ₹13.8k for Direct. And in Section 5: about ₹86M went unrealized; recovering
# even 5% (₹4.3M) far exceeds the project's cash cost.
#
# What the code does: adds up booked value, realized revenue, fees, commission and net revenue, overall and by channel.
#
# How to read it:
# - Booked is what guests reserved. Realized is what the hotels actually earned from stays. The gap is the
#   revenue lost to cancellations and no-shows. Fees recover only a small part of it.
# - Net revenue is after commission and acquisition cost. It is not profit (the data has no operating costs).
# - OTA brings the most bookings but the least net money per booking: high volume, high commission, high cancellations.
# - The 5% figure is an illustration of scale, not a forecast.
# ========================================================================================
print("\n" + "=" * 88 + "\n9. Where does the money go?\n" + "=" * 88)

money_cols = ["Booked_Value_INR", "Realized_Room_Revenue_INR", "Cancellation_NoShow_Fee_INR",
              "Channel_Commission_INR", "Acquisition_Cost_INR", "Net_Revenue_After_Channel_Costs_INR"]
tot = df[money_cols].sum()
display((tot / 1e6).round(1).to_frame("INR million"))

R["booked_m"] = tot["Booked_Value_INR"] / 1e6
R["realized_m"] = tot["Realized_Room_Revenue_INR"] / 1e6
R["fees_m"] = tot["Cancellation_NoShow_Fee_INR"] / 1e6
R["net_m"] = tot["Net_Revenue_After_Channel_Costs_INR"] / 1e6
R["gap_m"] = R["booked_m"] - R["realized_m"]
R["five_pct_m"] = R["gap_m"] * 0.05
print(f"Booked but never realized: INR {R['gap_m']:.1f}M; fees recovered INR {R['fees_m']:.1f}M; "
      f"5% of the gap = INR {R['five_pct_m']:.1f}M")

by_ch = df.groupby("Booking_Channel").agg(
    bookings=("Booking_ID", "size"),
    booked=("Booked_Value_INR", "sum"),
    realized=("Realized_Room_Revenue_INR", "sum"),
    net=("Net_Revenue_After_Channel_Costs_INR", "sum"),
    commission_pct=("Channel_Commission_Pct", "mean"),
).loc[["OTA", "Direct", "Corporate", "Travel Agent"]]
by_ch["share_of_bookings_%"] = (by_ch["bookings"] / by_ch["bookings"].sum() * 100).round(1)
by_ch["net_per_booking"] = (by_ch["net"] / by_ch["bookings"]).round(0)
display(by_ch.round(1))

R["ota_share_pct"] = by_ch.loc["OTA", "share_of_bookings_%"]
R["ota_commission_pct"] = by_ch.loc["OTA", "commission_pct"]
R["ota_net_per_booking_k"] = by_ch.loc["OTA", "net_per_booking"] / 1000
R["direct_net_per_booking_k"] = by_ch.loc["Direct", "net_per_booking"] / 1000

fig, ax = plt.subplots(figsize=(8, 3.6))
x = np.arange(len(by_ch)); w = 0.27
ax.bar(x - w, by_ch["booked"] / 1e6, w, label="Booked", color=GREY)
ax.bar(x, by_ch["realized"] / 1e6, w, label="Realized", color=BLUE)
ax.bar(x + w, by_ch["net"] / 1e6, w, label="Net after channel costs", color="#1F3864")
ax.set_xticks(x); ax.set_xticklabels(by_ch.index)
ax.set_ylabel("INR million"); ax.set_title("Booked vs realized vs net revenue by channel"); ax.legend(frameon=False)
plt.tight_layout(); plt.savefig(FIG_DIR / "04_revenue_by_channel.png", dpi=150); plt.close()

# ========================================================================================
# ## 10. Occupancy
#
# The paper says: room occupancy is about 40%.
#
# What the code does: occupancy = occupied room-nights divided by available room-nights. Occupied nights come from
# the bookings file, available nights from the inventory file. This is the one place where we use the second file.
#
# How to read it: roughly four rooms in ten are filled on an average night. That is why every cancelled booking matters:
# there is spare capacity to sell, but only if the hotel knows early that a room is coming back.
# ========================================================================================
print("\n" + "=" * 88 + "\n10. Occupancy\n" + "=" * 88)

occupied = df["Occupied_Room_Nights"].sum()
available = inventory["Available_Rooms"].sum()
R["occupancy_pct"] = occupied / available * 100
print(f"Occupied room-nights : {occupied:,.0f}")
print(f"Available room-nights: {available:,.0f}")
print(f"Occupancy            : {R['occupancy_pct']:.1f}%")

by_hotel = pd.DataFrame({"occupied_room_nights": df.groupby("Hotel_ID")["Occupied_Room_Nights"].sum(),
                         "available_room_nights": inventory.groupby("Hotel_ID")["Available_Rooms"].sum()})
by_hotel["occupancy_%"] = (by_hotel["occupied_room_nights"] / by_hotel["available_room_nights"] * 100).round(1)
display(by_hotel)

fig, ax = plt.subplots(figsize=(6, 3.2))
ax.bar(by_hotel.index, by_hotel["occupancy_%"], color=GREY)
for i, v in enumerate(by_hotel["occupancy_%"]):
    ax.text(i, v + 0.8, f"{v:.0f}%", ha="center")
ax.set_ylabel("Occupancy %"); ax.set_title("Occupancy by hotel"); ax.set_ylim(0, 60)
plt.tight_layout(); plt.savefig(FIG_DIR / "05_occupancy.png", dpi=150); plt.close()

# ========================================================================================
# ## 11. Guests, retention and satisfaction
#
# The paper says: 62.5% of guests book more than once; satisfaction varies by hotel (7.7 at H04 vs 8.3 at H03), but
# only 65% of completed stays leave a score. And: repeat behaviour is cut off at the 1 Jan 2026 snapshot.
#
# What the code does: counts bookings per guest, averages satisfaction by hotel (completed stays only, because only
# they can leave a score), and shows the snapshot date.
#
# How to read it:
# - Most guests come back, so retention can be studied (our stretch objective).
# - H04 has the lowest satisfaction, so something about that hotel is worth investigating.
# - A third of completed stays have no score, so satisfaction may be biased towards guests who bothered to answer.
# - Guests who booked near the end of the data have had little time to come back. A guest who has not returned yet
#   is not the same as a guest who never will.
# ========================================================================================
print("\n" + "=" * 88 + "\n11. Guests, retention and satisfaction\n" + "=" * 88)

per_guest = df.groupby("Guest_ID").size()
R["repeat_pct"] = (per_guest >= 2).mean() * 100
print(f"Guests: {len(per_guest):,} | with 2+ bookings: {R['repeat_pct']:.1f}%")
display(per_guest.clip(upper=6).value_counts().sort_index().to_frame("guests").rename_axis("bookings (6 = 6 or more)"))

comp = df[df["Booking_Status"] == "Completed"]
sat = comp.groupby("Hotel_ID")["Guest_Satisfaction_Score"].mean()      # keep full precision for the checks
display(sat.round(2).to_frame("avg satisfaction"))
R["sat_h04"], R["sat_h03"] = sat["H04"], sat["H03"]

print(f"\nLatest arrival in the data: {df['Scheduled_Arrival_Date'].max()} | snapshot date: {df['Snapshot_Date'].unique()[0]}")

fig, ax = plt.subplots(figsize=(6, 3.2))
colors = [BLUE if h == sat.idxmin() else GREY for h in sat.index]
ax.bar(sat.index, sat.values, color=colors)
for i, v in enumerate(sat.values):
    ax.text(i, v + 0.05, f"{v:.1f}", ha="center")
ax.set_ylim(6, 9); ax.set_ylabel("Average satisfaction score"); ax.set_title("Satisfaction by hotel (completed stays)")
plt.tight_layout(); plt.savefig(FIG_DIR / "06_satisfaction.png", dpi=150); plt.close()

# ========================================================================================
# ## 12. The costs section
#
# The paper says (Section 5): 192 h (4 members x 6 h/week x 8 weeks) + 10% buffer, about 211 h; about ₹84,000 if valued
# at an assumed ₹400/hour; all software, compute and data cost ₹0.
#
# What the code does: the simple arithmetic behind that table.
#
# How to read it: the hours per week and the hourly rate are planning assumptions, not facts from the data, and the
# paper says so. The only real cash cost is zero, because everything is open source and the data is provided.
# ========================================================================================
print("\n" + "=" * 88 + "\n12. The costs section\n" + "=" * 88)

members, hours_per_week, weeks = 4, 6, 8
effort = members * hours_per_week * weeks      # 192
buffered = effort * 1.10                       # about 211
rate = 400                                     # assumed INR per hour
R["effort_h"], R["buffered_h"], R["effort_value_k"] = effort, round(buffered), buffered * rate / 1000
print(f"Effort: {effort} h; with 10% buffer: {buffered:.0f} h; valued at INR {rate}/h: INR {buffered * rate:,.0f}")

# ========================================================================================
# ## 13. Does the paper match the data?
#
# What the code does: compares each claim in our paper with the number computed above and marks it OK or CHECK.
#
# How to read it: if everything says OK, the paper is a faithful summary of the data and every team member can
# point to the cell that produced each number. If something says CHECK, fix the paper or the code before submitting.
# ========================================================================================
print("\n" + "=" * 88 + "\n13. Does the paper match the data?\n" + "=" * 88)

# (label, value in the paper, key in R, tolerance, unit, section that computes it)
CLAIMS = [
    ("Reservations analysed", 17661, "bookings", 0, "", 1),
    ("Room-inventory rows", 13158, "inventory_rows", 0, "", 1),
    ("Columns known only after the outcome", 12, "post_outcome_cols", 0, "", 2),
    ("Membership blank", 67, "membership_blank_pct", 1, "%", 3),
    ("Bookings with negative net revenue", 4154, "negative_net", 0, "", 3),
    ("Completed stays with a score", 65, "survey_response_pct", 1, "%", 3),
    ("Hotels", 6, "hotels", 0, "", 5),
    ("Rooms per hotel", 22, "rooms_max", 0, "", 5),
    ("Unique guests", 6216, "guests", 0, "", 5),
    ("Non-completion rate", 27.1, "noncomp_pct", 0.1, "%", 6),
    ("Cancelled", 23.7, "cancelled_pct", 0.1, "%", 6),
    ("No-show", 3.4, "noshow_pct", 0.1, "%", 6),
    ("Cancellations within 7 days of arrival", 33, "canc_within7_pct", 1, "%", 7),
    ("Median cancellation, days before arrival", 13, "canc_median_days", 0.5, "", 7),
    ("OTA non-completion", 35, "ota_noncomp", 0.5, "%", 8),
    ("Lead time over 60 days", 44, "lead61_noncomp", 0.5, "%", 8),
    ("Lead time within 14 days", 20, "lead_le14_noncomp", 1, "%", 8),
    ("No deposit", 33, "nodeposit_noncomp", 1, "%", 8),
    ("Non-refundable deposit", 14, "nonrefund_noncomp", 1, "%", 8),
    ("Booked value (INR M)", 305, "booked_m", 0.5, "", 9),
    ("Realized revenue (INR M)", 218.7, "realized_m", 0.1, "", 9),
    ("Fees recovered (INR M)", 9.6, "fees_m", 0.1, "", 9),
    ("Net revenue (INR M)", 204, "net_m", 0.5, "", 9),
    ("Booked but unrealized (INR M)", 86, "gap_m", 0.5, "", 9),
    ("5% of the gap (INR M)", 4.3, "five_pct_m", 0.1, "", 9),
    ("OTA share of bookings", 45, "ota_share_pct", 1, "%", 9),
    ("OTA commission", 18, "ota_commission_pct", 0.5, "%", 9),
    ("OTA net per booking (INR k)", 9.8, "ota_net_per_booking_k", 0.1, "", 9),
    ("Direct net per booking (INR k)", 13.8, "direct_net_per_booking_k", 0.1, "", 9),
    ("Occupancy", 40, "occupancy_pct", 1, "%", 10),
    ("Guests who book more than once", 62.5, "repeat_pct", 0.1, "%", 11),
    ("Satisfaction at H04", 7.7, "sat_h04", 0.05, "", 11),
    ("Satisfaction at H03", 8.3, "sat_h03", 0.05, "", 11),
    ("Effort (hours)", 192, "effort_h", 0, "", 12),
    ("Effort with buffer (hours)", 211, "buffered_h", 0.5, "", 12),
    ("Effort value (INR thousand)", 84, "effort_value_k", 0.5, "", 12),
]
# claims about a range of values: (label, paper text, lowest allowed, highest allowed, key of low, key of high, section)
RANGES = [
    ("Other channels non-completion", "20-22%", 19.5, 22.5, "other_noncomp_min", "other_noncomp_max", 8),
    ("Cancellation rate at every discount level", "near 24%", 22.5, 25.5, "discount_cancel_min", "discount_cancel_max", 8),
]

rows, not_run = [], set()
for label, paper, key, tol, unit, section in CLAIMS:
    if key not in R:
        not_run.add(section)
        rows.append((label, f"{paper:,}{unit}", "not computed yet", f"RUN SECTION {section}"))
        continue
    got = R[key]
    rows.append((label, f"{paper:,}{unit}", f"{got:,.1f}{unit}", "OK" if abs(got - paper) <= tol else "CHECK"))
for label, text, lo, hi, k_lo, k_hi, section in RANGES:
    if k_lo not in R or k_hi not in R:
        not_run.add(section)
        rows.append((label, text, "not computed yet", f"RUN SECTION {section}"))
        continue
    rows.append((label, text, f"{R[k_lo]:.1f}-{R[k_hi]:.1f}%", "OK" if (R[k_lo] >= lo and R[k_hi] <= hi) else "CHECK"))

check = pd.DataFrame(rows, columns=["Paper says", "Paper value", "Computed from data", "Match?"])
display(check)

n_ok = int((check["Match?"] == "OK").sum())
print(f"\n{n_ok} of {len(check)} claims in the paper match the data.")
if not_run:
    print("Some numbers are missing because these sections were not run yet (or showed an error): "
          + ", ".join(str(n) for n in sorted(not_run))
          + ".\nScroll up and run those cells, or use Kernel > Restart & Run All, then run this cell again.")

# ========================================================================================
# ## 14. Which columns are safe to use at booking time?
#
# The instructor asked: is there data leakage, i.e. do any planned features only become known after the outcome?
#
# The paper says: the outcome model uses booking-time fields only; 12 columns are known only after a stay ends.
#
# What the code does: (1) looks up the data dictionary label of every column we plan to use, (2) shows why net revenue
# must stay out, by testing how much of the outcome it gives away, and (3) builds the safe alternative, an
# *expected margin* that uses only the booked value, the commission rate and the acquisition cost.
#
# How to read it:
# - If any planned column is labelled "After cancellation, arrival, stay, or settlement" it would leak. The audit should show none.
# - Net revenue is a leak: it is negative only for cancelled and no-show bookings, so the rule "net revenue below 0" finds most
#   non-completions with no false alarms. A model would learn that rule and look brilliant in testing, then fail in real life.
# - The expected margin is built from three at-booking columns and is almost unrelated to the outcome, which is what a safe feature looks like.
# - The other planned features (season, day of week, demand pressure, lead-time bands) are built only from these columns and from the
#   room-inventory file, so they inherit the same safety. Revenue measures such as occupancy and ADR stay in the revenue analysis, not in the outcome model.
# ========================================================================================
print("\n" + "=" * 88 + "\n14. Which columns are safe to use at booking time?\n" + "=" * 88)

# columns we plan to use as model inputs (booking-time fields only)
PLANNED = {
    "Booking": ["Lead_Time_Days", "Scheduled_Nights", "Rooms_Booked", "Adults", "Children", "Room_Category",
                "Meal_Plan", "Discount_Pct", "Deposit_Type", "Booking_Channel"],
    "Guest": ["Guest_Segment", "Membership_Tier", "Prior_Completed_Stays", "Prior_Cancellations", "Special_Requests_Count"],
    "Price and cost": ["Booked_Value_INR", "Channel_Commission_Pct", "Acquisition_Cost_INR"],
    "Calendar and place": ["Booking_Date", "Scheduled_Arrival_Date", "Hotel_ID"],
}
label_of = avail.set_index("Column")["Information_Availability"]
AT_BOOKING = "At booking / recorded booking attribute"

audit = pd.DataFrame([(group, col, label_of[col]) for group, cols in PLANNED.items() for col in cols],
                     columns=["Feature group", "Column", "Dictionary label"])
audit["Safe at booking?"] = np.where(audit["Dictionary label"] == AT_BOOKING, "yes", "NO")
display(audit.groupby("Feature group")["Safe at booking?"].value_counts().unstack(fill_value=0))

R["planned_features"] = len(audit)
R["planned_unsafe"] = int((audit["Safe at booking?"] == "NO").sum())
print(f"\n{R['planned_features']} planned columns checked; {R['planned_unsafe']} are known only after the outcome.")
if R["planned_unsafe"]:
    display(audit[audit["Safe at booking?"] == "NO"])

# --- why net revenue must stay out ---------------------------------------------------------------
net = df["Net_Revenue_After_Channel_Costs_INR"]
rule = net < 0                      # the "rule" a model would learn from net revenue
R["leak_rule_precision_pct"] = df.loc[rule, "non_completed"].mean() * 100
R["leak_rule_recall_pct"] = (rule & (df["non_completed"] == 1)).sum() / df["non_completed"].sum() * 100
print(f"\nRule 'net revenue < 0' flags {rule.sum():,} bookings. "
      f"{R['leak_rule_precision_pct']:.0f}% of them are cancelled or no-show, and it catches "
      f"{R['leak_rule_recall_pct']:.0f}% of all non-completions.")

# --- the safe alternative, from three columns known at booking ---------------------------------
df["margin_at_booking"] = (df["Booked_Value_INR"] * (1 - df["Channel_Commission_Pct"] / 100)
                           - df["Acquisition_Cost_INR"])
R["corr_net_revenue"] = df["non_completed"].corr(net)
R["corr_margin_at_booking"] = df["non_completed"].corr(df["margin_at_booking"])
print(f"Correlation with non-completion: net revenue {R['corr_net_revenue']:+.2f} (leak) | "
      f"expected margin at booking {R['corr_margin_at_booking']:+.3f} (safe)")

fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
for ax, (title, mask) in zip(axes, [("Net revenue below 0", net < 0), ("Net revenue 0 or more", net >= 0)]):
    rate = df.loc[mask, "non_completed"].mean() * 100
    ax.bar(["Cancelled or\nno-show", "Completed"], [rate, 100 - rate], color=[BLUE, GREY])
    ax.set_title(f"{title}\n({mask.sum():,} bookings)", fontsize=10); ax.set_ylim(0, 105)
    for i, v in enumerate([rate, 100 - rate]):
        ax.text(i, v + 2, f"{v:.0f}%", ha="center", fontsize=9)
axes[0].set_ylabel("% of bookings")
fig.suptitle("Net revenue gives the outcome away, so it cannot be a model input", fontsize=10)
plt.tight_layout(); plt.savefig(FIG_DIR / "07_leakage_check.png", dpi=150); plt.close()

# ========================================================================================
# ## 15. Can we trust the guest-history fields?
#
# The instructor asked: are Prior_Completed_Stays and Prior_Cancellations really known at booking time, or do they leak?
#
# The paper says: guest history is provided and was checked to match booking time.
#
# What the code does: rebuilds each guest's history from the bookings table itself. For every booking it counts the same guest's
# earlier bookings as they were known on that booking date: a cancellation counts only if it had already happened, and a stay counts only
# once it had finished. It then compares the rebuilt counts with the two provided fields. As a contrast, it also counts *every* earlier booking, which is what a careless rebuild would do.
#
# How to read it:
# - A match close to 100% means the provided fields were built the safe way (history before the booking date), so we can use them.
# - The contrast column is lower, which shows that the safe rule is the one the data follows.
# - The last table shows that earlier cancellations have only a weak link with the outcome (about 2 points). The field is safe to use, but it is not a strong signal on its own.
# ========================================================================================
print("\n" + "=" * 88 + "\n15. Can we trust the guest-history fields?\n" + "=" * 88)

for src, new in [("Booking_Date", "bk_date"), ("Scheduled_Arrival_Date", "arr_date"),
                 ("Scheduled_Departure_Date", "dep_date"), ("Cancellation_Date", "canc_date")]:
    df[new] = pd.to_datetime(df[src])

# columns: cancellations known at booking, stays finished at booking, then ALL earlier cancellations / completed bookings
rebuilt = np.zeros((len(df), 4), dtype=int)
for _, g in df.groupby("Guest_ID"):
    if len(g) == 1:
        continue
    booked, cancelled_on, left_on = g["bk_date"].values, g["canc_date"].values, g["dep_date"].values
    is_canc = (g["Booking_Status"] == "Cancelled").values
    is_done = (g["Booking_Status"] == "Completed").values
    for j, row in enumerate(g.index):
        earlier = booked < booked[j]
        rebuilt[row] = [(earlier & is_canc & (cancelled_on < booked[j])).sum(),
                        (earlier & is_done & (left_on <= booked[j])).sum(),
                        (earlier & is_canc).sum(),
                        (earlier & is_done).sum()]

def match(field, col):
    return (df[field].values == rebuilt[:, col]).mean() * 100

history = pd.DataFrame({
    "Matches rebuilt history known at booking (%)": [match("Prior_Cancellations", 0), match("Prior_Completed_Stays", 1)],
    "Matches if every earlier booking is counted (%)": [match("Prior_Cancellations", 2), match("Prior_Completed_Stays", 3)],
}, index=["Prior_Cancellations", "Prior_Completed_Stays"]).round(1)
display(history)

R["prior_canc_match_pct"] = match("Prior_Cancellations", 0)
R["prior_done_match_pct"] = match("Prior_Completed_Stays", 1)

had_cancelled = df["Prior_Cancellations"] > 0
by_prior = (df.groupby(had_cancelled)["non_completed"].agg(["mean", "size"])
            .rename(index={False: "no earlier cancellation", True: "1+ earlier cancellations"}))
by_prior["non-completion %"] = (by_prior.pop("mean") * 100).round(1)
display(by_prior.rename(columns={"size": "bookings"}))

# ========================================================================================
# ## 16. Why is net revenue negative for some bookings?
#
# The instructor asked: do the negative net-revenue records distort the channel comparison, and are refunds handled?
#
# The paper says: all 4,154 negative-net bookings are cancellations or no-shows with no fee or commission, only an acquisition cost
# (₹0.36M in total); channel rankings are unchanged without them; there are no refund records.
#
# What the code does: (1) confirms that the net-revenue formula and the commission formula hold on every row, (2) describes the
# negative bookings (outcome, fee, commission, acquisition cost), (3) compares each channel's net revenue per booking with all bookings
# versus without the negative ones, and (4) searches the column names for refunds or chargebacks.
#
# How to read it:
# - Negative net revenue is mechanical, not an error: the hotel kept no fee, paid no commission, but still spent the acquisition cost, so net = 0 - cost.
# - Dropping those rows raises every channel's average but does not change the ranking, so the channel story is safe.
# - The data has no refund or chargeback columns, so we cannot check refunds. We say so instead of guessing.
# ========================================================================================
print("\n" + "=" * 88 + "\n16. Why is net revenue negative for some bookings?\n" + "=" * 88)

money = df[["Realized_Room_Revenue_INR", "Cancellation_NoShow_Fee_INR", "Channel_Commission_INR",
            "Acquisition_Cost_INR", "Net_Revenue_After_Channel_Costs_INR", "Booked_Value_INR"]]
net_calc = (df["Realized_Room_Revenue_INR"] + df["Cancellation_NoShow_Fee_INR"]
            - df["Channel_Commission_INR"] - df["Acquisition_Cost_INR"])
comm_calc = ((df["Realized_Room_Revenue_INR"] + df["Cancellation_NoShow_Fee_INR"]) * df["Channel_Commission_Pct"] / 100)
R["net_identity_pct"] = ((net_calc - df["Net_Revenue_After_Channel_Costs_INR"]).abs() < 1).mean() * 100
R["commission_identity_pct"] = ((comm_calc - df["Channel_Commission_INR"]).abs() < 1).mean() * 100
print(f"Net = realized + fees - commission - acquisition holds on {R['net_identity_pct']:.1f}% of rows; "
      f"commission = % x (room revenue + fees) holds on {R['commission_identity_pct']:.1f}%.")

neg = df["Net_Revenue_After_Channel_Costs_INR"] < 0
negative = df[neg]
assert len(negative) == R["negative_net"], "section 3 and this section disagree on the count"
print(f"\nNegative net revenue: {len(negative):,} bookings")
display(negative["Booking_Status"].value_counts().to_frame("bookings"))

R["neg_noncompleted_pct"] = negative["non_completed"].mean() * 100
R["neg_no_fee_pct"] = (negative["Cancellation_NoShow_Fee_INR"] == 0).mean() * 100
R["neg_no_commission_pct"] = (negative["Channel_Commission_INR"] == 0).mean() * 100
R["neg_acq_cost_pct"] = (negative["Acquisition_Cost_INR"] > 0).mean() * 100
R["neg_total_m"] = -negative["Net_Revenue_After_Channel_Costs_INR"].sum() / 1e6
R["neg_share_of_noncompleted_pct"] = len(negative) / df["non_completed"].sum() * 100
print(f"Cancelled or no-show: {R['neg_noncompleted_pct']:.0f}% | no fee kept: {R['neg_no_fee_pct']:.0f}% | "
      f"no commission: {R['neg_no_commission_pct']:.0f}% | acquisition cost recorded: {R['neg_acq_cost_pct']:.0f}%")
print(f"Total loss on these rows: INR {R['neg_total_m']:.2f}M, "
      f"which is {R['neg_share_of_noncompleted_pct']:.0f}% of all cancelled or no-show bookings "
      f"(the rest kept a fee that covered the cost)")

# --- does the channel comparison change without them? ------------------------------------------
order = ["OTA", "Direct", "Corporate", "Travel Agent"]
def per_booking(frame):
    return frame.groupby("Booking_Channel")["Net_Revenue_After_Channel_Costs_INR"].mean().reindex(order)

channels = pd.DataFrame({
    "negative rows": negative.groupby("Booking_Channel").size().reindex(order),
    "share of channel's bookings %": (negative.groupby("Booking_Channel").size() / df.groupby("Booking_Channel").size() * 100).reindex(order),
    "net per booking, all": per_booking(df),
    "net per booking, without negatives": per_booking(df[~neg]),
    "net per booking, completed only": per_booking(df[df["Booking_Status"] == "Completed"]),
}).round(1)
display(channels)

rank_all = list(per_booking(df).sort_values(ascending=False).index)
rank_clean = list(per_booking(df[~neg]).sort_values(ascending=False).index)
R["rank_same_without_negatives"] = int(rank_all == rank_clean)
print("\nRanking, all bookings           :", " > ".join(rank_all))
print("Ranking, without negative rows  :", " > ".join(rank_clean))

R["refund_columns"] = len([c for c in df.columns if any(k in c.lower() for k in ("refund", "chargeback", "reversal"))])
print(f"\nColumns about refunds or chargebacks: {R['refund_columns']}")

# ========================================================================================
# ## 17. How many cancellations and no-shows will the test set hold?
#
# The instructor asked: is the time-based split sound, and are there enough no-shows to report them separately?
#
# The paper says: train on earlier bookings, test on the last six months of arrivals; about 144 no-shows in the test period;
# report precision and recall for cancellations and no-shows separately, with confidence intervals.
#
# What the code does: (1) counts each outcome in the last 3, 6 and 12 months of arrivals, (2) defines the split, training on
# bookings whose outcome was already known on the cutoff date (a cancellation is known on its date, a no-show on the arrival date, a
# completed stay on the departure date), (3) shows how many bookings a naive "booked before the cutoff" split would mislabel, (4) shows how wide a
# 95% confidence interval is for a given number of no-shows, and (5) shows how little no-show rates differ across groups.
#
# How to read it:
# - The test set holds about 978 cancellations but only 144 no-shows, so the no-show scores will be noisy. Intervals tell the reader how much to trust them.
# - A naive split puts bookings in training whose outcome was not yet known on the cutoff: that is leakage from the future. The outcome-known rule removes them.
# - No-show rates barely differ by deposit type or channel (about 2-4%), so no-shows are hard to separate. That is why cancellation is the headline model and no-show is reported with its uncertainty.
# - Section 17b below works through precision, recall and the interval with a worked example.
# ========================================================================================
print("\n" + "=" * 88 + "\n17. How many cancellations and no-shows will the test set hold?\n" + "=" * 88)

# --- outcomes by window of arrival --------------------------------------------------------------
def window(start):
    t = df[df["arr_date"] >= start]
    return {"bookings": len(t), "cancelled": int((t["Booking_Status"] == "Cancelled").sum()),
            "no-show": int((t["Booking_Status"] == "No-show").sum())}

windows = pd.DataFrame({"last 3 months (from 1 Oct 2025)": window("2025-10-01"),
                        "last 6 months (from 1 Jul 2025)": window("2025-07-01"),
                        "last 12 months (from 1 Jan 2025)": window("2025-01-01")}).T
display(windows)

# --- the split ------------------------------------------------------------------------------------
CUTOFF = pd.Timestamp("2025-07-01")
known_on = df["canc_date"].where(df["Booking_Status"] == "Cancelled", df["dep_date"])      # cancelled: its date; else departure
known_on = known_on.where(df["Booking_Status"] != "No-show", df["arr_date"])                # no-show: known at arrival

test = df[df["arr_date"] >= CUTOFF]
train = df[(df["arr_date"] < CUTOFF) & (known_on < CUTOFF)]
naive = df[df["bk_date"] < CUTOFF]
unknown_in_naive = int((known_on.loc[naive.index] >= CUTOFF).sum())
overlap_with_test = int((naive["arr_date"] >= CUTOFF).sum())

R["test_bookings"] = len(test)
R["test_cancelled"] = int((test["Booking_Status"] == "Cancelled").sum())
R["test_noshow"] = int((test["Booking_Status"] == "No-show").sum())
R["unknown_at_cutoff"] = unknown_in_naive
print(f"\nTraining set (outcome known before {CUTOFF.date()}): {len(train):,} bookings, "
      f"{train['non_completed'].mean() * 100:.1f}% non-completed")
print(f"Test set (arrivals from {CUTOFF.date()})            : {len(test):,} bookings, "
      f"{R['test_cancelled']:,} cancelled, {R['test_noshow']:,} no-show")
print(f"A naive 'booked before the cutoff' split would train on {len(naive):,} bookings, of which "
      f"{unknown_in_naive:,} had no known outcome on the cutoff date, and {overlap_with_test:,} are also in the test set.")

# --- how wide is a 95% confidence interval? ----------------------------------------------------
def wilson(hits, n, z=1.96):
    """95% Wilson confidence interval for a proportion (e.g. recall = hits / actual positives)."""
    p = hits / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half

rows = []
for name, n in [("cancellations", R["test_cancelled"]), ("no-shows", R["test_noshow"])]:
    lo, hi = wilson(n // 2, n)                              # example: the model finds half of them
    rows.append((name, n, f"{lo * 100:.0f}% to {hi * 100:.0f}%", round((hi - lo) / 2 * 100, 1)))
display(pd.DataFrame(rows, columns=["Class", "Cases in test set", "95% interval if recall is 50%", "+/- points"]))
R["ci_pts_noshow"] = rows[1][3]
R["ci_pts_cancel"] = rows[0][3]

# --- are no-shows separable at all? ---------------------------------------------------------------
df["no_show"] = (df["Booking_Status"] == "No-show").astype(int)
rates = pd.concat({
    "by deposit type": df.groupby("Deposit_Type")["no_show"].mean() * 100,
    "by channel": df.groupby("Booking_Channel")["no_show"].mean() * 100,
}).round(1).to_frame("no-show %")
display(rates)
R["noshow_rate_min"], R["noshow_rate_max"] = rates["no-show %"].min(), rates["no-show %"].max()

# ========================================================================================
# ### 17b. Worked example: precision, recall and the interval together
#
# What the code does: (1) works through the made-up example from the team walkthrough, then (2) scores a deliberately crude
# stand-in rule, "flag every booking made more than 60 days ahead", on the real test set from section 17, separately for
# cancellations and no-shows, with a 95% interval on each score. It reuses the wilson function and the test table from section 17.
#
# How to read it:
# - Precision = of the bookings we flag, how many really had that outcome. Recall = of the real cases, how many we flagged.
# - The interval for recall depends on the number of real cases in the test set. The interval for precision depends on the number of flagged bookings.
# - The stand-in rule is not our model and its scores are not results. It only shows the mechanics. Our real model will be scored the
#   same way, on this same test set, once it is trained.
# - Compare precision with the base rate (the share of all test bookings that have that outcome). Flagging bookings at random would give a
#   precision equal to the base rate, so a useful rule or model must beat it. The stand-in rule does for cancellations but not for no-shows.
# - Compare the recall intervals: the no-show interval is wider relative to its score than the cancellation interval, because there are far fewer real no-shows (144 against 978).
# ========================================================================================
print("\n" + "=" * 88 + "\n17b. Worked example: precision, recall and the interval together\n" + "=" * 88)

# --- part 1: the made-up numbers from the walkthrough (NOT results) -------------------------
flagged, correct, real_cases = 1000, 700, 978
print(f"Made-up example: the model flags {flagged:,} bookings and {correct} of them really cancel; "
      f"the test set holds {real_cases} real cancellations.")
print(f"  precision = {correct} / {flagged:,} = {correct / flagged:.0%}")
print(f"  recall    = {correct} / {real_cases} = {correct / real_cases:.0%}")

# --- part 2: a crude stand-in rule on the REAL test set (NOT our model) ---------------------
flag = test["Lead_Time_Days"] > 60                 # stand-in rule: flag long-lead bookings

rows = []
for outcome in ["Cancelled", "No-show"]:
    actual = test["Booking_Status"] == outcome
    hits = int((flag & actual).sum())              # flagged AND really had this outcome
    n_flag, n_actual = int(flag.sum()), int(actual.sum())
    p_lo, p_hi = wilson(hits, n_flag)              # precision = hits / flagged
    r_lo, r_hi = wilson(hits, n_actual)            # recall    = hits / real cases
    rows.append((outcome, n_actual, f"{n_actual / len(test):.1%}", n_flag, hits,
                 f"{hits / n_flag:.0%} ({p_lo:.0%} to {p_hi:.0%})",
                 f"{hits / n_actual:.0%} ({r_lo:.0%} to {r_hi:.0%})"))
display(pd.DataFrame(rows, columns=["Outcome", "Real cases in test set", "Base rate", "Bookings flagged", "Flagged and correct",
                                    "Precision (95% interval)", "Recall (95% interval)"]))
print("\nStand-in rule only: it shows how the scores and intervals are read. It is not our model.")

# ========================================================================================
# ## 18. How large would a reminder pilot have to be?
#
# The instructor suggested: add a small pilot so the project shows an action, not only a prediction.
#
# The paper says: a booking reminder for high-risk bookings, a random hold-out group, and a comparison of cancellation rates.
# Back-testing on 2025 only *estimates* recovered revenue, because the data holds no interventions.
#
# What the code does: uses the standard sample-size formula for comparing two proportions (95% confidence, 80% power) to show how many
# bookings each group would need if a reminder cut non-completion by 3, 5 or 8 percentage points, and how many months of bookings that is.
# It does this for two groups: only bookings made more than 60 days ahead (the riskiest, but few), and every booking.
#
# How to read it:
# - This is an illustration, not a result. We do not know the real effect of a reminder: nothing in the data records one. The table only shows the order of magnitude.
# - A small effect needs a large group. Limiting the reminder to long-lead bookings makes the pilot slow (over a year), because there are only about 80 such bookings a month.
# - Sending the reminder to every booking, or to everything the model flags, fills the groups in a few months for a 5-8 point effect.
# - That is why the proposal promises a pilot *plan* and a back-test, not a measured saving.
# ========================================================================================
print("\n" + "=" * 88 + "\n18. How large would a reminder pilot have to be?\n" + "=" * 88)

from statistics import NormalDist

def n_per_group(p_control, drop_pts, alpha=0.05, power=0.80):
    """Bookings needed in EACH group to detect a drop of `drop_pts` percentage points."""
    p_test = p_control - drop_pts / 100
    z = NormalDist().inv_cdf(1 - alpha / 2) + NormalDist().inv_cdf(power)
    return int(np.ceil(z ** 2 * (p_control * (1 - p_control) + p_test * (1 - p_test)) / (p_control - p_test) ** 2))

months = (df["bk_date"].max() - df["bk_date"].min()).days / 30.4
groups = {"Only bookings over 60 days ahead": df[df["Lead_Time_Days"] > 60], "Every booking": df}

tables = []
for name, frame in groups.items():
    per_month, p0 = len(frame) / months, frame["non_completed"].mean()
    print(f"{name}: {len(frame):,} bookings, about {per_month:.0f} a month across six hotels; {p0 * 100:.0f}% do not complete.")
    t = pd.DataFrame({"Drop in non-completion (points)": [3, 5, 8]})
    t["Bookings per group"] = t["Drop in non-completion (points)"].apply(lambda d: n_per_group(p0, d))
    t["Months to fill both groups"] = (2 * t["Bookings per group"] / per_month).round(1)
    tables.append(t.assign(Eligible=name).set_index(["Eligible", "Drop in non-completion (points)"]))
sizes = pd.concat(tables)
display(sizes)
R["pilot_n_5pts"] = int(sizes.loc[("Only bookings over 60 days ahead", 5), "Bookings per group"])
print("\nIllustration only: the real effect of a reminder is unknown because the data holds no reminders.")

# ========================================================================================
# ## 19. Do the revised paper's new numbers match the data?
#
# What the code does: same idea as section 13, for the numbers added after the instructor's feedback. Each claim is compared
# with the value computed in sections 14-17 and marked OK or CHECK.
#
# How to read it: OK means the sentence in the revised proposal is backed by a cell above. CHECK means fix the paper or the code.
# ========================================================================================
print("\n" + "=" * 88 + "\n19. Do the revised paper's new numbers match the data?\n" + "=" * 88)

# (label, text in the revised paper, key in R, lowest allowed, highest allowed, section that computes it)
NEW_CLAIMS = [
    ("Planned model inputs known only after the stay", "none", "planned_unsafe", 0, 0, 14),
    ("Negative-net bookings", "4,154", "negative_net", 4154, 4154, 16),
    ("...that are cancelled or no-show", "all", "neg_noncompleted_pct", 100, 100, 16),
    ("...with no fee kept", "all", "neg_no_fee_pct", 100, 100, 16),
    ("...with no commission", "all", "neg_no_commission_pct", 100, 100, 16),
    ("...with an acquisition cost recorded", "all", "neg_acq_cost_pct", 100, 100, 16),
    ("Total on those bookings (INR M, as a loss)", "0.36", "neg_total_m", 0.355, 0.365, 16),
    ("Channel ranking unchanged without them (1 = yes)", "unchanged", "rank_same_without_negatives", 1, 1, 16),
    ("Refund or chargeback columns", "none", "refund_columns", 0, 0, 16),
    ("Prior_Cancellations matches booking-time history", "verified", "prior_canc_match_pct", 99, 100, 15),
    ("Prior_Completed_Stays matches booking-time history", "verified", "prior_done_match_pct", 99, 100, 15),
    ("No-shows in the test period", "about 144", "test_noshow", 144, 144, 17),
]

rows, not_run = [], set()
for label, text, key, lo, hi, section in NEW_CLAIMS:
    if key not in R:
        not_run.add(section)
        rows.append((label, text, "not computed yet", f"RUN SECTION {section}"))
        continue
    got = R[key]
    rows.append((label, text, f"{got:,.2f}".rstrip("0").rstrip("."), "OK" if lo <= got <= hi else "CHECK"))

check_new = pd.DataFrame(rows, columns=["Revised paper says", "Paper value", "Computed from data", "Match?"])
display(check_new)

n_ok = int((check_new["Match?"] == "OK").sum())
print(f"\n{n_ok} of {len(check_new)} new claims in the revised paper match the data.")
if not_run:
    print("Some numbers are missing because these sections were not run yet (or showed an error): "
          + ", ".join(str(n) for n in sorted(not_run))
          + ".\nScroll up and run those cells, or use Kernel > Restart & Run All, then run this cell again.")

# ========================================================================================
# ## 20. What this means for the next steps
#
# Everything above is description, which is what the proposal needs. We have deliberately not trained a model yet.
#
# | Finding | What it tells us to do next |
# |---|---|
# | 27% of bookings never complete, and risk is concentrated (OTA, long lead time, no deposit) | Primary objective: predict this at booking time, using only the booking-time columns from section 2 |
# | ₹86M booked but unrealized; OTA earns the least per booking | Secondary objective: compare channels and hotels on net revenue and estimate the value of a booking given its risk |
# | 62.5% of guests rebook; satisfaction differs by hotel; 35% of scores are missing | Stretch objective: study repeat booking and satisfaction, carefully, because of the missing scores |
# | Discounts show no obvious link to cancellations | Test this properly in the model instead of assuming it |
# | Net revenue gives the outcome away (section 14); the test period holds only 144 no-shows (section 17) | Use the at-booking expected margin, never net revenue; make cancellation the headline model and report no-show scores with confidence intervals |
# | A reminder pilot needs hundreds to thousands of bookings per group (section 18) | Present it as a pilot plan and a back-test, not as a measured saving |
# | Everything is a raw association | Never claim "causes"; say "is associated with" |
#
# Limits to say out loud: six hotels over two years; net revenue is not profit; membership blanks are unexplained; there are no
# refund records and no record of any reminder or other action; the
# cancellation, deposit and channel patterns overlap, so a model is needed to untangle them.
# ========================================================================================
print("\n" + "=" * 88 + "\n20. What this means for the next steps\n" + "=" * 88)
