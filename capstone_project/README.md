# Assignments
To Submit Course Related document
# Capstone Project: Group 15, Domain 15 (Hospitality & Tourism): Project StayWise
**Team:** Shafi Shaik, Bhagyashree Patil, Kavita Rawat, Savithabharathi D
**Status:** Pre-submission revised after instructor feedback (3-page PDF in `pre_submission/`). Implementation has started: data preparation and features.

## Business problem
HorizonStay Hotels runs six hotels in India and sells through Direct, OTA, Corporate and Travel Agent channels.
Bookings are growing, but 27.1% of bookings never complete (23.7% cancelled, 3.4% no-show) and revenue is uneven across hotels and channels.

## Objectives
1. **Primary:** using only information known at booking time, predict whether a reservation will complete, cancel or be a no-show, and find the main risk drivers.
2. **Secondary:** compare booked, realized and net revenue by channel, hotel, room category and segment, and estimate the expected net value of a booking given its risk.
3. **Stretch:** find factors linked to repeat booking and guest satisfaction.

## What the data shows so far (preliminary, unadjusted)
- Non-completion is 35% for OTA vs 20-22% for other channels, 44% when booked more than 60 days ahead vs about 20% within 14 days, and 33% with no deposit vs 14% non-refundable.
- INR 305M was booked but only INR 218.7M realized; occupancy is about 40%.
- OTA brings 45% of bookings at 18% commission: INR 9.8k net per booking vs INR 13.8k for Direct.

## How we avoid mistakes
- **No leakage:** 12 of the 54 booking columns are known only after a stay ends. The outcome model uses booking-time fields only. Net revenue is replaced by an expected margin known at booking.
- **Time-based split, never random:** train on bookings whose outcome was known before 1 Jul 2025; test on arrivals from 1 Jul 2025 (4,347 bookings: 978 cancellations, 144 no-shows).
- **Honest scoring:** precision and recall for cancellations and no-shows separately, each with a 95% confidence interval, plus PR-AUC and calibration.
- **Pilot, not a promise:** the data holds no interventions, so we back-test and plan a booking-reminder pilot with a random hold-out group.

## Data
`data/` holds the three Domain 15 files: bookings (17,661 rows x 54 columns), daily room availability (13,158 rows) and the data dictionary.
Files our scripts generate go to `data/processed/` and are not committed.

## Repository structure
```
capstone_project/
├── README.md
├── requirements.txt
├── .gitignore
├── data/                     original CSV files; data/processed/ is generated
├── docs/                     problem statement, data summary, diagrams
├── pre_submission/           v1 and v1_revised (PDF and Word)
├── code/
│   ├── Group15_Domain15_Analysis.ipynb / .py     analysis walkthrough (sections 1-20)
│   ├── common/               shared split, metrics and paths
│   ├── 01_prepare_data.py    cleaning, labels, split
│   ├── 02_features.py        booking-time features
│   ├── 03_m1_outcome_models.ipynb         (planned)
│   ├── 04_m1_evaluation_shap.ipynb        (planned)
│   ├── 05_m2_revenue_channels.ipynb       (planned)
│   └── 06_m3_satisfaction_repeat.ipynb    (planned)
├── dashboard/                (planned)
├── figures/                  charts from the notebook (01-07)
├── models/                   saved models, not committed
└── reports/                  pilot plan, final report, presentation (planned)
```

## How to run
```
pip install -r requirements.txt
python code/01_prepare_data.py    # clean data, labels, split  -> data/processed/bookings_clean.csv
python code/02_features.py        # features -> data/processed/features_train.csv and features_test.csv
```
To read the analysis, open `code/Group15_Domain15_Analysis.ipynb` in Jupyter (it needs the `data/` folder).

## Notebook guide
| Sections | What they cover |
|---|---|
| 1-4 | Setup, data dictionary and leakage map, data-quality audit, cleaning |
| 5-12 | Findings: outcomes, cancellation timing, risk factors, money, occupancy, guests, costs |
| 13 and 19 | Checks that every number in the paper matches the data |
| 14-18 | Instructor-feedback checks: leakage, guest history, negative net revenue, test-set size with precision and recall (17b worked example), pilot size |
| 20 | What this means for the next steps |

## Workstreams
| Workstream | Owner | Files |
|---|---|---|
| 1. Data and features, then M1 evaluation | | `01`, `02`, `04` |
| 2. M1 outcome models | | `03` |
| 3. M2 revenue and dashboard | | `05`, `dashboard/` |
| 4. M3 satisfaction and repeat booking, pilot plan, report | | `06`, `reports/` |

## Working rules
- Commit under your own name; one change per commit with a clear message.
- Another member reviews each change before it is merged (pairs: 1 with 2, 3 with 4).
- Use the split and metrics in `code/common/`; never tune on the test set, and score the test file once.
- Do not commit generated files (`data/processed/`, `models/`); rerun the scripts instead.

## Limitations
Six hotels over two years; findings are associations, not causes; net revenue is not profit and there is no marketing spend; there are no refund records; membership is 67% blank (flagged, not filled); only 65% of completed stays have a satisfaction score.