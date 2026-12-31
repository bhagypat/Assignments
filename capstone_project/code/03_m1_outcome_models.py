"""
03_m1_outcome_models.py   (M1: booking-outcome models, step 1 = baseline)

The baseline started as the team's Word-document code (logistic regression for cancellation and for no-show).
This version keeps that idea and fixes it so it runs and matches the rest of the project:
    * It reads the files made by 01_prepare_data.py and 02_features.py (no second round of cleaning).
    * It uses the shared split (common/split.py): 'fit' and 'valid' inside train, then 'test', so every number matches
      the proposal and README.
    * Precision and recall come with 95% intervals and the base rate (common/metrics.py), next to a coin-flip row.
    * Validation is looked at first. The test file is scored ONCE, at the end.

Models added later (decision tree, Random Forest, gradient boosting, XGBoost as an extra) go into this same file,
tuned on 'valid' only.

Run from anywhere:   python code/03_m1_outcome_models.py
Run these first:     python code/01_prepare_data.py     then     python code/02_features.py
Saves:               figures/08_m1_baseline_confusion.png   and   reports/m1_baseline_results.csv
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                       # save the figure, do not open a window
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.metrics import precision_recall_ci
from common.paths import processed_dir

RANDOM_STATE = 42
PROJECT = Path(__file__).resolve().parents[1]
LABEL_COLUMNS = ["outcome", "y_cancelled", "y_noshow", "y_noncompleted", "split", "train_part"]
TARGETS = {"Cancellation": "y_cancelled", "No-show": "y_noshow"}      # two separate yes/no models
WORDS = {"Cancellation": "cancelled", "No-show": "no-show"}


def banner(text):
    print("\n" + "=" * 88 + f"\n{text}\n" + "=" * 88)


# ----------------------------------------------------------------------------------------------------------------
banner("1. Load the files made by 01 and 02")
folder = processed_dir()


def read(name):
    return pd.read_csv(folder / name, keep_default_na=False, na_values=[""])


train, test, fdict = read("features_train.csv"), read("features_test.csv"), read("feature_dictionary.csv")

numeric_features = fdict.loc[fdict["type"] == "number", "feature"].tolist()
categorical_features = fdict.loc[fdict["type"] == "text", "feature"].tolist()
features = numeric_features + categorical_features

# Guard: no label or split column may be used as an input, and every feature must exist in both files.
assert not set(features) & set(LABEL_COLUMNS), "a label or split column is in the feature list"
assert set(features) <= set(train.columns) and set(features) <= set(test.columns), "a feature is missing from a file"
for table in (train, test):
    table[categorical_features] = table[categorical_features].astype(object)

fit = train[train["train_part"] == "fit"]
valid = train[train["train_part"] == "valid"]
print(f"features: {len(numeric_features)} numbers + {len(categorical_features)} text = {len(features)}")
print(f"train {len(train):,} rows (fit {len(fit):,}, valid {len(valid):,}, gap {(train['train_part'] == 'gap').sum()})   test {len(test):,} rows")
for name, col in TARGETS.items():
    print(f"  {name}: base rate fit {fit[col].mean():.1%}, valid {valid[col].mean():.1%}, test {test[col].mean():.1%}")


# ----------------------------------------------------------------------------------------------------------------
banner("2. The model: logistic regression inside a pipeline")
# Numbers: fill blanks with the median, then put on one scale. Text: fill blanks with 'Missing', then one 0/1 column per label.
# Inside a pipeline these steps are learned from the training rows only, never from validation or test rows.
# class_weight='balanced' gives the rarer outcome more weight: recall goes up and precision goes down.


def logistic_model():
    numeric = Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    text = Pipeline([("fill", SimpleImputer(strategy="constant", fill_value="Missing")),
                     ("encode", OneHotEncoder(handle_unknown="ignore"))])
    prep = ColumnTransformer([("numeric", numeric, numeric_features), ("text", text, categorical_features)])
    return Pipeline([("prep", prep), ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE))])


def score(target, model_name, y_true, flagged, scores):
    row = precision_recall_ci(y_true, flagged)          # precision and recall with 95% intervals, base rate
    row.update({"target": target, "model": model_name,
                "roc_auc": roc_auc_score(y_true, scores), "pr_auc": average_precision_score(y_true, scores)})
    return row


def run(train_rows, eval_rows, label):
    """Fit both models on train_rows; score them on eval_rows. Returns the score table and the fitted models."""
    rows, fitted = [], {}
    for target, col in TARGETS.items():
        coin = DummyClassifier(strategy="stratified", random_state=RANDOM_STATE).fit(train_rows[features], train_rows[col])
        rows.append(score(target, "Coin flip at base rate", eval_rows[col], coin.predict(eval_rows[features]),
                          coin.predict_proba(eval_rows[features])[:, 1]))
        model = logistic_model().fit(train_rows[features], train_rows[col])
        rows.append(score(target, "Logistic regression", eval_rows[col], model.predict(eval_rows[features]),
                          model.predict_proba(eval_rows[features])[:, 1]))
        fitted[target] = model
    table = pd.DataFrame(rows)
    table.insert(0, "scored_on", label)
    return table, fitted


def show(table):
    pct = lambda s, lo, hi: f"{s:.0%} ({lo:.0%} to {hi:.0%})"
    out = pd.DataFrame({
        "target": table["target"], "model": table["model"], "real cases": table["real_cases"].astype(int),
        "base rate": table["base_rate"].map("{:.1%}".format), "flagged": table["flagged"].astype(int),
        "precision (95% interval)": [pct(r.precision, r.precision_low, r.precision_high) for r in table.itertuples()],
        "recall (95% interval)": [pct(r.recall, r.recall_low, r.recall_high) for r in table.itertuples()],
        "ROC-AUC": table["roc_auc"].round(3), "PR-AUC": table["pr_auc"].round(3)})
    print(out.to_string(index=False))


# ----------------------------------------------------------------------------------------------------------------
banner("3. Validation: fit on the 'fit' rows, score on the 'valid' rows (use this to compare ideas)")
valid_results, _ = run(fit, valid, "valid")
show(valid_results)

# ----------------------------------------------------------------------------------------------------------------
banner("4. Test: fit on all train rows, score the test file ONCE")
test_results, fitted = run(train, test, "test")
show(test_results)
print("\nOnly", int(test["y_noshow"].sum()), "no-shows are in the test file, so read the no-show intervals before the no-show scores.")

# ----------------------------------------------------------------------------------------------------------------
banner("5. Save")
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for ax, (target, col) in zip(axes, TARGETS.items()):
    ConfusionMatrixDisplay.from_predictions(test[col], fitted[target].predict(test[features]), ax=ax, cmap="Blues", colorbar=False,
                                            display_labels=[f"Not {WORDS[target]}", WORDS[target].capitalize()])
    ax.set_title(f"{target} model, test file")
fig.suptitle("Logistic regression baseline: rows = actual, columns = flagged")
fig.tight_layout()
(PROJECT / "figures").mkdir(exist_ok=True)
(PROJECT / "reports").mkdir(exist_ok=True)
fig.savefig(PROJECT / "figures" / "08_m1_baseline_confusion.png", dpi=130)
plt.close(fig)
pd.concat([valid_results, test_results]).to_csv(PROJECT / "reports" / "m1_baseline_results.csv", index=False)
print(PROJECT / "figures" / "08_m1_baseline_confusion.png")
print(PROJECT / "reports" / "m1_baseline_results.csv")
print("\nNext: add decision tree, Random Forest, gradient boosting and XGBoost here, tuned on 'valid' only.")
