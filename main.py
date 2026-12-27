"""Predict the most likely crime category for an incident context.

Run:  python main.py
Uses a synthetic incident dataset with the same fields a police report has:
district, hour, weekend, month, public place, weapon, crowd level, patrol level.
"""

import argparse
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

CRIMES = ["Theft", "Assault", "Burglary", "Fraud", "Vandalism"]
DISTRICTS = ["Central", "North", "South", "East", "West"]
COLUMNS = ["district", "hour", "weekend", "month", "public_place", "weapon", "crowd", "patrol"]


def make_dataset(n=3500, seed=11):
    rng = np.random.default_rng(seed)
    district = rng.integers(0, len(DISTRICTS), n)
    hour = rng.integers(0, 24, n)
    weekend = rng.integers(0, 2, n)
    month = rng.integers(1, 13, n)
    public = rng.integers(0, 2, n)
    weapon = rng.integers(0, 2, n)
    crowd = rng.uniform(0, 1, n)
    patrol = rng.uniform(0, 1, n)
    night = ((hour >= 21) | (hour <= 4)).astype(float)
    evening = ((hour >= 17) & (hour < 21)).astype(float)

    score = np.zeros((n, len(CRIMES)))
    score[:, 0] = 0.9 * night + 0.8 * public + 0.6 * crowd - 0.7 * patrol          # Theft
    score[:, 1] = 0.9 * night + 0.9 * weapon + 0.4 * weekend + 0.3 * crowd          # Assault
    score[:, 2] = 1.0 * night + 0.8 * (1 - public) + 0.5 * (1 - crowd) + 0.3 * weekend  # Burglary
    score[:, 3] = 0.8 * (1 - public) + 0.5 * evening + 0.4 * (1 - weapon) + 0.3 * (month >= 10)  # Fraud
    score[:, 4] = 0.8 * weekend + 0.6 * night + 0.5 * public + 0.3 * (district == 0)  # Vandalism
    score += rng.normal(0, 0.45, score.shape)
    y = score.argmax(axis=1)
    x = np.column_stack([district, hour, weekend, month, public, weapon, crowd, patrol])
    return x, y


def build_model(seed=42):
    return RandomForestClassifier(n_estimators=250, random_state=seed, n_jobs=-1)


def train_and_report(seed=42):
    x, y = make_dataset()
    x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_size=0.2, random_state=seed, stratify=y)
    model = build_model(seed).fit(x_tr, y_tr)
    pred = model.predict(x_te)
    print(f"Accuracy: {accuracy_score(y_te, pred):.3f}")
    print(classification_report(y_te, pred, target_names=CRIMES, zero_division=0))
    return model


def predict_case(model, district="Central", hour=23, weekend=1, month=11,
                 public_place=1, weapon=1, crowd=0.8, patrol=0.2):
    row = np.array([[
        DISTRICTS.index(district), hour, weekend, month, public_place, weapon, crowd, patrol
    ]])
    proba = model.predict_proba(row)[0]
    order = np.argsort(proba)[::-1]
    return [(CRIMES[i], float(proba[i])) for i in order]


def main():
    parser = argparse.ArgumentParser(description="Crime category prediction")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    model = train_and_report(args.seed)

    cases = {
        "night street fight": dict(district="North", hour=23, weekend=1, month=11,
                                   public_place=1, weapon=1, crowd=0.8, patrol=0.2),
        "weekend vandalism": dict(district="Central", hour=22, weekend=1, month=7,
                                  public_place=1, weapon=0, crowd=0.4, patrol=0.2),
    }
    for name, case in cases.items():
        top = predict_case(model, **case)[:2]
        print(f"{name:20s} -> " + ", ".join(f"{c} {p:.1%}" for c, p in top))


if __name__ == "__main__":
    main()
