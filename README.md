# Crime Prediction

Predicts the most likely crime category for an incident from time, place and context features.

## Highlights

- Random forest classifier over 8 features: district, hour, weekend, month, public place, weapon, crowd level and patrol level.
- Reports accuracy and a per-category precision/recall report.
- Prints the top two predicted categories for sample incidents.
- Synthetic data keeps the demo instant and dependency-free from external datasets.

## Run

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

## How it works

`make_dataset()` scores each synthetic incident for the five categories (Theft, Assault, Burglary, Fraud, Vandalism) with a risk function and picks the strongest; `train_and_report()` fits a 250-tree random forest; `predict_case()` returns ranked probabilities for a new incident.

Replace `make_dataset()` with real, anonymized incident records using the same columns to train on live data. Do not use predictions to accuse or profile people; this is a statistical demo, not evidence.

## Structure

```
main.py     data generation, training, evaluation, prediction
requirements.txt
```

## License

MIT
