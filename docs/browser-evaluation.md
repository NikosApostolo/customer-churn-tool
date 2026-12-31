# How to read the churn results

The demo uses a frozen model and held-out row indices. A labelled upload trains two models in a browser worker. Each class is shuffled with seed 42 and split approximately 60/20/20 for training, selection and testing. The training split determines scaling, imputation and category encoding. The validation split chooses the model with the higher average precision. The test set measures performance after that choice.

## IBM demo

| Measure | Result | Interpretation |
| --- | ---: | --- |
| Average precision | 0.6674 | Precision averaged over increases in recall. A constant score gives 0.2654 on this split. |
| ROC AUC | 0.8480 | Probability that a randomly paired churner ranks above a stayer, giving ties half credit. |
| F1 | 0.5723 | Harmonic mean of precision and recall at a 50% cutoff. |
| Brier score | 0.1345 | Mean squared probability error. By itself this does not establish calibration. |

The browser recomputes these from the exported winner. Only counts, precision and recall were stored for the alternative model. Its F1 can be recovered from counts. The Python app uses SHAP. The browser changes one input at a time to a typical value. Neither explanation measures the effect of an intervention.

## When an offer breaks even

For 100 contacts averaging 40% risk, the model expects 40 departures without action. If an offer prevents a quarter of those departures, 10 customers stay. At €100 in retained margin each and €10 per contact, the campaign breaks even. Lower success would mean a loss. A randomized comparison with an untreated group can estimate the actual incremental effect.

## Before importing a file

Use one row per customer and fields known at the decision date. Remove identifiers from predictors and omit cancellation dates, exit surveys and other outcomes. Automatic schema detection examines the uploaded columns and cannot identify every source of leakage. Unseen categories can produce all-zero indicators. Check the CSV notes, review missing fields, and evaluate on a later period when behaviour may have changed.

[Average precision definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html) · [Earlier model experiments](MODEL_IMPROVEMENT.md)

## How close were predicted risks to observed churn?

On the 1,409 IBM test customers, the average squared probability error (Brier score) was 0.135. Predicting the test group's churn rate for everyone gives 0.195. Lower is better.

| Risk | Customers | Mean estimate | Actually left |
| --- | ---: | ---: | ---: |
| Below 25% | 813 | 7.6% | 9.2% |
| 25% to below 50% | 313 | 38.5% | 35.5% |
| 50% to below 75% | 203 | 61.1% | 59.6% |
| 75% and above | 80 | 82.0% | 83.8% |

These are group averages from one historical split. Before using a new CSV, remove anything recorded after the prediction date, including cancellation details. Automatic header checks cannot detect every form of leakage. Check forecasts against later outcomes before using them to set an offer budget.
