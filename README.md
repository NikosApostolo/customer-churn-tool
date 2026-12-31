# Telecom Churn Prediction

**[Try the live churn demo](https://nikosapostolo.github.io/customer-churn-tool/)**

Which customers are most likely to leave, and would an offer pay for itself? Try the IBM Telco demo or upload a CSV. The browser version processes customer files locally.

[Run the app](#run-locally) · [Prepare a CSV](#using-your-own-csv)

**Try the demo** and select a risk bar to see the customers in that range. Then open **Retention plan** and raise the offer cost to see when the plan starts losing money.

![Customer risk groups and ranked customers in the IBM demo](docs/dashboard.jpg)

## What the demo shows

The demo uses 7,043 IBM sample records. We set aside **1,409 customers** before training the model so we could check its predictions against what happened. Of those customers, 374 left (**26.5%**).

XGBoost scored **66.7% average precision**. This measures how well the model puts customers who left near the top of the list. It does not mean 66.7% of all predictions were correct.

At the 50% cutoff, the model flagged 188 customers who left and 95 who stayed. It missed 186 churners.

These figures describe one historical split. Test the ranking on later customer outcomes before relying on it for a new population. [How to interpret the results](docs/browser-evaluation.md)

## What you can do

| View | What it shows |
| --- | --- |
| **Customer risk** | See the distribution of estimated risk, filter or search the ranking, and download every matching row across all pages. Clear both filters to download the whole ranking. Open a customer to see how the score changes when one input at a time is compared with a typical value. |
| **Historical results** | Review observed churn, compare groups, and see how the models performed on held-out customers. This view appears when historical outcomes are available. |
| **Retention plan** | Adjust the contact share, offer cost, customer value, assumed success rate, and optional budget. See the estimated gain or loss, the success rate needed to break even, and the zero-contact baseline. |

## Using your own CSV

- **With known churn outcomes.** Upload a file with customer details and a column that records who left and who stayed. Include at least 100 rows, with at least 20 customers in each outcome group. The browser compares logistic regression and boosted trees, then displays the selected model's scores for held-out customers.
- **With new customers to score.** Upload a file with the complete IBM Telco or Churn Prediction 2020 inputs to use a built-in model. If you have already trained on your own historical data in this session, **Open another CSV** can score a file with matching inputs.
- **File format.** Use a UTF-8 CSV with headers, up to 10 MB and 15,000 rows. Supported separators are commas, semicolons, tabs, and pipes. Supply unique customer IDs if you want the exported rankings to use your own identifiers.

Use the risk estimate to prioritize review. Individual score explanations describe the model's response to a change in an input. Retention results depend on your assumed offer success and the model's risk estimates. Measuring the actual effect of an offer requires campaign data.

The two built-in telecom profiles were evaluated separately. See the [browser model comparison](docs/MODEL_IMPROVEMENT.md#browser-profiles) for the results.

## Run locally

The browser app needs Python 3 to serve the files locally. No Python packages are needed for this version. From the repository root, run

```bash
python -m http.server 8000 --bind 127.0.0.1 --directory web/dist
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). The browser app is in [`web/dist/`](web/dist/), including the demo data and model assets. The original Python/Streamlit implementation is in [`app.py`](app.py) and [`src/`](src/). Its [methodology](docs/METHODOLOGY.md) and [model experiments](docs/MODEL_IMPROVEMENT.md) document the earlier implementation.

## Reproduce the checks

Use Node.js 24 and run `node --test tests/browser.test.mjs` to reproduce the demo and check browser training, CSV validation and offer calculations.

For the separate Streamlit version, create a Python 3.11 virtual environment, activate it, then run:

```sh
python -m pip install -r requirements.txt
python -m pytest -q
python -m streamlit run app.py
```

The Python version sends uploads to the Streamlit process. Use a trusted local environment for sensitive data.

Demo data source: [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d).

**Author:** Nikolaos Apostolopoulos
