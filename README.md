# Malligai Fibernet – AI/ML Developer Assessment

## Project Overview

This project uses machine learning to predict customer churn
and classify customer support tickets for Malligai Fibernet.

## Candidate Details

- Name: Vadde Shritej Reddy
- Registration Number: URK23CS1161
- College Code: 777
- Role: AI/ML Developer

## Installation

Python 3.12 is used for this project.

```bash
pip install -r requirements.txt
```

## How to Run

| Task | Command | Description |
|---|---|---|
| Data Cleaning and EDA | `python prep.py` | Cleans customer data and generates EDA charts |
| Churn Prediction | `python train.py` | Trains and evaluates churn prediction models |
| Ticket Classification | `python tickets.py "Net not working since morning"` | Predicts the support ticket category |
| Automated Testing | `python -m pytest -v` | Runs all 15 automated tests |

## Results

- Raw customer records: 621
- Cleaned customer records: 600
- Customer churn rate: 26.3%
- Logistic regression accuracy: 80%
- Ticket classification accuracy: 96.7%
- Automated tests: 15 passed
- Bugs fixed: 6

## Documentation

- MODEL_CARD.md – Model performance, fairness and limitations.
- BUGS.md – Six identified bugs and their fixes.

## Continuous Integration

GitHub Actions automatically runs the test suite on pushes
and pull requests.