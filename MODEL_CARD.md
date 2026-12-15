Model Card: MFN Customer Churn Prediction
1. What the model does

I built this model to predict which Malligai Fibernet customers are likely to leave. The idea is to flag them early so the team can reach out and offer something that makes them want to stay.

2. Data

The raw dataset had 621 records. After dropping duplicates and invalid entries, 600 clean records remained. I split these into 450 for training and 150 for testing, and trained the models on eight features.

3. Results
Model	Accuracy	Precision	Recall	F1 Score
Baseline	0.733	0.000	0.000	0.000
Logistic	0.800	0.750	0.375	0.500
Logistic Balanced	0.680	0.429	0.600	0.500
Decision Tree	0.747	0.571	0.200	0.296

I recommend the Logistic Balanced model. It caught 24 of the 40 customers who actually left, and although its accuracy is the lowest of the four, its recall is the best. The trade-off makes sense here: losing a customer costs the company about ₹8,388 in yearly revenue, while a retention call costs just ₹50. A few wasted calls are a small price for saving a customer.

4. Fairness check

The model's recall is 68.2% for urban customers but only 50% for rural ones, so it is better at spotting urban customers who are about to leave. The gap could come from differences in internet speed, outages, or how customers behave. Gathering more representative data and monitoring the model regularly should help narrow it.

5. Limitations and safe use

The model will not get every customer right. I left the final_bill_raised column out of the standard models because it leaks information about the outcome. Predictions should support employees' decisions, not replace them, and no customer should be refused service or treated unfairly because of what the model says. The model should also be retrained from time to time as new customer data comes in.