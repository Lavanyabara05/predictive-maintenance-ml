# Machine Failure Predictor

Predicts whether a machine is about to fail from its sensor readings, and shows the result in a web app.

**Live demo:** https://predictive-maintenance-ml-8o6zsgigq8d8ud2oph7mvq.streamlit.app/

## Results on 2,000 unseen machines

| Measure | Score |
|---|---|
| Recall | 85% (58 of 68 failures caught) |
| Precision | 88% (8 false alarms) |
| PR-AUC | 0.88 |

Only 3.4% of machines fail, so accuracy is misleading: always predicting "no failure" scores 96.6%.

## Approach

1. Removed ID columns and the failure-type columns, which leak the answer.
2. Compared Logistic Regression, Random Forest and XGBoost with 5-fold cross-validation.
3. Added three features: temperature difference, power and strain. Random Forest's PR-AUC rose from 0.736 to 0.893.
4. Chose an alarm threshold of 0.40, assuming a missed failure costs 10 times as much as a false alarm.
5. Ran the final model on the test set after making these choices.

## What drives the predictions

![SHAP summary](shap_summary.png)

Rotational speed, power and torque matter most.

## Limitations

- The data is synthetic, and its failures follow rules about heat, power and strain. The new features would probably help less on real factory data.
- The 10-to-1 cost ratio is an assumption.
- The model judges a single reading, not a trend over time.

## Run it locally

```
pip install -r requirements.txt
python -m streamlit run app.py
```

## Data

AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository, CC BY 4.0. https://doi.org/10.24432/C5HS5C