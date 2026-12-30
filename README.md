# Income Classification using LightGBM

Predicting whether a person earns more than $50,000 a year from US census data, with a LightGBM classifier tuned by random search followed by grid search.

## Results (6,508 unseen people)

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Baseline LightGBM | 0.50 | 0.878 | 0.785 | 0.677 | 0.727 | 0.933 |
| Tuned LightGBM | 0.50 | 0.878 | 0.789 | 0.677 | 0.728 | 0.933 |
| **Tuned LightGBM** | **0.38** | **0.871** | **0.708** | **0.790** | **0.747** | **0.933** |

- Always predicting "no" would give 75.9% accuracy
- Tuning the hyperparameters barely helped, while choosing a better threshold raised recall from 68% to 79%
- **Main drivers:** capital income, age, education and family status
- High earners are found less often among women (74%) than among men (80%), so the model should not be used for decisions about individuals

![Evaluation](images/evaluation.png)
![Feature importance](images/feature_importance.png)
![Income by category](images/categorical_features.png)

## Workflow

1. **Missing values** – kept as an "Unknown" category, because missing job data is itself informative
2. **EDA** – numeric distributions and income share by category
3. **Train/test split** – 80/20, stratified
4. **Feature engineering** – net capital income, rare countries grouped, native categorical columns
5. **Training** – default LightGBM as the baseline
6. **Tuning** – `RandomizedSearchCV` for exploration, then `GridSearchCV` around the best point
7. **Evaluation** – classification metrics, threshold choice, feature importance, comparison between men and women

## Run it

```bash
pip install -r requirements.txt
jupyter notebook notebooks/income_classification_lightgbm.ipynb
```

`data/adult_income.csv` is the U.S. Census "Adult" dataset.

**Tech stack:** Python, pandas, NumPy, SciPy, Matplotlib, seaborn, scikit-learn, LightGBM
