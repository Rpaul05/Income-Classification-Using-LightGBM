# 💰 Income Classification using LightGBM

A supervised machine learning project that predicts whether an individual earns **more than $50,000 annually** using demographic, educational, employment, and financial information from the U.S. Census Adult Income dataset.

The project uses **LightGBM (Light Gradient Boosting Machine)**, a gradient boosting framework designed for efficient and high-performance classification.

The model is trained to distinguish between individuals earning more than $50,000 and those earning $50,000 or less. Its hyperparameters are optimized using a combination of `RandomizedSearchCV` and `GridSearchCV`, followed by classification threshold optimization to improve the identification of higher-income individuals.

Beyond predictive performance, the project also examines feature importance, income distribution across demographic categories, and differences in model-related outcomes between men and women.

---

## 📊 Model Performance

The models were evaluated on **6,508 unseen individuals** from the test dataset.

### Model Comparison

| Model | Classification Threshold | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Baseline LightGBM | 0.50 | 0.878 | 0.785 | 0.677 | 0.727 | 0.933 |
| Tuned LightGBM | 0.50 | 0.878 | 0.789 | 0.677 | 0.728 | 0.933 |
| **Tuned LightGBM** | **0.38** | **0.871** | **0.708** | **0.790** | **0.747** | **0.933** |

### Understanding the Results

The tuned LightGBM model with a classification threshold of 0.38 achieves:

- **Accuracy:** 87.1%
- **Precision:** 70.8%
- **Recall:** 79.0%
- **F1 Score:** 74.7%
- **ROC-AUC:** 93.3%

The ROC-AUC of 0.933 indicates that the model has strong ability to distinguish between the two income classes.

### Key Findings

- The baseline LightGBM model achieves an accuracy of 87.8% at the default threshold of 0.50.
- Hyperparameter tuning produces only a marginal improvement in precision and F1 score at the default threshold.
- Reducing the classification threshold from 0.50 to 0.38 increases recall from **67.7% to 79.0%**.
- The lower threshold identifies a larger proportion of individuals belonging to the higher-income class, although precision decreases.
- The F1 score improves from 0.728 to **0.747**, providing a better balance between precision and recall.
- Capital income, age, education, and family status are among the main model drivers.
- The model's reported high-income proportions differ between men and women, highlighting the importance of examining demographic disparities.

### Baseline Comparison

Always predicting the majority class, which is the income category of $50,000 or less, would produce an accuracy of **75.9%**.

The LightGBM model achieves substantially higher accuracy than this simple baseline.

However, accuracy alone does not fully describe classification performance, particularly when the target classes are imbalanced. Precision, recall, F1 score, and ROC-AUC provide additional information about the model's behaviour.

---

## 📈 Visualizations

The project includes visualizations to understand model performance, identify influential features, and explore income patterns across different demographic categories.

### 1. Model Evaluation

Evaluates the classification model using different performance metrics and examines the effect of classification threshold selection.

![Model Evaluation](images/evaluation.png)

### 2. Feature Importance

Displays the features that contribute most to the trained LightGBM model's predictions.

![Feature Importance](images/feature_importance.png)

### 3. Income Distribution Across Categories

Explores the distribution of income across categorical demographic and employment-related features.

![Income by Category](images/categorical_features.png)

---

## 🧠 Understanding LightGBM

LightGBM stands for **Light Gradient Boosting Machine**.

It is a gradient boosting framework that builds an ensemble of decision trees sequentially, with each new tree attempting to improve the predictions made by the existing ensemble.

Unlike a single decision tree, which makes predictions using one tree structure, LightGBM combines the predictions of multiple trees.

### How LightGBM Works

1. The algorithm begins with an initial prediction.
2. It calculates the errors or gradients associated with the current predictions.
3. A new decision tree is trained to improve the existing predictions.
4. The new tree's contribution is added to the ensemble.
5. The process continues for the specified number of boosting iterations.
6. The final prediction is obtained by combining the contributions of the trained trees.

### Why LightGBM?

LightGBM is particularly useful for structured and tabular datasets.

Some of its important characteristics include:

- Gradient boosting-based learning.
- Efficient training on structured datasets.
- Support for categorical features.
- Ability to capture nonlinear relationships.
- Ability to model interactions between features.
- Support for regularization and several hyperparameters for controlling model complexity.

In this project, LightGBM is used to learn patterns between individual characteristics and income categories.

---

## 🎯 Classification Threshold Optimization

A classification model generally produces a probability rather than directly returning a final class label.

For binary classification, the predicted probability can be converted into a class using a decision threshold.

The default threshold is commonly set to 0.50.

For this project, the default threshold is compared with a lower threshold of 0.38.

### Default Threshold: 0.50

At the default threshold:

- Accuracy: 87.8%
- Precision: 78.9%
- Recall: 67.7%
- F1 Score: 72.8%

### Optimized Threshold: 0.38

At the optimized threshold:

- Accuracy: 87.1%
- Precision: 70.8%
- Recall: 79.0%
- F1 Score: 74.7%

### Why Does the Threshold Matter?

A lower threshold makes the classifier more willing to predict the positive class.

In this project, the positive class represents individuals earning more than $50,000 annually.

Reducing the threshold from 0.50 to 0.38:

- Increases recall.
- Reduces precision.
- Slightly reduces accuracy.
- Improves the F1 score.

This demonstrates that model performance depends not only on the algorithm and its hyperparameters but also on the decision threshold used to convert predicted probabilities into class labels.

### Classification Metrics

**Accuracy**

Measures the proportion of all predictions that are correct.

\[
Accuracy = \frac{TP+TN}{TP+TN+FP+FN}
\]

**Precision**

Measures the proportion of predicted high-income individuals who actually belong to the high-income class.

\[
Precision = \frac{TP}{TP+FP}
\]

**Recall**

Measures the proportion of actual high-income individuals correctly identified by the model.

\[
Recall = \frac{TP}{TP+FN}
\]

**F1 Score**

Represents the harmonic mean of precision and recall.

\[
F1 = 2 \times \frac{Precision \times Recall}{Precision+Recall}
\]

**ROC-AUC**

Measures the model's ability to distinguish between the positive and negative classes across different classification thresholds.

A higher ROC-AUC generally indicates better class discrimination.

---

## ⚙️ Project Workflow

The project follows a structured machine learning pipeline, starting with data preparation and exploratory analysis and ending with model evaluation and demographic analysis.

### 1. Handling Missing Values

Missing values are retained as an explicit **"Unknown"** category instead of simply removing the affected records.

This approach is useful because missing employment-related information may itself contain meaningful patterns.

It also allows the model to learn how records with unknown categorical information relate to the target variable.

### 2. Exploratory Data Analysis (EDA)

Performed exploratory analysis to understand the dataset and identify relationships between input features and income categories.

The analysis includes:

- Distribution of numerical features.
- Income distribution across categorical variables.
- Relationship between age and income.
- Education and income patterns.
- Employment-related characteristics.
- Family and demographic information.
- Distribution of the target variable.

### 3. Train-Test Split

- Divided the dataset using an 80:20 ratio.
- Applied stratified sampling to preserve the target class distribution.
- Used the training portion for model development and hyperparameter optimization.
- Reserved the test portion for final evaluation.

The final evaluation was performed on 6,508 unseen individuals.

### 4. Feature Engineering

Created and transformed features to improve the representation of individual financial and demographic characteristics.

The feature engineering process included:

- **Net Capital Income:** Derived from capital gain and capital loss information.
- **Rare Country Grouping:** Grouped less frequent country categories to manage high-cardinality categorical data.
- **Native Categorical Features:** Preserved categorical variables in a form suitable for LightGBM's categorical feature handling.

### 5. Baseline Model Training

Trained a default LightGBM classifier to establish baseline performance.

The baseline model provides a reference point for evaluating whether hyperparameter tuning improves predictive performance.

### 6. Hyperparameter Optimization

Applied a two-stage hyperparameter tuning strategy.

**Stage 1: Randomized Search**

Used `RandomizedSearchCV` to explore different combinations of LightGBM hyperparameters.

Randomized search helps explore a broader parameter space without exhaustively evaluating every possible combination.

**Stage 2: Grid Search**

Applied `GridSearchCV` around the best-performing region identified during randomized search.

This provides a more focused search for a suitable hyperparameter configuration.

The tuned model was then compared against the baseline model.

### 7. Classification Threshold Selection

Evaluated model predictions at different classification thresholds.

Compared the default threshold of 0.50 with the selected threshold of 0.38.

The selected threshold improves recall and F1 score, demonstrating the importance of threshold optimization for imbalanced classification problems.

### 8. Model Evaluation

Evaluated the model using multiple classification metrics:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC

The evaluation compares baseline LightGBM, tuned LightGBM at the default threshold, and tuned LightGBM at the selected threshold.

### 9. Feature Importance Analysis

Examined LightGBM feature importance to identify the variables that contribute most to the model's predictions.

The main identified drivers include:

- Capital income.
- Age.
- Education.
- Family status.

Feature importance describes the model's use of input variables. It does not establish that these variables cause an individual to earn a particular income.

### 10. Demographic Analysis

Compared high-income patterns between men and women.

The reported proportions of high earners are:

| Group | Reported High-Income Proportion |
|---|---:|
| Men | 80% |
| Women | 74% |

This difference highlights the importance of examining potential demographic disparities in income classification.

These figures describe patterns in the dataset and should not be interpreted as evidence of an individual's earning potential.

---

## 🗂️ Project Structure

The repository is organized into the following components:

```text
Income-Classification-Using-LightGBM/
│
├── data/
│   └── adult_income.csv
│
├── notebooks/
│   └── income_classification_lightgbm.ipynb
│
├── images/
│   ├── evaluation.png
│   ├── feature_importance.png
│   └── categorical_features.png
│
├── requirements.txt
│
└── README.md
