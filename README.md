# Heart Disease Classification

Predicting whether a patient has heart disease from 13 clinical features (age, sex, chest pain type, max heart rate, etc.) using machine learning.

Built as Milestone Project 1 in the Zero to Mastery Machine Learning course (guided project).

## Data
Cleveland heart disease dataset from the UCI Machine Learning Repository: 303 patients, 13 features, 1 target (1 = heart disease, 0 = no heart disease).

## Approach
1. **Exploratory data analysis**: crosstabs, scatter plots, histograms and a correlation matrix
2. **Baseline models**: Logistic Regression, K-Nearest Neighbors, Random Forest
3. **Tuning**: KNN by hand, then RandomizedSearchCV and GridSearchCV
4. **Evaluation**: ROC curve, confusion matrix, classification report and 5-fold cross-validated metrics
5. **Feature importance**: from the Logistic Regression coefficients

## Results

Baseline test accuracy:

| Model | Accuracy |
|---|---|
| Logistic Regression | 88.5% |
| Random Forest | 83.6% |
| KNN | 68.9% |

Best model: **Logistic Regression** (`C ≈ 0.204`, `solver="liblinear"`, found with GridSearchCV)

5-fold cross-validated metrics:

| Metric | Score |
|---|---|
| Accuracy | 84.8% |
| Precision | 82.2% |
| Recall | 92.7% |
| F1 | 87.1% |

Most important features: `sex`, `thal`, `cp` (chest pain type), `ca` (major vessels), `exang` (exercise-induced angina) and `oldpeak`.

The project goal was 95% accuracy, which this model did not reach. Next steps would be scaling the features, trying more models (e.g. CatBoost, XGBoost) and collecting more data.

## Tools
Python, pandas, NumPy, Matplotlib, seaborn, scikit-learn, Jupyter