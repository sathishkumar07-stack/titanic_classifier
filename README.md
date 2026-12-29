# First Machine Learning Classifier: Titanic Survival

InternCircle Data Science & AI, Project 04, by Sathish Kumar S.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sathishkumar07-stack/titanic-classifier/blob/main/titanic_classifier.ipynb)

## The prediction
Predict whether a Titanic passenger survived from their ticket class, sex, age and fare. `survived` is the target; the other four columns are features.

## What the notebook does
| Step | What happens |
|---|---|
| Prepare | Keep 5 columns, drop missing values, turn `sex` into 0 and 1 |
| Split | `train_test_split` with `test_size=0.2`, `random_state=42`, `stratify=y` |
| Baselines | Always guess the most common outcome, and a simple rule (women survive, men do not) |
| Train | `DecisionTreeClassifier(max_depth=4, random_state=42)` on the training data only |
| Evaluate | Accuracy, confusion matrix (explained), precision, recall, F1 and MSE on the unseen test set |
| Overfitting | Depths 1 to 12 compared on training, test and cross-validation accuracy |
| Stability | 5 different stratified splits |
| Importance | `feature_importances_`, the learned rules and a drawing of the tree |
| Robustness | Fill missing ages (training medians only) instead of dropping rows |
| Part B | Linear Regression predicting ticket price, evaluated with MSE, RMSE, MAE and R-squared |
| Checks | Ten automatic checks (no train/test overlap, repeatable results and more) |
| Write-up | `results_summary.md` with results and honest limitations, written from the numbers |

## How to run
- **Google Colab:** open `titanic_classifier.ipynb` and choose **Runtime, Run all**. It loads the data itself and creates `results_summary.md`.
- **Locally:** `pip install -r requirements.txt`, then `jupyter notebook titanic_classifier.ipynb`.

## Tools
Python, pandas, NumPy, scikit-learn, seaborn, matplotlib
