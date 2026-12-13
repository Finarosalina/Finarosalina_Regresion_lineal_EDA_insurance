# Medical Insurance Cost Prediction — EDA & Linear Regression

Predicting annual medical insurance charges from demographic and lifestyle variables, with an exploratory data analysis (EDA) and a linear regression baseline.

Project completed as part of the 4Geeks Academy Data Science bootcamp (2025).

## Dataset

- Source: [`medical_insurance_cost.csv`](https://raw.githubusercontent.com/4GeeksAcademy/linear-regression-project-tutorial/main/medical_insurance_cost.csv) (4Geeks Academy)
- 1,338 records, 7 variables: `age`, `sex`, `bmi`, `children`, `smoker`, `region`, and the target `charges` (annual medical cost)

## Workflow

1. **Data cleaning**: removed 1 duplicate row.
2. **Univariate analysis**: distributions and boxplots of all variables. `charges` is strongly right-skewed (most values below 15,000, with a long tail up to ~63,000).
3. **Outlier handling**
   - BMI: removed extreme values (BMI ≥ 47) after checking their effect on `charges`.
   - Charges: compared IQR limits at 1.5×IQR (too aggressive: it would remove most smokers) and 3×IQR. Kept the 3×IQR cut-off (charges < 52,184).
4. **Multivariate analysis**: correlation heatmaps and categorical vs. target plots.
   - Smoking status is by far the strongest driver of cost, for both men and women.
   - Age shows a clear positive correlation; BMI a weaker one.
   - Sex, region and number of children show negligible correlation.
5. **Feature selection**: `age`, `bmi`, `smoker`.
6. **Modelling**: 80/20 train/test split, Min-Max scaling of numeric features, `LinearRegression` (scikit-learn).

## Results

| Metric | Test set |
|---|---|
| R² | 0.76 |
| RMSE | ≈ 5,750 |

Adding `sex` or `children` made the model worse, so they were dropped.

Note on coefficients: `pd.factorize` encodes categories by order of appearance, so in this dataset `smoker = yes → 0` and `no → 1`. The negative coefficient for `smoker_n` therefore means that non-smokers have charges roughly 23,000 lower, consistent with the EDA.

## Possible improvements

- Encode `smoker` explicitly (yes = 1) for easier interpretation.
- Add a smoker × BMI interaction term.
- Try non-linear models (decision trees, gradient boosting) and cross-validation.

## Tech stack

Python · pandas · NumPy · matplotlib · seaborn · scikit-learn · Jupyter

## Repository structure

```
data/
  raw/              # original dataset
  interim/          # intermediate data
  processed/        # cleaned dataset (ds_minimo.csv)
models/
src/
  explore.ipynb     # EDA and model
  app.py            # code exported from the notebook
  utils.py          # helper functions
requirements.txt
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook src/explore.ipynb
```

Built on the 4Geeks Academy data science project template.

## Author

María Pais Fajin — [GitHub](https://github.com/Finarosalina) · [LinkedIn](https://www.linkedin.com/in/maria-pais-fajin)
