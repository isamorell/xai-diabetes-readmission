# Explainable AI for Predicting 30-Day Hospital Readmission in Patients with Diabetes

An end-to-end Explainable AI (XAI) case study that predicts 30-day hospital readmission among diabetic patients. It compares Logistic Regression and XGBoost, applies XAI techniques (SHAP, LIME, PDP/ICE/ALE and counterfactuals) to understand their predictions, and evaluates how reliable those explanations are (deletion curves, ROAR, sanity checks, stability tests).

This project was developed for the Explainable AI course at Universidad Pontificia Comillas (ICAI).

📄 **Full report:** [`XAI_Diabetes_Readmission_Report.pdf`](XAI_Diabetes_Readmission_Report.pdf)

## Dataset

[Diabetes 130-US Hospitals for Years 1999–2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) (UCI Machine Learning Repository), with 101,766 hospital encounters and 50 features.

The data is downloaded automatically through the [`ucimlrepo`](https://github.com/uci-ml-repo/ucimlrepo) library, so no manual download is needed. It can also be downloaded manually from the link above.

## Repository Structure

```
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb
│   ├── 02_model_training_and_evaluation.ipynb
│   ├── 03_model_explanations.ipynb
│   └── 04_evaluation_of_explanations.ipynb
├── src/
│   ├── constants.py
│   ├── data.py
│   ├── evaluate.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── utils.py
│   └── visualization.py
├── models/                  # trained models are saved here
├── pyproject.toml
└── XAI_Diabetes_Readmission_Report.pdf
```

## Getting Started

**1. Set up the environment** (requires [uv](https://docs.astral.sh/uv/)):

```bash
uv sync
```

**2. Train the models.** This trains Logistic Regression and XGBoost and saves them to `models/`:

```bash
uv run python -m src.train
```

**3. Run the notebooks** in order:

| Notebook | Contents |
|---|---|
| `01_exploratory_data_analysis.ipynb` | Data exploration, preprocessing decisions, leakage prevention |
| `02_model_training_and_evaluation.ipynb` | Model selection, hyperparameters, overfitting checks, final performance |
| `03_model_explanations.ipynb` | Global, local and counterfactual explanations; fairness analysis |
| `04_evaluation_of_explanations.ipynb` | Faithfulness, sanity checks, stability and counterfactual quality |

All notebooks are commented to explain the key steps and results. For the reasoning behind the preprocessing, model choice and hyperparameters, see the report or notebooks 01 and 02.

## Implementation Notes

- The XGBoost model is trained on sparse data, but SHAP requires dense matrices. The explanation code converts the data to dense format before computing SHAP values.
- A fixed random seed (`42`) is used throughout for reproducibility.

## Declaration of Originality and AI Use

- The research questions that guide the explanation analysis are my own.
- I wrote the code for the data processing, modelling and explanations myself.
- Claude (Anthropic) was used to review that code and to write the visualisation code following my instructions.
- ChatGPT (OpenAI) helped identify the sparse vs. dense matrix incompatibility between XGBoost and SHAP.
- The analysis, interpretation and report are my own work.

## References

- Clore, J., Cios, K., DeShazo, J., Strack, B. (2014). *Diabetes 130-US Hospitals for Years 1999–2008*. UCI Machine Learning Repository. https://doi.org/10.24432/C5230J
