from pathlib import Path
import joblib

MODELS_DIR = Path("models")

def save_models(logreg, xgb, preprocessor, threshold_lr, threshold_xgb, models_dir: Path = MODELS_DIR):
    models_dir.mkdir(parents=True, exist_ok=True)
    thresholds = {
        "logistic_regression": threshold_lr,
        "xgboost": threshold_xgb,
    }

    joblib.dump(logreg, models_dir / "logistic_regression.joblib")
    joblib.dump(xgb, models_dir / "xgboost.joblib")
    joblib.dump(preprocessor, models_dir / "preprocessor.joblib")
    joblib.dump(thresholds, models_dir / "thresholds.joblib")
    
def load_models(models_dir: Path = MODELS_DIR):
    logreg = joblib.load(models_dir / "logistic_regression.joblib")
    xgb = joblib.load(models_dir / "xgboost.joblib")
    preprocessor = joblib.load(models_dir / "preprocessor.joblib")
    thresholds = joblib.load(models_dir / "thresholds.joblib")
    
    return logreg, xgb, preprocessor, thresholds