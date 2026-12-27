import os                                              # to create the artifacts folder
import joblib                                          # to save the best fitted model
import pandas as pd                                    # to build the results table
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from src.data_transformation import transform_data
from src.logger import logger
from src.exception import CustomException

ARTIFACT_DIR = "artifacts"
RANDOM_STATE = 42                                      # same seed every run, so results repeat
N_FOLDS = 5                                            # train is split into 5 parts for cross-validation

# the metrics we score each model on during cross-validation
SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
}


def get_models():
    # builds fresh copies of the 8 mandatory classifiers
    # a function (not a global dict) so the ensemble never shares objects with the single models
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(n_neighbors=7),
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=8, random_state=RANDOM_STATE),
        "SVM": SVC(kernel="rbf", C=1.0, random_state=RANDOM_STATE),
        "XGBoost": XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1,
                                 eval_metric="logloss", random_state=RANDOM_STATE),
        # voting: each model gives a probability and the average decides
        # SVM is left out because soft voting needs probabilities
        "Voting Ensemble": VotingClassifier(
            estimators=[
                ("lr", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
                ("nb", GaussianNB()),
                ("rf", RandomForestClassifier(n_estimators=200, max_depth=8, random_state=RANDOM_STATE)),
                ("xgb", XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1,
                                      eval_metric="logloss", random_state=RANDOM_STATE)),
            ],
            voting="soft",
        ),
    }


def score_on(model, X, y):
    # scores a fitted model on data it hasn't seen during training
    pred = model.predict(X)
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X)[:, 1]          # probability of Placed
    else:
        scores = model.decision_function(X)            # distance from the boundary, used by SVM
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, scores),
    }


def train_models():
    try:
        X_train, y_train, X_val, y_val, X_test, y_test, features = transform_data()

        # stratified folds keep the Placed/NotPlaced ratio the same in every fold
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

        models = get_models()
        rows = []
        fitted = {}

        for name, model in models.items():
            logger.info(f"Cross-validating {name}")
            # cross-validation: trains and scores on 5 different splits of train
            cv = cross_validate(model, X_train, y_train, cv=skf, scoring=SCORING)

            # fit once on all of train, then check on the validation set
            model.fit(X_train, y_train)
            fitted[name] = model
            val = score_on(model, X_val, y_val)

            rows.append({
                "model": name,
                "cv_accuracy": cv["test_accuracy"].mean(),
                "cv_precision": cv["test_precision"].mean(),
                "cv_recall": cv["test_recall"].mean(),
                "cv_f1": cv["test_f1"].mean(),
                "cv_roc_auc": cv["test_roc_auc"].mean(),
                "val_f1": val["f1"],
                "val_roc_auc": val["roc_auc"],
            })
            logger.info(f"{name} | CV F1 {cv['test_f1'].mean():.3f} | "
                        f"Val F1 {val['f1']:.3f} | Val ROC-AUC {val['roc_auc']:.3f}")

        # rank by cross-validated F1, the more reliable of the two checks
        results = pd.DataFrame(rows).sort_values("cv_f1", ascending=False).reset_index(drop=True)
        os.makedirs(ARTIFACT_DIR, exist_ok=True)
        results.to_csv(os.path.join(ARTIFACT_DIR, "model_results.csv"), index=False)

        best_name = results.iloc[0]["model"]
        joblib.dump(fitted[best_name], os.path.join(ARTIFACT_DIR, "best_model.pkl"))
        logger.info(f"Best model: {best_name}, saved to {ARTIFACT_DIR}/best_model.pkl")

        return results, best_name
    except Exception as e:
        logger.error(CustomException(e))
        raise


if __name__ == "__main__":
    results, best = train_models()
    print(results.round(3).to_string(index=False))
    print(f"\nBest model: {best}")