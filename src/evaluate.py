import os                                              # to build file paths
import joblib                                          # to load the saved models
import matplotlib.pyplot as plt                        # to draw and save charts
import pandas as pd                                    # to build the results table
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from src.model_training import get_models, score_on, ARTIFACT_DIR
from src.data_transformation import transform_data
from src.logger import logger
from src.exception import CustomException

ASSET_DIR = "assets"


def evaluate_models():
    try:
        os.makedirs(ASSET_DIR, exist_ok=True)

        # the test set is used only here, never for training or choosing models
        X_train, y_train, X_val, y_val, X_test, y_test, features = transform_data()

        # reload each model that was fitted in model_training
        # best_model.pkl holds only the winner, so we refit the others on train here
        models = get_models()
        rows = []
        fitted = {}
        for name, model in models.items():
            model.fit(X_train, y_train)
            fitted[name] = model
            scores = score_on(model, X_test, y_test)
            rows.append({"model": name, **{k: round(v, 3) for k, v in scores.items()}})
            logger.info(f"TEST {name} | F1 {scores['f1']:.3f} | ROC-AUC {scores['roc_auc']:.3f}")

        # ranked by test F1, shown next to the cross-validation ranking from training
        test_results = pd.DataFrame(rows).sort_values("f1", ascending=False).reset_index(drop=True)
        test_results.to_csv(os.path.join(ASSET_DIR, "test_results.csv"), index=False)

        # chart: test-set F1 and ROC-AUC for every model
        plot_df = test_results.set_index("model")[["f1", "roc_auc"]]
        ax = plot_df.plot(kind="barh", figsize=(10, 6))
        ax.set_title("Model comparison on test set")
        ax.set_xlabel("score")
        ax.set_xlim(0.5, 1.0)
        plt.tight_layout()
        plt.savefig(os.path.join(ASSET_DIR, "model_comparison.png"))
        plt.close()

        # confusion matrix for the best model, so you can see where it makes mistakes
        best_name = test_results.iloc[0]["model"]
        best = fitted[best_name]
        cm_display = ConfusionMatrixDisplay.from_estimator(
            best, X_test, y_test, display_labels=["NotPlaced", "Placed"], cmap="Blues")
        cm_display.ax_.set_title(f"Confusion matrix: {best_name} (test)")
        plt.tight_layout()
        plt.savefig(os.path.join(ASSET_DIR, "confusion_matrix_best.png"))
        plt.close()

        logger.info(f"Best on test: {best_name}, saved charts to {ASSET_DIR}/")
        return test_results
    except Exception as e:
        logger.error(CustomException(e))
        raise


if __name__ == "__main__":
    results = evaluate_models()
    print(results.to_string(index=False))