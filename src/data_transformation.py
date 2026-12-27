import os                                         # to create the artifacts folder
import joblib                                     # to save the fitted scaler to a file
import pandas as pd                               # to rebuild tables after scaling
from sklearn.preprocessing import StandardScaler  # puts each column on mean 0, spread 1
from src.data_ingestion import load_all, TARGET
from src.logger import logger
from src.exception import CustomException

ARTIFACT_DIR = "artifacts"                        # folder for saved objects
SCALER_PATH = os.path.join(ARTIFACT_DIR, "scaler.pkl")


def transform_data():
    try:
        # load the three splits already cleaned and encoded by data_ingestion
        train, validation, test = load_all()

        # split each table into inputs (X) and the answer (y)
        X_train, y_train = train.drop(columns=TARGET), train[TARGET]
        X_val, y_val = validation.drop(columns=TARGET), validation[TARGET]
        X_test, y_test = test.drop(columns=TARGET), test[TARGET]

        feature_names = X_train.columns.tolist()  # remember the column order

        scaler = StandardScaler()
        # learn mean and spread from train only, so no information leaks from val or test
        X_train_scaled = scaler.fit_transform(X_train)
        # apply the same numbers to val and test without refitting
        X_val_scaled = scaler.transform(X_val)
        X_test_scaled = scaler.transform(X_test)

        # put the arrays back into tables with the original column names
        X_train_scaled = pd.DataFrame(X_train_scaled, columns=feature_names)
        X_val_scaled = pd.DataFrame(X_val_scaled, columns=feature_names)
        X_test_scaled = pd.DataFrame(X_test_scaled, columns=feature_names)

        # save the fitted scaler so the app scales new students the same way
        os.makedirs(ARTIFACT_DIR, exist_ok=True)
        joblib.dump(scaler, SCALER_PATH)

        logger.info(f"Scaled features: {len(feature_names)} columns")
        logger.info(f"Train {X_train_scaled.shape}, validation {X_val_scaled.shape}, test {X_test_scaled.shape}")
        logger.info(f"Scaler saved to {SCALER_PATH}")

        return (X_train_scaled, y_train,
                X_val_scaled, y_val,
                X_test_scaled, y_test,
                feature_names)
    except Exception as e:
        logger.error(CustomException(e))
        raise


if __name__ == "__main__":
    X_train, y_train, X_val, y_val, X_test, y_test, features = transform_data()
    print("Features:", features)
    # train should show mean close to 0 and std close to 1 for every column
    print(X_train.agg(["mean", "std"]).round(2).to_string())