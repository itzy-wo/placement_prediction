import joblib                                          # to load the saved scaler and model
import pandas as pd                                    # to build a one-row table of inputs
from src.logger import logger
from src.exception import CustomException

SCALER_PATH = "artifacts/scaler.pkl"
MODEL_PATH = "artifacts/best_model.pkl"

# the exact column order the scaler and model were trained on
FEATURES = [
    "CGPA", "Internships", "Projects", "Workshops_Certifications",
    "AptitudeTestScore", "SoftSkillsRating", "ExtracurricularActivities",
    "PlacementTraining", "SSC_Marks", "HSC_Marks",
]


def load_artifacts():
    # loads the scaler and model once, so repeated predictions don't reload from disk
    try:
        scaler = joblib.load(SCALER_PATH)
        model = joblib.load(MODEL_PATH)
        return scaler, model
    except Exception as e:
        logger.error(CustomException(e))
        raise


def predict_student(student: dict, scaler=None, model=None):
    # student is a dict using the same names as the CSV, with Yes/No already turned into 1/0
    # returns (label, probability of being placed)
    try:
        if scaler is None or model is None:
            scaler, model = load_artifacts()

        # build a one-row table with the columns in the right order
        row = pd.DataFrame([student])[FEATURES]

        # same scaling as training: the scaler learned its numbers from train only
        X = pd.DataFrame(scaler.transform(row), columns=FEATURES)  # keep column names so models don't warn

        probability = float(model.predict_proba(X)[0, 1])
        label = "Placed" if probability >= 0.5 else "NotPlaced"

        logger.info(f"Prediction: {label} ({probability:.2f})")
        return label, probability
    except Exception as e:
        logger.error(CustomException(e))
        raise


if __name__ == "__main__":
    # example student to test the pipeline end to end
    example = {
        "CGPA": 8.2,
        "Internships": 2,
        "Projects": 3,
        "Workshops_Certifications": 2,
        "AptitudeTestScore": 85,
        "SoftSkillsRating": 4.5,
        "ExtracurricularActivities": 1,
        "PlacementTraining": 1,
        "SSC_Marks": 75,
        "HSC_Marks": 80,
    }
    label, prob = predict_student(example)
    print(f"Prediction: {label}, probability placed: {prob:.2f}")