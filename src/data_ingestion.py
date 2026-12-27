import pandas as pd                          # to read and reshape the CSVs
from src.logger import logger
from src.exception import CustomException

TARGET = "PlacementStatus"
YES_NO_COLS = ["ExtracurricularActivities", "PlacementTraining"]


def load_data(split: str) -> pd.DataFrame:
    # loads one split ("train", "validation" or "test") from data/
    try:
        df = pd.read_csv(f"data/{split}.csv")

        # rename the column with a slash so it works as a plain Python name
        df = df.rename(columns={"Workshops/Certifications": "Workshops_Certifications"})

        # turn Yes/No into 1/0
        for col in YES_NO_COLS:
            df[col] = df[col].map({"Yes": 1, "No": 0})

        # turn the target into 1/0
        df[TARGET] = df[TARGET].map({"Placed": 1, "NotPlaced": 0})

        # any value that didn't match the maps above becomes NaN, so this also catches odd labels
        missing = int(df.isnull().sum().sum())
        duplicates = int(df.duplicated().sum())
        if split == "train":
             df = df.drop_duplicates()

        logger.info(f"{split}: shape {df.shape}, missing {missing}, duplicates {duplicates}")
        logger.info(f"{split} class balance: {df[TARGET].value_counts().to_dict()}")
        return df
    except Exception as e:
        logger.error(CustomException(e))
        raise


def load_all():
    # returns the three splits in the order the rest of the pipeline expects
    return load_data("train"), load_data("validation"), load_data("test")


if __name__ == "__main__":
    train, validation, test = load_all()
    print(train.head())
