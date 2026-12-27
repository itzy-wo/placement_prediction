import os                                     # to create the assets folder
import matplotlib.pyplot as plt               # to draw and save plots
import seaborn as sns                         # for the heatmap and count plot
from src.data_ingestion import load_data, TARGET
from src.logger import logger
from src.exception import CustomException
import logging
logging.getLogger("matplotlib.category").setLevel(logging.WARNING)  # hide harmless unit-type notices

ASSET_DIR = "assets"                          # where plots are saved


def run_eda():
    try:
        os.makedirs(ASSET_DIR, exist_ok=True)
        # EDA looks at the raw training data, before any scaling, so plots show real values
        df = load_data("train")
        df["outcome"] = df[TARGET].map({0: "NotPlaced", 1: "Placed"})
        # 1. class balance: how many students were placed vs not
        plt.figure(figsize=(6, 4))
        sns.countplot(x=TARGET, data=df)
        plt.title("Placement status (train)")
        plt.xticks([0, 1], ["NotPlaced", "Placed"])
        plt.tight_layout()
        plt.savefig(os.path.join(ASSET_DIR, "class_balance.png"))
        plt.close()

        # 2. missing values per column (all zero here, but the plot proves it)
        plt.figure(figsize=(10, 5))
        df.isnull().mean().mul(100).sort_values().plot(kind="barh")
        plt.title("Missing values (%)")
        plt.tight_layout()
        plt.savefig(os.path.join(ASSET_DIR, "missing_values.png"))
        plt.close()

        # 3. distributions: one histogram per numeric column
        df.hist(figsize=(14, 10), bins=30)
        plt.tight_layout()
        plt.savefig(os.path.join(ASSET_DIR, "distributions.png"))
        plt.close()

                # 5. box plot per feature split by outcome: shows which features separate the two groups
        features = [c for c in df.columns if c not in (TARGET, "outcome")]
        fig, axes = plt.subplots(2, 5, figsize=(18, 8))
        for ax, col in zip(axes.flat, features):
            sns.boxplot(x="outcome", y=col, data=df, ax=ax,
                        order=["NotPlaced", "Placed"])
            ax.set_xlabel("")
        plt.suptitle("Feature values by placement outcome")
        plt.tight_layout()
        plt.savefig(os.path.join(ASSET_DIR, "features_by_outcome.png"))
        plt.close()

        # 5. box plot per feature split by outcome: shows which features separate the two groups
        features = [c for c in df.columns if c != TARGET]
        fig, axes = plt.subplots(2, 5, figsize=(18, 8))
        for ax, col in zip(axes.flat, features):
            sns.boxplot(x=TARGET, y=col, data=df, ax=ax)
            ax.set_xticks([0, 1], ["NotPlaced", "Placed"])
            ax.set_xlabel("")
        plt.suptitle("Feature values by placement outcome")
        plt.tight_layout()
        plt.savefig(os.path.join(ASSET_DIR, "features_by_outcome.png"))
        plt.close()

        logger.info(f"EDA plots saved to {ASSET_DIR}/")
    except Exception as e:
        logger.error(CustomException(e))
        raise


if __name__ == "__main__":
    run_eda()