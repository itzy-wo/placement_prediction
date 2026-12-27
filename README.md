# Campus Placement Predictor

A machine learning project that predicts whether a student will be placed in campus recruitment, based on academic scores, experience, and activities. It compares 8 classification algorithms, picks a model, and serves predictions through a Streamlit web app.

## Dataset

Campus Recruitment data (Hugging Face: `Krooz/Campus_Recruitment_CSV`), split into three files in `data/`:

| File | Rows |
|---|---|
| `train.csv` | 7,182 (after removing 43 duplicate rows) |
| `validation.csv` | 1,275 |
| `test.csv` | 1,500 |

**Features:** CGPA, Internships, Projects, Workshops/Certifications, AptitudeTestScore, SoftSkillsRating, ExtracurricularActivities, PlacementTraining, SSC_Marks, HSC_Marks

**Target:** PlacementStatus (Placed / NotPlaced)

The classes are about 58% NotPlaced and 42% Placed. Because of this, the project reports F1 and ROC-AUC alongside accuracy.

## Project Structure

```
placement_prediction/
├── data/                  # train, validation, test CSVs (not committed)
├── src/
│   ├── exception.py       # custom error reporting
│   ├── logger.py          # logging to file and terminal
│   ├── data_ingestion.py  # loads and encodes the CSVs
│   ├── data_transformation.py  # scales features, saves the scaler
│   ├── eda.py             # exploratory plots
│   ├── model_training.py  # cross-validates 8 models, saves the best
│   ├── evaluate.py        # final test-set scores and charts
│   └── predict_pipeline.py  # predicts for one student
├── artifacts/             # saved scaler and model (not committed)
├── assets/                # plots and screenshots
├── logs/                  # log files (not committed)
├── app.py                 # Streamlit web app
├── requirements.txt
├── setup.py
└── .gitignore
```

## Setup

Run these commands from the project root.

```powershell
python -m venv venv
.\venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e .
```

`pip install -e .` installs every library listed in `requirements.txt` into the virtual environment.

## How to Run

Run the steps in this order:

```powershell
python -m src.data_ingestion        # load and encode the data
python -m src.eda                   # make the plots in assets/
python -m src.data_transformation   # scale features, save the scaler
python -m src.model_training        # cross-validate the 8 models, save the best
python -m src.evaluate              # test-set scores and comparison charts
streamlit run app.py                # start the web app
```

## Results

### Cross-validation on training data (5 folds)

| Model | CV Accuracy | CV Precision | CV Recall | CV F1 | CV ROC-AUC |
|---|---|---|---|---|---|
| Voting Ensemble | 0.800 | 0.752 | 0.777 | **0.764** | 0.881 |
| Naive Bayes | 0.796 | 0.739 | 0.791 | 0.764 | 0.877 |
| Logistic Regression | 0.799 | 0.758 | 0.761 | 0.759 | 0.879 |
| Random Forest | 0.803 | 0.776 | 0.740 | 0.757 | 0.880 |
| SVM | 0.800 | 0.771 | 0.740 | 0.755 | 0.856 |
| XGBoost | 0.800 | 0.772 | 0.736 | 0.754 | 0.875 |
| KNN | 0.788 | 0.753 | 0.731 | 0.742 | 0.851 |
| Decision Tree | 0.781 | 0.743 | 0.730 | 0.735 | 0.853 |

### Final test set (1,500 unseen students)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Naive Bayes | 0.790 | 0.729 | **0.797** | **0.761** | 0.867 |
| Voting Ensemble | 0.791 | 0.739 | 0.778 | 0.758 | **0.869** |
| Logistic Regression | 0.791 | 0.753 | 0.749 | 0.751 | 0.868 |
| SVM | 0.788 | 0.751 | 0.741 | 0.746 | 0.843 |
| Random Forest | 0.785 | 0.750 | 0.733 | 0.742 | 0.866 |
| Decision Tree | 0.781 | 0.741 | 0.737 | 0.739 | 0.846 |
| XGBoost | 0.785 | **0.763** | 0.706 | 0.734 | 0.863 |
| KNN | 0.769 | 0.728 | 0.721 | 0.724 | 0.833 |

### Model choice

The top four models are close together, within about 0.01 F1, so no single model is clearly best. The saved model is the **Voting Ensemble**, chosen because it had the highest cross-validated F1. On the test set, Naive Bayes has the highest F1 and recall, and the Voting Ensemble has the highest ROC-AUC.

Scores on validation and test were close to cross-validation for every model, which means none of them overfit.

### Precision vs recall

The app predicts "Placed" when the probability is 50% or higher. Naive Bayes catches the most placed students (highest recall) but gives more false alarms. XGBoost is the most precise, but it misses more placed students.

## Charts

| Class balance | Model comparison |
|---|---|
| ![Class balance](assets/class_balance.png) | ![Model comparison](assets/model_comparison.png) |

![Confusion matrix](assets/confusion_matrix_best.png)

## Web App

![App screenshot](assets/app.png)

Start the app with `streamlit run app.py`, then enter a student's details and click the button to see the prediction and suggestions.

## Limitations

- The model predicts from past campus data. It is a guide, not a guarantee.
- The top models perform similarly, so the choice between them is not decisive.
- Scores are moderate (ROC-AUC around 0.87). Placement likely depends on factors not in this dataset.

## Author

AMRITA HARISH KUNDHER