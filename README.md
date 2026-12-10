Knee Osteoarthritis Progression Prediction – Machine Learning

1. Project Overview

This project uses Machine Learning to predict the progression of Knee Osteoarthritis (OA) over a 48-month period.

The model uses clinical and X-ray-related patient information to predict whether the patient’s Kellgren-Lawrence (KL) grade will increase during the follow-up period.

2. Selected Machine Learning Algorithm

Random Forest Classifier

Three approaches were experimentally compared:

* Random Forest
* XGBoost
* Ensemble (Random Forest + XGBoost)

Random Forest was selected as the final model based on its overall evaluation performance.

3. Input Features

The model uses five input features:

Feature	Description
V00AGE	Patient age
P01BMI	Body Mass Index
P01HEIGHT	Patient height
P01WEIGHT	Patient weight
xrkl_baseline	Baseline KL grade

4. Prediction Target

The target variable is progression.

* 0 – No increase in KL grade.
* 1 – Increase in KL grade over 48 months.

5. Model Performance

Evaluation Metric	Random Forest
Accuracy	63.22%
Precision	23.42%
Recall	58.82%
F1-score	33.51%
ROC-AUC	0.6422
PR-AUC	0.2442

Note: These are exploratory test-set results and require independent validation before being treated as final performance estimates.

6. Project Structure

knee-osteoarthritis-ml/
│
├── models/
│   └── knee_oa_progression_rf.joblib
│
├── notebooks/
│   └── 01_data_exploration.ipynb
│
├── src/
│
├── requirements.txt
├── README.md
└── .gitignore

7. Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Random Forest
* Joblib
* Jupyter Notebook

8. Installation

Clone the repository:

git clone YOUR_GITHUB_REPOSITORY_URL
cd knee-osteoarthritis-ml

Install the required libraries:

pip install -r requirements.txt

9. Loading the Trained Model

The trained Random Forest model is saved in Joblib format.

import joblib
bundle = joblib.load("models/knee_oa_progression_rf.joblib")
model = bundle["model"]
threshold = bundle["threshold"]
features = bundle["features"]
print("Random Forest model loaded successfully")

10. Making Predictions

The model requires five input features.

import pandas as pd
patient = pd.DataFrame([{
    "V00AGE": 65,
    "P01BMI": 28.5,
    "P01HEIGHT": 165,
    "P01WEIGHT": 78,
    "xrkl_baseline": 2
}])
patient = patient[features]
probability = model.predict_proba(patient)[0][1]
prediction = int(probability >= threshold)
print("Progression probability:", probability)
print("Predicted progression:", prediction)

The patient values above are illustrative examples, not actual patient data.

11. Integration with the Main Application

The trained Random Forest model can be integrated into the main Knee Osteoarthritis web application.

Integration steps:

1. Load the saved Joblib model.
2. Collect the five required patient inputs.
3. Pass the inputs to the model.
4. Generate the progression probability.
5. Apply the saved classification threshold.
6. Display the prediction in the web application.

The saved pipeline includes preprocessing steps used during model training.

12. Disclaimer

This project is developed for academic and research purposes. Predictions are not medical diagnoses and should not replace professional medical evaluation.