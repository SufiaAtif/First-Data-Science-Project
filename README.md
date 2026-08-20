# Student Depression Prediction

This is a machine learning project I made to predict whether a student is likely to be depressed, based on things like academic pressure, sleep, CGPA, financial stress, etc. I used the Student Depression Dataset from Kaggle.

The project has two parts:
1. Data cleaning + EDA + training a model (Random Forest)
2. A Streamlit web app where you can enter your own details and get a prediction

## Dataset

Used the "Student Depression Dataset" from Kaggle. It has student details like:
- Academic Pressure, Work Pressure, Financial Stress
- CGPA, Sleep Duration, Dietary Habits
- Study Satisfaction, Job Satisfaction
- Suicidal thoughts, Family history of mental illness
- Depression (this is the target column, 0 = not depressed, 1 = depressed)

## What I did

- Did some EDA (missing values, outliers using IQR, correlation heatmap, distributions, grouping by gender/city etc.)
- Fixed missing values in Financial Stress using median
- Removed some rows where the City column had garbage values (looked like data entry mistakes, names/degrees typed into city field)
- Created two new features: `Stress_Score` (sum of academic+work+financial stress) and `Satisfaction_Score` (study+job satisfaction combined)
- Encoded categorical columns:
  - LabelEncoder for binary columns (Gender, Suicidal thoughts, Family history)
  - One-hot encoding for Sleep Duration, Dietary Habits, Degree, City, Profession
- Scaled numeric features with StandardScaler
- Trained a Random Forest Classifier (300 trees, class_weight='balanced' since classes were a bit imbalanced)
- Checked feature importance to see which features mattered most
- Saved the model + scaler + encoders + feature list using joblib so I could load them later without retraining

## Files

- `sampleeda.py` – EDA + cleaning + training, all in one script
- `model_features.pkl.py` – regenerates the feature list pkl file
- `myapp.py` – the Streamlit app
- `rf_model.pkl` – trained model
- `scaler.pkl` – fitted scaler
- `encoders.pkl` – fitted label encoders (saved as a dict, one per column)
- `model_features.pkl` – list of columns the model expects, in order

## How to run it

1. Clone this repo
2. Install the requirements:
```
pip install pandas numpy scikit-learn matplotlib seaborn streamlit joblib
```
3. Make sure `Student Depression Dataset.csv` is in the same folder (get it from Kaggle, not included here)
4. To run the app:
```
streamlit run myapp.py
```

## App features

The app has 4 sections in the sidebar:
- **Introduction** – overview of the project
- **EDA** – dataset preview, stats, missing values, distributions, correlation heatmap
- **Model & Prediction** – enter your own details in the form and get a live prediction (Depressed / Not Depressed) with probability
- **Conclusion** – summary and future improvements

## Model performance

Random Forest gave decent accuracy on the test set (20% holdout, stratified split). Used classification report + confusion matrix to check precision/recall too, not just accuracy, since it's a health-related prediction and false negatives matter.

## Things I'd improve later

- Ask for City and Profession in the app form too (right now they're left blank/default)
- Try other models (XGBoost, Logistic Regression) and compare
- Deploy it properly online instead of running locally
- Add some mental health resources/helpline info in the app since it's a sensitive topic

## Disclaimer

This is a college/learning project, not a medical tool. It shouldn't be used to actually diagnose anyone. If you or someone you know is struggling, please reach out to an actual mental health professional or a helpline.
