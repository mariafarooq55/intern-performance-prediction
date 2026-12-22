# Intern Performance Prediction System

## Project Overview

The Intern Performance Prediction System is a Machine Learning-based application that predicts intern performance using task completion, feedback ratings, attendance records, and completion time.

The system uses regression algorithms to estimate an intern's performance score and classify their predicted performance.

## Objectives

- Predict intern performance using Machine Learning.
- Analyze task completion and attendance.
- Evaluate feedback ratings.
- Identify interns who may excel or need additional support.
- Compare different regression models.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn
- Streamlit

## Machine Learning Models

1. Random Forest Regressor
2. XGBoost Regressor

## Model Evaluation

| Model         |  MAE |   MSE | RMSE | R2 Score |
| ------------- | ---: | ----: | ---: | -------: |
| Random Forest | 3.07 | 13.49 | 3.67 |   0.9398 |
| XGBoost       | 2.83 | 11.20 | 3.35 |   0.9500 |

XGBoost achieved better results on the current test split.

## Dataset Features

- Department
- Total Tasks
- Completed Tasks
- Average Completion Time
- Feedback Rating
- Total Working Days
- Present Days
- Completion Rate
- Attendance Rate

Target Variable: Performance Score

## Application Features

- Interactive Streamlit dashboard
- Dataset overview and statistics
- Department-wise performance analysis
- Performance distribution chart
- Intern performance prediction
- Performance score and category display

## Project Structure

```text
intern_performance_prediction/
│
├── app.py
├── generate_dataset.py
├── eda.py
├── preprocessing.py
├── train_model.py
├── train_xgboost.py
├── model_comparison.py
│
├── intern_performance_dataset.csv
├── processed_intern_dataset.csv
├── random_forest_model.pkl
├── xgboost_model.pkl
├── model_comparison_results.csv
├── model_comparison.png
│
├── requirements.txt
└── README.md
```

## How to Run the Project

### 1. Clone or download the project.

### 2. Create a virtual environment.

```bash
python -m venv venv
```

### 3. Activate the environment.

Windows Git Bash:

```bash
source venv/Scripts/activate
```

### 4. Install dependencies.

```bash
pip install -r requirements.txt
```

### 5. Run the application.

```bash
python -m streamlit run app.py
```

## Important Note

This project currently uses a synthetically generated dataset of 500 interns. Therefore, the model evaluation results demonstrate performance on this generated dataset and do not establish real-world predictive accuracy.

## Conclusion

The project demonstrates how Machine Learning regression algorithms can be used to estimate intern performance based on task completion, feedback, and attendance information through an interactive web application.
