
import streamlit as st
import pandas as pd
import pickle

# ---------------- LOAD FILES ----------------

with open("xgboost_model.pkl", "rb") as file:
    model = pickle.load(file)

data = pd.read_csv("intern_performance_dataset.csv")

# ---------------- PAGE SETTINGS ----------------

st.set_page_config(
    page_title="Intern Performance Dashboard",
    page_icon="📊",
    layout="wide"
)

# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>
.main {
    background-color: #f7f9fc;
}
.block-container {
    padding-top: 2rem;
}
h1 {
    color: #17365d;
}
div[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e5eaf0;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------

st.title("📊 Intern Performance Prediction System")
st.write(
    "An AI-powered dashboard to analyze and predict intern performance."
)

st.divider()

# ---------------- DATASET OVERVIEW ----------------

st.subheader("📈 Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Interns", len(data))

with col2:
    st.metric("Departments", data["Department"].nunique())

with col3:
    st.metric(
        "Average Performance",
        f'{data["Performance_Score"].mean():.2f}'
    )

with col4:
    st.metric(
        "Average Attendance",
        f'{data["Attendance_Rate"].mean():.1f}%'
    )

st.divider()

# ---------------- CHARTS ----------------

st.subheader("📊 Performance Analytics")

chart1, chart2 = st.columns(2)

with chart1:
    st.write("**Average Performance by Department**")

    department_data = (
        data.groupby("Department")["Performance_Score"]
        .mean()
        .sort_values(ascending=False)
    )

    st.bar_chart(department_data)

with chart2:
    st.write("**Performance Score Distribution**")

    st.hist_chart if False else None
    histogram_data = data["Performance_Score"]
    st.bar_chart(
        histogram_data.value_counts(
            bins=10, sort=False
        ).sort_index()
    )

st.divider()

# ---------------- PREDICTION SECTION ----------------

st.subheader("🔮 Predict Intern Performance")

st.write("Enter the intern's information below.")

department_mapping = {
    "Finance": 0,
    "HR": 1,
    "IT": 2,
    "Marketing": 3,
    "Sales": 4
}

with st.sidebar:
    st.title("📝 Intern Details")
    st.write("Enter the details for prediction.")

    department = st.selectbox(
        "Department",
        list(department_mapping.keys())
    )

    total_tasks = st.number_input(
        "Total Tasks",
        min_value=1,
        max_value=100,
        value=20
    )

    completed_tasks = st.number_input(
        "Completed Tasks",
        min_value=0,
        max_value=100,
        value=18
    )

    avg_time = st.number_input(
        "Average Completion Time (Hours)",
        min_value=0.1,
        max_value=12.0,
        value=4.5
    )

    feedback = st.slider(
        "Feedback Rating",
        1.0, 5.0, 4.0, 0.1
    )

    total_days = st.number_input(
        "Total Working Days",
        min_value=1,
        max_value=31,
        value=30
    )

    present_days = st.number_input(
        "Present Days",
        min_value=0,
        max_value=31,
        value=27
    )

    predict_button = st.button(
        "Predict Performance",
        type="primary",
        use_container_width=True
    )

# ---------------- VALIDATION ----------------

if completed_tasks > total_tasks:
    st.error("Completed tasks cannot exceed total tasks.")

elif present_days > total_days:
    st.error("Present days cannot exceed total working days.")

elif predict_button:

    completion_rate = (
        completed_tasks / total_tasks
    ) * 100

    attendance_rate = (
        present_days / total_days
    ) * 100

    input_data = pd.DataFrame([{
        "Department": department_mapping[department],
        "Total_Tasks": total_tasks,
        "Avg_Completion_Time": avg_time,
        "Feedback_Rating": feedback,
        "Total_Working_Days": total_days,
        "Completed_Tasks": completed_tasks,
        "Completion_Rate": completion_rate,
        "Present_Days": present_days,
        "Attendance_Rate": attendance_rate
    }])

    prediction = float(model.predict(input_data)[0])
    prediction = max(0, min(100, prediction))

    if prediction >= 80:
        category = "Excel"
        message = "High predicted performance."
    elif prediction >= 60:
        category = "Average"
        message = "Moderate predicted performance."
    else:
        category = "Struggle"
        message = "This intern may need additional support."

    st.success("Prediction completed successfully!")

    st.markdown("### Prediction Results")

    result1, result2, result3 = st.columns(3)

    with result1:
        st.metric(
            "Predicted Score",
            f"{prediction:.2f}/100"
        )

    with result2:
        st.metric(
            "Performance Category",
            category
        )

    with result3:
        st.metric(
            "Attendance Rate",
            f"{attendance_rate:.1f}%"
        )

    st.progress(prediction / 100)

    st.info(message)

else:
    st.info(
        "Enter intern details in the sidebar and click "
        "'Predict Performance' to see the prediction."
    )

st.divider()

st.caption(
    "Intern Performance Prediction System | "
    "Machine Learning Project using XGBoost"
)
