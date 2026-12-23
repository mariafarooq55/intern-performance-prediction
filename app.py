import streamlit as st
import pandas as pd
import pickle

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Intern Performance Prediction",
    page_icon="📊",
    layout="wide"
)

# ---------------- LOAD MODEL AND DATA ----------------

@st.cache_resource
def load_model():
    with open("xgboost_model.pkl", "rb") as file:
        return pickle.load(file)

@st.cache_data
def load_data():
    return pd.read_csv("intern_performance_dataset.csv")

model = load_model()
data = load_data()

# ---------------- PROFESSIONAL STYLING ----------------

st.markdown("""
<style>
.stApp {
    background-color: #f8fafc;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1400px;
}

h1, h2, h3 {
    color: #1e293b;
}

p, label {
    color: #475569;
}

div[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 16px;
}

div[data-testid="stMetricLabel"] {
    color: #64748b;
}

div[data-testid="stMetricValue"] {
    color: #1e3a5f;
    font-weight: 650;
}

section[data-testid="stSidebar"] {
    background-color: #ffffff;
    border-right: 1px solid #e2e8f0;
}

.stButton > button {
    background-color: #245b91;
    color: #ffffff !important;
    border-radius: 6px;
    border: none;
    font-weight: 600;
}

.stButton > button p {
    color: #ffffff !important;
}

.stButton > button:hover {
    background-color: #194675;
    color: white;
}

div[data-testid="stProgressBar"] {
    height: 10px;
}

hr {
    border-color: #e2e8f0;
}

</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------

st.title("Intern Performance Prediction System")

st.write(
    "Machine learning dashboard for intern performance "
    "analysis and score estimation."
)

st.divider()

# ---------------- DATASET OVERVIEW ----------------

st.subheader("Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Intern Records", len(data))

with col2:
    st.metric("Departments", data["Department"].nunique())

with col3:
    st.metric(
        "Average Performance",
        f'{data["Performance_Score"].mean():.2f}/100'
    )

with col4:
    st.metric(
        "Average Attendance",
        f'{data["Attendance_Rate"].mean():.1f}%'
    )

st.caption("Dataset overview based on 500 generated sample records.")

st.divider()

# ---------------- PERFORMANCE ANALYTICS ----------------

st.subheader("Performance Analytics")

chart1, chart2 = st.columns(2)

with chart1:
    st.markdown("**Average Performance by Department**")

    department_data = (
        data.groupby("Department")["Performance_Score"]
        .mean()
        .sort_values(ascending=False)
    )

    st.bar_chart(
        department_data,
        color="#3977ad",
        height=300
    )

with chart2:
    st.markdown("**Performance Score Distribution**")

    histogram_data = pd.cut(
        data["Performance_Score"],
        bins=[0, 20, 40, 60, 80, 100],
        labels=["0–20", "21–40", "41–60", "61–80", "81–100"],
        include_lowest=True
    ).value_counts().sort_index()

    st.bar_chart(
        histogram_data,
        color="#6b9bc5",
        height=300
    )

st.divider()

# ---------------- PREDICTION SECTION ----------------

st.subheader("Intern Performance Assessment")

st.write(
    "Enter intern information in the sidebar to estimate "
    "their performance score."
)

department_mapping = {
    "Finance": 0,
    "HR": 1,
    "IT": 2,
    "Marketing": 3,
    "Sales": 4
}

# ---------------- SIDEBAR INPUTS ----------------

with st.sidebar:

    st.title("Intern Assessment")

    st.caption("Enter the intern's assessment details.")

    st.divider()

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
        1.0,
        5.0,
        4.0,
        0.1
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

    st.divider()

    predict_button = st.button(
        "Generate Prediction",
        type="primary",
        use_container_width=True
    )

# ---------------- INPUT VALIDATION ----------------

if completed_tasks > total_tasks:

    st.error("Completed tasks cannot exceed total tasks.")

elif present_days > total_days:

    st.error("Present days cannot exceed total working days.")

elif predict_button:

    # Calculate derived features

    completion_rate = (
        completed_tasks / total_tasks
    ) * 100

    attendance_rate = (
        present_days / total_days
    ) * 100

    # Prepare model input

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

    # Generate prediction

    prediction = float(model.predict(input_data)[0])
    prediction = max(0, min(100, prediction))

    # Performance category

    if prediction >= 80:
        category = "High Performance"
        message = "The model estimates a high performance score."

    elif prediction >= 60:
        category = "Moderate Performance"
        message = "The model estimates a moderate performance score."

    else:
        category = "Needs Support"
        message = "The model estimates a lower performance score. Additional support may be helpful."

    # ---------------- RESULTS ----------------

    st.divider()

    st.subheader("Prediction Results")

    result1, result2, result3 = st.columns(3)

    with result1:
        st.metric(
            "Predicted Performance Score",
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

    st.markdown("**Predicted Score Progress**")

    st.progress(prediction / 100)

    st.info(message)

    # Assessment details

    st.markdown("**Assessment Details**")

    detail1, detail2, detail3 = st.columns(3)

    with detail1:
        st.write("Department:", department)
        st.write("Total Tasks:", total_tasks)

    with detail2:
        st.write("Completed Tasks:", completed_tasks)
        st.write("Completion Rate:", f"{completion_rate:.1f}%")

    with detail3:
        st.write("Feedback Rating:", f"{feedback}/5")
        st.write("Average Completion Time:", f"{avg_time} hours")

else:

    st.info(
        "Complete the assessment details in the sidebar "
        "and select Generate Prediction."
    )

# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "Intern Performance Prediction System | "
    "XGBoost Machine Learning Model | "
    "Educational prototype using synthetic data. "
    "Predictions are estimates, not verified employee evaluations."
)