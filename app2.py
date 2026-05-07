import streamlit as st
import pickle
import numpy as np

# ------------------ PAGE CONFIG ------------------
st.set_page_config(
    page_title="Telecom Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)
st.markdown("""
<style>
.stApp {
    background-color: #f5f7fa;
}

/* Sidebar background */
section[data-testid="stSidebar"] {
    background-color: #e6e8eb;
}

/* Sidebar content padding look cleaner */
section[data-testid="stSidebar"] > div {
    padding-top: 20px;
}


.section-title {
    font-size: 20px;
    font-weight: 600;
    color: #1f4e79;
    border-left: 5px solid #e91e63;
    padding-left: 12px;
    margin-bottom: 15px;
}

div.stButton > button {
    background-color: #1f4e79;
    color: white;
    padding: 10px 24px;
    border-radius: 8px;
    font-size: 16px;
}

div[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    border: 1.5px solid #D0D5DD !important;
    border-radius: 8px;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08);
}

div[data-baseweb="select"] span {
    color: #1A1A1A !important;
}

div[data-baseweb="select"] svg {
    fill: #667085 !important;
}

ul[data-baseweb="menu"] {
    background-color: #FFFFFF !important;
    border: 1px solid #D0D5DD;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
}

ul[data-baseweb="menu"] li {
    color: #1A1A1A !important;
}

ul[data-baseweb="menu"] li:hover {
    background-color: #F2F4F7 !important;
}

/* Optional focus highlight */
div[data-baseweb="select"] > div:focus-within {
    border-color: #2563eb !important;
    box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.15);
}

/* Slider outer container (rectangle background) */
div[data-baseweb="slider"] {
    background-color: #FFFFFF;
    border: 1.5px solid #D0D5DD;
    border-radius: 8px;
    padding: 12px 14px;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08);
}

/* Number input outer container */
input[type="number"] {
    background-color: #FFFFFF;
    border: 1.5px solid #D0D5DD;
    border-radius: 8px;
    padding: 8px 12px;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08);
    width: 100%;
    font-size: 16px;
    outline: none;
}



</style>
""", unsafe_allow_html=True)



# ------------------ LOAD MODEL ------------------
model = pickle.load(open("adh.model.sav", "rb"))
scaler = pickle.load(open("adh.scaler.sav", "rb"))

# ------------------ ENCODING MAPS ------------------
yes_no = {"No": 0, "Yes": 1}
gender_map = {"Male": 0, "Female": 1}
internet_map = {"No": 0, "DSL": 1, "Fiber optic": 2}
contract_map = {"Month-to-month": 0, "One year": 1, "Two year": 2}
service_map = {"No": 0, "Yes": 1, "No internet service": 2}
payment_map = {
    "Electronic check": 0,
    "Mailed check": 0,
    "Bank transfer (automatic)": 1,
    "Credit card (automatic)": 2
}

# ------------------ SIDEBAR ------------------
page = st.sidebar.radio("Navigation", ["Home", "Predict Customer Churn"])

# ================== HOME PAGE ==================
if page == "Home":

    st.markdown("""
    <div style="
        background: linear-gradient(90deg, #1f4e79, #2563eb);
        padding: 30px;
        border-radius: 16px;
        color: white;
        margin-bottom: 30px;
    ">
        <h1 style="margin-bottom: 6px;">📊 Telecom Customer Churn Prediction</h1>
        <p style="font-size: 14px; opacity: 0.9;">
            Predict customer churn using machine learning and behavioral insights
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.title("📈 Churn Prediction Workflow")

    st.subheader("Project Overview")
    st.write("""
    This application predicts whether a telecom customer is likely to churn
    using a machine learning classification model trained on customer
    demographic, service usage, and billing information.
    """)

    st.subheader("Workflow")
    st.markdown("""
    - Data preprocessing and encoding  
    - Feature scaling  
    - Machine learning model training  
    - Real-time prediction using Streamlit  
    """)

    st.subheader("Model Details")
    st.markdown("""
    - Algorithm: Classification Model  
    - Input Features: 19  
    - Output: Churn (Yes / No)  
    """)

    st.markdown("""
    <hr style="margin-top: 50px;">

    <div style="
        text-align: center;
        padding: 24px;
        background-color: #f9fafb;
        border-radius: 12px;
        font-size: 14px;
        color: #374151;
    ">
        <p style="margin-bottom: 6px;">
             <b>Telecom Customer Churn Prediction</b>
        </p>
        <p style="margin-bottom: 6px;">
            Machine Learning | Python | Streamlit
        </p>
        <p style="font-size: 13px; color: #6b7280;">
            © 2026 · Designed & Developed by Adheethi K Binu
        </p>
    </div>
    """, unsafe_allow_html=True)



# ================== PREDICTION PAGE ==================
else:
    st.markdown("""
    <div style="
        background:#F9FAFB;
        border:1px solid #E4E7EC;
        border-radius:10px;
        padding:14px 18px;
        margin-bottom:16px;
        color:#02589e
    ">
        <h3 style="margin:0;">Churn Risk Analysis➚</h3>
    </div>
    """, unsafe_allow_html=True)

    st.caption("Enter customer details to predict churn probability")

    st.divider()

    # -------- Customer Profile --------
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">1. Customer Information</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)

    with c1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior = st.selectbox("Senior Citizen", ["No", "Yes"])

    with c2:
        partner = st.selectbox("Partner", ["No", "Yes"])
        dependents = st.selectbox("Dependents", ["No", "Yes"])

    with c3:
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        monthly_charges = st.number_input("Monthly Charges", 0.0, 200.0, 70.0)
    st.markdown('</div>', unsafe_allow_html=True)
    st.divider()

    # -------- Services --------
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">2. Services Subscribed</div>', unsafe_allow_html=True)
    s1, s2, s3 = st.columns(3)

    with s1:
        phone = st.selectbox("Phone Service", ["No", "Yes"])
        multiple = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])

    with s2:
        internet = st.selectbox("Internet Service", ["No", "DSL", "Fiber optic"])
        security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])

    with s3:
        backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
        device = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
        tech = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
    st.markdown('</div>', unsafe_allow_html=True)
    st.divider()
    # -------- Entertainment & Billing --------
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">3. Billing Information</div>', unsafe_allow_html=True)
    b1, b2, b3 = st.columns(3)

    with b1:
        streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

    with b2:
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless Billing", ["No", "Yes"])

    with b3:
        payment = st.selectbox(
            "Payment Method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
        )
        total_charges = st.number_input("Total Charges", 0.0, 10000.0, 2000.0)
    st.markdown('</div>', unsafe_allow_html=True)

    # -------- Prediction --------
    st.divider()
    st.markdown('<div class="card">', unsafe_allow_html=True)
    if st.button("🔍Predict Churn", use_container_width=True):
        input_data = np.array([[
            gender_map[gender],
            yes_no[senior],
            yes_no[partner],
            yes_no[dependents],
            tenure,
            yes_no[phone],
            service_map.get(multiple, 0),
            internet_map[internet],
            service_map[security],
            service_map[backup],
            service_map[device],
            service_map[tech],
            service_map[streaming_tv],
            service_map[streaming_movies],
            contract_map[contract],
            yes_no[paperless],
            payment_map[payment],
            monthly_charges,
            total_charges
        ]])

        scaled = scaler.transform(input_data)
        prediction = model.predict(scaled)[0]
        probability = model.predict_proba(scaled)[0][1]

        st.subheader("Prediction Result")
        st.caption(
            ":red[📌 Customers with churn risk above 70% should be prioritized for retention offers.]"
        )

        r1, r2 = st.columns(2)

        with r1:
            if prediction == 1:
                st.error("⚠️ Retention Required")
                st.caption("Customer shows strong churn indicators")
            else:
                st.success("✅ No Immediate Risk")
                st.caption("Customer engagement is healthy")

        with r2:
            st.metric("Predicted Churn Risk", f"{probability * 100:.2f}%")

            if probability >= 0.7:
                st.write(":red[\u2191 High Risk]")
            elif probability >= 0.4:
                st.write(":yellow[~ Medium Risk]")
            else:
                st.write(":green[\u2193 Low Risk]")

    st.markdown('</div>', unsafe_allow_html=True)