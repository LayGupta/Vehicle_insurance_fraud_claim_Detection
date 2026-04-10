import streamlit as st
import pandas as pd
import joblib
import numpy as np

# ==========================================
# 1. Page Configuration
# ==========================================
st.set_page_config(
    page_title="Insurance Fraud Predictor",
    page_icon="🛡️",
    layout="centered"
)

# ==========================================
# 2. Load Model & Columns
# ==========================================
@st.cache_resource
def load_resources(model_type):
    try:
        model_name = 'fraud_model.pkl' if model_type == 'Random Forest' else 'smote_model.pkl'
        model = joblib.load(f'models/{model_name}')
        model_columns = joblib.load('models/model_columns.pkl')
        return model, model_columns
    except FileNotFoundError:
        return None, None

st.sidebar.header("🔧 Deployment Model")
st.sidebar.info("Select the deployment model based on your investigative team's bandwidth:")
model_choice = st.sidebar.radio(
    "Deployment Scenario", 
    ["Sniper Precision (Random Forest)", "Maximum Fraud Catch (SMOTE LR)"],
    help="Section 9.3 of the report: Scenario A (High Bandwidth/SMOTE) catches far more total fraud (55% Recall) at the cost of more false alarms. Scenario B (Low Bandwidth/RF) generates fewer total alarms but has higher precision (18%)."
)

# Load based on radio choice
model_type_key = 'Random Forest' if 'Random Forest' in model_choice else 'SMOTE'
model, model_columns = load_resources(model_type_key)

# Error handling if files are missing
if model is None:
    st.error("❌ Error: Model files not found!")
    st.warning(f"""
    Please make sure these two files exist:
    1. models/{'fraud_model.pkl' if model_type_key == 'Random Forest' else 'smote_model.pkl'}
    2. models/model_columns.pkl
    """)
    st.stop()
    
# Premium CSS Injection
st.markdown("""
    <style>
    /* Premium aesthetics for Streamlit */
    div[data-testid="stSidebar"] {
        background-color: #0d1117;
        border-right: 1px solid #30363d;
    }
    div.stButton > button:first-child {
        background: linear-gradient(135deg, #0072ff 0%, #00c6ff 100%);
        color: white;
        font-weight: 600;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        transition: all 0.3s ease;
    }
    div.stButton > button:first-child:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 16px rgba(0, 198, 255, 0.4);
    }
    .stMetric {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 15px;
        border-radius: 10px;
        backdrop-filter: blur(10px);
    }
    </style>
""", unsafe_allow_html=True)

# ==========================================
# 3. Sidebar: Sensitivity Tuning
# ==========================================
st.sidebar.header("🔧 Model Settings")
st.sidebar.info("Adjust the threshold to control how strict the model is.")
threshold = st.sidebar.slider(
    "Fraud Probability Threshold",
    min_value=0.0,
    max_value=1.0,
    value=0.50,
    step=0.05,
    help="Higher value = Less sensitive (fewer False Alarms). Lower value = More sensitive (catches more Fraud)."
)

# ==========================================
# 4. Main Title & Description
# ==========================================
st.title("🛡️ Vehicle Insurance Fraud Detection")
st.markdown(f"""
This system uses **{model_type_key}** to assess claim risk.
Current Sensitivity Threshold: **{threshold}**
""")
st.markdown("---")

# ==========================================
# 5. Input Form
# ==========================================
col1, col2 = st.columns(2)

with col1:
    st.subheader("📋 Policy Details")
    month = st.selectbox("Month of Accident", ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
    week_of_month = st.selectbox("Week of Month", [1, 2, 3, 4, 5])
    day_of_week = st.selectbox("Day of Accident", ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'])
    make = st.selectbox("Car Make", ['Honda', 'Toyota', 'Ford', 'Mazda', 'Chevrolet', 'Pontiac', 'Accura', 'Dodge', 'Mercury', 'Jaguar', 'Nisson', 'VW', 'Saab', 'Saturn', 'Porche', 'BMW', 'Mecedes', 'Ferrari', 'Lexus'])
    accident_area = st.selectbox("Accident Area", ['Urban', 'Rural'])
    day_of_week_claimed = st.selectbox("Day Claimed", ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'])
    month_claimed = st.selectbox("Month Claimed", ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
    sex = st.radio("Gender", ['Male', 'Female'])
    marital_status = st.selectbox("Marital Status", ['Single', 'Married', 'Divorced', 'Widow'])
    age = st.number_input("Policy Holder Age", min_value=16, max_value=100, value=30)
    fault = st.selectbox("Fault", ['Policy Holder', 'Third Party'])
    policy_type = st.selectbox("Policy Type", ['Sedan - All Perils', 'Sedan - Liability', 'Sedan - Collision', 'Sport - Collision', 'Sport - All Perils', 'Sport - Liability', 'Utility - All Perils', 'Utility - Liability', 'Utility - Collision'])
    vehicle_category = st.selectbox("Vehicle Category", ['Sedan', 'Sport', 'Utility'])
    vehicle_price = st.selectbox("Vehicle Price", ['less than 20000', '20000 to 29000', '30000 to 39000', '40000 to 59000', '60000 to 69000', 'more than 69000'])

with col2:
    st.subheader("🚗 Incident Details")
    fraud_found_p = 0 # Target variable is not an input
    policy_number = 123456 # Dummy
    rep_number = st.number_input("Rep Number", min_value=1, max_value=16, value=1)
    deductible = st.selectbox("Deductible", [300, 400, 500, 700])
    driver_rating = st.slider("Driver Rating", 1, 4, 1)
    days_policy_accident = st.selectbox("Days: Policy to Accident", ['more than 30', 'none', '1 to 7', '8 to 15', '15 to 30'])
    days_policy_claim = st.selectbox("Days: Policy to Claim", ['more than 30', 'none', '8 to 15', '15 to 30', '1 to 7'])
    past_number_of_claims = st.selectbox("Past Number of Claims", ['none', '1', '2 to 4', 'more than 4'])
    age_of_vehicle = st.selectbox("Age of Vehicle", ['new', '3 years', '4 years', '5 years', '6 years', '7 years', 'more than 7'])
    age_of_policy_holder = st.selectbox("Age of Policy Holder Group", ['16 to 17', '18 to 20', '21 to 25', '26 to 30', '31 to 35', '36 to 40', '41 to 50', '51 to 65', 'over 65'])
    police_report_filed = st.radio("Police Report Filed?", ['Yes', 'No'])
    witness_present = st.radio("Witness Present?", ['Yes', 'No'])
    agent_type = st.selectbox("Agent Type", ['External', 'Internal'])
    number_of_suppliments = st.selectbox("Number of Supplements", ['none', '1 to 2', '3 to 5', 'more than 5'])
    address_change_claim = st.selectbox("Address Change - Claim", ['no change', 'under 6 months', '1 year', '2 to 3 years', '4 to 8 years'])
    number_of_cars = st.selectbox("Number of Cars", ['1 vehicle', '2 vehicles', '3 to 4', '5 to 8', 'more than 8'])
    year = st.number_input("Year", min_value=1994, max_value=2026, value=1994)
    base_policy = st.selectbox("Base Policy", ['Liability', 'Collision', 'All Perils'])

# ==========================================
# 6. Preprocessing Logic
# ==========================================
def preprocess_input(data_dict):
    # Convert dictionary to DataFrame
    df = pd.DataFrame([data_dict])
    
    # One-Hot Encoding
    df_encoded = pd.get_dummies(df)
    
    # CRITICAL FIX: Align with training columns
    # This ensures that if you selected 'Honda', but the model also knows about 'Toyota',
    # 'Make_Toyota' will be created and set to 0.
    df_final = df_encoded.reindex(columns=model_columns, fill_value=0)
    
    return df_final

# ==========================================
# 7. Prediction Logic
# ==========================================
if st.button("Analyze Claim Risk 🚀", type="primary"):
    
    # Create dictionary of inputs
    # IMPORTANT: Keys must match the original CSV column names exactly
    input_data = {
        'Month': month,
        'WeekOfMonth': week_of_month,
        'DayOfWeek': day_of_week,
        'Make': make,
        'AccidentArea': accident_area,
        'DayOfWeekClaimed': day_of_week_claimed,
        'MonthClaimed': month_claimed,
        'Sex': sex,
        'MaritalStatus': marital_status,
        'Age': age,
        'Fault': fault,
        'PolicyType': policy_type,
        'VehicleCategory': vehicle_category,
        'VehiclePrice': vehicle_price,
        'RepNumber': rep_number,
        'Deductible': deductible,
        'DriverRating': driver_rating,
        'Days_Policy_Accident': days_policy_accident,
        'Days_Policy_Claim': days_policy_claim,
        'PastNumberOfClaims': past_number_of_claims,
        'AgeOfVehicle': age_of_vehicle,
        'AgeOfPolicyHolder': age_of_policy_holder,
        'PoliceReportFiled': police_report_filed,
        'WitnessPresent': witness_present,
        'AgentType': agent_type,
        'NumberOfSuppliments': number_of_suppliments,
        'AddressChange_Claim': address_change_claim,
        'NumberOfCars': number_of_cars,
        'Year': year,
        'BasePolicy': base_policy
    }
    
    # Process
    try:
        processed_data = preprocess_input(input_data)
        
        # Get Probability
        probability = model.predict_proba(processed_data)[0][1]
        
        st.markdown("---")
        
        # Visualize the result
        col_res1, col_res2 = st.columns([1, 2])
        
        with col_res1:
            st.metric(label="Fraud Probability", value=f"{probability:.2%}")
        
        with col_res2:
            if probability > threshold:
                st.error("🚨 **POTENTIAL FRAUD DETECTED**")
                st.warning("Recommendation: Flag for manual investigation.")
            else:
                st.success("✅ **LEGITIMATE CLAIM**")
                st.info("Recommendation: Auto-process claim.")
                
        # Debug Expander (Optional)
        with st.expander("See Technical Details"):
            st.write("Processed Input Data Shape:", processed_data.shape)
            st.write("Model Expected Columns:", len(model_columns))
            st.write("Raw Probability Score:", probability)

    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")