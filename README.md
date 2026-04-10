# 🛡️ Vehicle Insurance Fraud Detection System

![Python Engine](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Streamlit App](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-Machine_Learning-F7931E.svg)

An end-to-end data science pipeline and interactive Streamlit dashboard designed to accurately detect fraudulent vehicle insurance claims.

## 📌 Project Overview
The project tackles the **Accuracy Paradox** inherent in fraud detection. The underlying dataset (`fraud_oracle.csv`) suffers from extreme class skew: **94% legitimate claims and only 6% fraudulent claims**. 

A naïve model predicting "no fraud" on every claim would score 94% accuracy but provide zero business value. To counter this, this project implements and compares advanced imbalance remedies:
1. **SMOTE Oversampling (Scenario A)**: Synthesises minority data to aggressively capture fraud.
2. **Cost-Sensitive Random Forest (Scenario B)**: Penalises the model heavily for missing fraud, acting as a high-precision sniper when combined with dynamic threshold tuning.

### ✨ Features
- **Interactive Web App:** Easy-to-use Streamlit dashboard for real-time claim analysis.
- **Model Togglability:** Choose between different deployed machine learning models (Random Forest vs. SMOTE Logistic Regression).
- **Dynamic Thresholding:** Adjust sensitivity for detecting fraud on the fly based on team bandwidth limit.
- **Premium UI:** Designed with custom CSS for a modern, dark-mode styling.

### 👥 Authors
* **Lay Gupta** (23BCE1468)
* **Madhur Tiwari** (23BCE1570)

---

## 🛠️ Tech Stack
- **Data Manipulation & Analysis:** Pandas, NumPy
- **Machine Learning:** Scikit-Learn, Imbalanced-Learn
- **Model Deployment:** Joblib
- **Frontend / UI:** Streamlit
- **Visualizations:** Matplotlib, Seaborn

---

## 🚀 Installation & Setup Local Environment

### Prerequisites
Make sure you have Python installed. The project relies on standard data science libraries and Streamlit for the user interface.

### 1. Clone the repository
```bash
git clone https://github.com/your-username/fraud-detection-project.git
cd fraud-detection-project
```

### 2. Activate the Virtual Environment
Open your terminal (Git Bash or Command Prompt) and activate the virtual environment:
```bash
# On Git Bash:
source venv/Scripts/activate

# On Windows Default Command Prompt:
venv\Scripts\activate
```
*(If `venv` is not present, create one via `python -m venv venv` and activate it)*.

### 3. Install Dependencies
Install the required packages. *(Streamlit is the primary requirement for the UI)*
```bash
pip install -r requirements.txt
pip install streamlit
```

### 4. Run the App
Launch the Streamlit dashboard using the python module flag:
```bash
python -m streamlit run app.py
```
The application will automatically open in your default web browser at `http://localhost:8501`.

---

## 🧪 Live Demo Test Cases
You can test the functionality of the machine learning models by manually entering the following scenarios into the Streamlit dashboard. 

### 🚨 Scenario 1: A Highly Probable Fraudulent Claim
*When you input these values, the model will recognise the high-risk patterns (like the extreme vehicle price combined with a young driver and no witnesses) and flag it as Fraud.*

**📋 Policy Details (Left Column):**
- **Month of Accident:** Apr
- **Week of Month:** 4
- **Day of Accident:** Friday
- **Car Make:** Honda
- **Accident Area:** Urban
- **Day Claimed:** Tuesday
- **Month Claimed:** Apr
- **Gender:** Male
- **Marital Status:** Single
- **Policy Holder Age:** 30
- **Fault:** Policy Holder
- **Policy Type:** Sedan - All Perils
- **Vehicle Category:** Sedan
- **Vehicle Price:** more than 69000

**🚗 Incident Details (Right Column):**
- **Rep Number:** 2
- **Deductible:** 400
- **Driver Rating:** 2
- **Days: Policy to Accident:** more than 30
- **Days: Policy to Claim:** more than 30
- **Past Number of Claims:** none
- **Age of Vehicle:** new
- **Age of Policy Holder Group:** 16 to 17
- **Police Report Filed:** No
- **Witness Present:** No
- **Agent Type:** External
- **Number of Supplements:** none
- **Address Change - Claim:** no change
- **Number of Cars:** 1 vehicle
- **Year:** 1994
- **Base Policy:** All Perils

---

### ✅ Scenario 2: A Verified Legitimate Claim
*This scenario lacks the hallmark indicators of fraud (the fault belongs to a third party, a police report was filed, and the driver is older). The model should clear this with a very low fraud probability.*

**📋 Policy Details (Left Column):**
- **Month of Accident:** Jun
- **Week of Month:** 2
- **Day of Accident:** Saturday
- **Car Make:** Toyota
- **Accident Area:** Rural
- **Day Claimed:** Friday
- **Month Claimed:** Jul
- **Gender:** Male
- **Marital Status:** Married
- **Policy Holder Age:** 65
- **Fault:** Third Party
- **Policy Type:** Sedan - Liability
- **Vehicle Category:** Sport
- **Vehicle Price:** 20000 to 29000

**🚗 Incident Details (Right Column):**
- **Rep Number:** 4
- **Deductible:** 400
- **Driver Rating:** 2
- **Days: Policy to Accident:** more than 30
- **Days: Policy to Claim:** more than 30
- **Past Number of Claims:** 1
- **Age of Vehicle:** more than 7
- **Age of Policy Holder Group:** 51 to 65
- **Police Report Filed:** Yes
- **Witness Present:** No
- **Agent Type:** External
- **Number of Supplements:** more than 5
- **Address Change - Claim:** no change
- **Number of Cars:** 1 vehicle
- **Year:** 1994
- **Base Policy:** Liability

---

## 📁 Project Structure
```
├── app.py                     # Main Streamlit application
├── requirements.txt           # Python dependencies
├── README.md                  # Project documentation (this file)
├── .gitignore                 # Files/folders ignored by Git
├── fraud_claim.ipynb          # Jupyter Notebook for EDA & Model Training
├── models/                    # Serialized machine learning models (.pkl)
├── data/                      # Dataset files (.csv formats)
├── outputs/                   # Directory containing analysis outputs
├── archive/                   # Older versions or unused assets
├── plot_*.py / generate_*.py  # Extra scripts for metric plotting
└── *report*.pdf / docx        # Complete analytical reports
```
