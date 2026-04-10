import pandas as pd
import numpy as np
import joblib
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import warnings
warnings.filterwarnings('ignore')

print("Loading data...")
df = pd.read_csv('data/fraud_oracle.csv')

print("Preprocessing...")
if 'Age' in df.columns:
    df['Age'] = df['Age'].replace(0, df.loc[df['Age'] > 0, 'Age'].median())
df.fillna(df.median(numeric_only=True), inplace=True)
df.fillna(df.mode().iloc[0], inplace=True)

numeric_cols = df.select_dtypes(include=[np.number]).columns
numeric_cols = [c for c in numeric_cols if c not in ['FraudFound_P', 'PolicyNumber']]
for col in numeric_cols:
    Q1, Q3 = df[col].quantile([0.25, 0.75])
    IQR = Q3 - Q1
    lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
    df[col] = np.clip(df[col], lower, upper)

df.drop('PolicyNumber', axis=1, inplace=True)
df = pd.get_dummies(df, drop_first=True)

X = df.drop('FraudFound_P', axis=1)
y = df['FraudFound_P']

print("Splitting & Feature Selection...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)

rf_selector = RandomForestClassifier(n_estimators=50, class_weight='balanced', random_state=42)
rf_selector.fit(X_train, y_train)

importances = pd.Series(rf_selector.feature_importances_, index=X_train.columns)
top_features = importances.nlargest(20).index

X_train = X_train[top_features]

print("Applying SMOTE...")
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

print("Training SMOTE Logistic Regression...")
model_smote = LogisticRegression(max_iter=1000)
model_smote.fit(X_train_smote, y_train_smote)

print("Saving SMOTE Model...")
joblib.dump(model_smote, 'models/smote_model.pkl')
print("Successfully generated and saved models/smote_model.pkl!")
