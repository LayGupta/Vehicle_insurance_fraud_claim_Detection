import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

def save_cm(y_true, y_pred, title, filename):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(title)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

def main():
    print("Generating plots...")
    df = pd.read_csv('data/fraud_oracle.csv')
    
    # Preprocess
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
        df[col] = np.where(df[col] < lower, lower, df[col])
        df[col] = np.where(df[col] > upper, upper, df[col])
        
    df.drop('PolicyNumber', axis=1, inplace=True)
    df = pd.get_dummies(df, drop_first=True)
    
    X = df.drop('FraudFound_P', axis=1)
    y = df['FraudFound_P']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
    
    rf_selector = RandomForestClassifier(n_estimators=50, class_weight='balanced', random_state=42)
    rf_selector.fit(X_train, y_train)
    importances = pd.Series(rf_selector.feature_importances_, index=X_train.columns)
    top_features = importances.nlargest(20).index
    X_train = X_train[top_features]
    X_test = X_test[top_features]
    
    # Baseline
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    save_cm(y_test, model.predict(X_test), "Confusion Matrix: Baseline Logistic Regression", "outputs/cm_baseline.png")
    
    # SMOTE
    smote = SMOTE(random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
    model_smote = LogisticRegression(max_iter=1000)
    model_smote.fit(X_train_smote, y_train_smote)
    save_cm(y_test, model_smote.predict(X_test), "Confusion Matrix: SMOTE Oversampling", "outputs/cm_smote.png")
    
    # Class Weights
    rf_model = RandomForestClassifier(class_weight='balanced', random_state=42)
    rf_model.fit(X_train_smote, y_train_smote)
    rf_probs = rf_model.predict_proba(X_test)[:, 1]
    save_cm(y_test, rf_model.predict(X_test), "Confusion Matrix: Class Weights (RF)", "outputs/cm_class_weights.png")
    
    # Threshold Tuning
    eval_preds = (rf_probs > 0.4).astype(int)
    save_cm(y_test, eval_preds, "Confusion Matrix: Threshold Tuning (0.4)", "outputs/cm_threshold.png")
    
    print("Done generating plots.")

if __name__ == "__main__":
    main()
