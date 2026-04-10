import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Forces headless mode to prevent GUI freezes
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from imblearn.over_sampling import SMOTE
import warnings
import itertools
import os

warnings.filterwarnings('ignore')

def plot_cm(cm, classes, title, filename, cmap=plt.cm.Blues):
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)
    
    thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, format(cm[i, j], 'd'),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")
    
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

def main():
    # 1. SAFETY CHECK: Create the outputs folder so the script doesn't crash
    if not os.path.exists('outputs'):
        os.makedirs('outputs')
        print("📁 Created 'outputs' directory for saving plots.")

    print("⏳ Loading data...")
    # Make sure 'fraud_oracle.csv' is in a folder named 'data', or change this path to just 'fraud_oracle.csv'
    df = pd.read_csv('data/fraud_oracle.csv') 
    
    # Preprocessing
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
    
    print("⏳ Splitting data and calculating feature importances...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
    
    rf_selector = RandomForestClassifier(n_estimators=50, class_weight='balanced', random_state=42)
    rf_selector.fit(X_train, y_train)
    importances = pd.Series(rf_selector.feature_importances_, index=X_train.columns).nlargest(20)
    
    plt.figure(figsize=(10, 8))
    plt.barh(importances.index[::-1], importances.values[::-1], color='steelblue')
    plt.title('Top 20 Feature Importances (Random Forest)')
    plt.xlabel('Mean Decrease in Impurity')
    plt.tight_layout()
    plt.savefig('outputs/feature_importance.png')
    plt.close()
    print("✅ Saved Feature Importance Plot")
    
    # Filter to top 20 features
    X_train = X_train[importances.index]
    X_test = X_test[importances.index]
    
    print("⏳ Training models and generating confusion matrices...")
    # Baseline
    model_base = LogisticRegression(max_iter=1000)
    model_base.fit(X_train, y_train)
    probs_base = model_base.predict_proba(X_test)[:, 1]
    plot_cm(confusion_matrix(y_test, model_base.predict(X_test)), ['Legit', 'Fraud'], 'CM: Baseline Logistic Regression', 'outputs/cm_baseline.png', cmap=plt.cm.Reds)
    print("✅ Saved Baseline CM")
    
    # SMOTE
    smote = SMOTE(random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
    model_smote = LogisticRegression(max_iter=1000)
    model_smote.fit(X_train_smote, y_train_smote)
    probs_smote = model_smote.predict_proba(X_test)[:, 1]
    plot_cm(confusion_matrix(y_test, model_smote.predict(X_test)), ['Legit', 'Fraud'], 'CM: SMOTE Oversampling', 'outputs/cm_smote.png', cmap=plt.cm.Greens)
    print("✅ Saved SMOTE CM")
    
    # Class Weights + Tuned Threshold
    rf_model = RandomForestClassifier(class_weight='balanced', random_state=42)
    rf_model.fit(X_train_smote, y_train_smote)
    probs_rf = rf_model.predict_proba(X_test)[:, 1]
    plot_cm(confusion_matrix(y_test, (probs_rf > 0.4).astype(int)), ['Legit', 'Fraud'], 'CM: Threshold Tuned (0.4)', 'outputs/cm_tuned.png', cmap=plt.cm.Purples)
    print("✅ Saved Tuned CM")

    print("⏳ Generating ROC Curves...")
    plt.figure(figsize=(8, 6))
    for name, prob, col in zip(['Baseline LR', 'SMOTE LR', 'Class Weights RF'], [probs_base, probs_smote, probs_rf], ['red', 'green', 'blue']):
        fpr, tpr, _ = roc_curve(y_test, prob)
        plt.plot(fpr, tpr, color=col, lw=2, label=f'{name} (AUC = {auc(fpr, tpr):.2f})')
        
    plt.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Overlaid ROC Curves')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig('outputs/roc_curves.png')
    plt.close()
    print("✅ Saved ROC Curves")
    
    print("🎉 All done! Check the 'outputs' folder for your images.")

if __name__ == "__main__":
    main()