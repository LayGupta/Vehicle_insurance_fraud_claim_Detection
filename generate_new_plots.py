import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from imblearn.over_sampling import SMOTE
import warnings
import os
warnings.filterwarnings('ignore')

def main():
    print("Loading data...")
    df = pd.read_csv('data/fraud_oracle.csv')
    
    # 1. Preprocessing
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
    
    # 2. Feature Selection Plot
    print("Generating Feature Importance Plot...")
    rf_selector = RandomForestClassifier(n_estimators=50, class_weight='balanced', random_state=42)
    rf_selector.fit(X_train, y_train)
    importances = pd.Series(rf_selector.feature_importances_, index=X_train.columns)
    top_features = importances.nlargest(20)
    
    plt.figure(figsize=(10, 8))
    sns.barplot(x=top_features.values, y=top_features.index, palette='viridis')
    plt.title('Top 20 Feature Importances (Random Forest)')
    plt.xlabel('Mean Decrease in Impurity')
    plt.ylabel('Features')
    plt.tight_layout()
    plt.savefig('outputs/feature_importance.png')
    plt.close()
    
    X_train = X_train[top_features.index]
    X_test = X_test[top_features.index]
    
    # 3. Baseline & SMOTE CMs
    print("Generating Confusion Matrices...")
    # Baseline
    model_base = LogisticRegression(max_iter=1000)
    model_base.fit(X_train, y_train)
    preds_base = model_base.predict(X_test)
    probs_base = model_base.predict_proba(X_test)[:, 1]
    
    cm_base = confusion_matrix(y_test, preds_base)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm_base, annot=True, fmt='d', cmap='Reds', cbar=False)
    plt.title('Confusion Matrix: Baseline Logistic Regression')
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('outputs/cm_baseline.png')
    plt.close()
    
    # SMOTE
    smote = SMOTE(random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
    model_smote = LogisticRegression(max_iter=1000)
    model_smote.fit(X_train_smote, y_train_smote)
    preds_smote = model_smote.predict(X_test)
    probs_smote = model_smote.predict_proba(X_test)[:, 1]
    
    cm_smote = confusion_matrix(y_test, preds_smote)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm_smote, annot=True, fmt='d', cmap='Greens', cbar=False)
    plt.title('Confusion Matrix: SMOTE Oversampling')
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('outputs/cm_smote.png')
    plt.close()
    
    # Class Weights and Tuning internally
    rf_model = RandomForestClassifier(class_weight='balanced', random_state=42)
    rf_model.fit(X_train_smote, y_train_smote)
    probs_rf = rf_model.predict_proba(X_test)[:, 1]

    # Threshold at 0.4
    preds_tuned = (probs_rf > 0.4).astype(int)
    cm_tuned = confusion_matrix(y_test, preds_tuned)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm_tuned, annot=True, fmt='d', cmap='Purples', cbar=False)
    plt.title('Confusion Matrix: Threshold Tuned (0.4)')
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('outputs/cm_tuned.png')
    plt.close()

    # 4. Overlaid ROC Curves
    print("Generating ROC Curves...")
    plt.figure(figsize=(10, 8))
    
    models_probs = {
        'Baseline (LR)': probs_base,
        'SMOTE (LR)': probs_smote,
        'Class Weights (RF)': probs_rf
    }
    
    colors = ['red', 'green', 'blue']
    
    for (name, prob), color in zip(models_probs.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, prob)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color=color, lw=2, label=f'{name} (AUC = {roc_auc:.2f})')
        
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig('outputs/roc_curves.png')
    plt.close()

    # Cross Validation (Just for text output reference, though we already know we need to mention it)
    print("Cross-Validating Baseline for logging...")
    scores = cross_val_score(model_base, X_train, y_train, cv=5, scoring='accuracy')
    print(f"5-Fold CV Accuracy: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")
    
    print("All plots generated via backend successfully.")

if __name__ == "__main__":
    main()
