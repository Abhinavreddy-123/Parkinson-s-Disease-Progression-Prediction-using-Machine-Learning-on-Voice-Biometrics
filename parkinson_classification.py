import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import xgboost as xgb
import lightgbm as lgb
import catboost as cb
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

# Load data
script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)
data_path = os.path.join(parent_dir, "parkinsons_updrs.data")
df = pd.read_csv(data_path)

print("=" * 60)
print("PARKINSON'S SEVERITY CLASSIFICATION (Mild/Moderate/Severe)")
print("=" * 60)
print(f"\nDataset Shape: {df.shape}")
print(f"Number of Subjects: {df['subject#'].nunique()}")

# Define severity thresholds using percentiles for balanced classes
# This ensures all three classes have patients
percentiles = df['motor_UPDRS'].quantile([0.33, 0.67]).values
mild_threshold = percentiles[0]
moderate_threshold = percentiles[1]

def classify_severity(motor_updrs):
    if motor_updrs < mild_threshold:
        return 'Mild'
    elif motor_updrs < moderate_threshold:
        return 'Moderate'
    else:
        return 'Severe'

# Create severity classes
df['severity'] = df['motor_UPDRS'].apply(classify_severity)

print("\n" + "=" * 60)
print("SEVERITY CLASS DISTRIBUTION")
print("=" * 60)
severity_counts = df['severity'].value_counts()
print(severity_counts)
print(f"\nPercentage distribution:")
print((severity_counts / len(df) * 100).round(2))

# Visualize severity distribution
plt.figure(figsize=(10, 6))
sns.countplot(data=df, x='severity', order=['Mild', 'Moderate', 'Severe'])
plt.title('Distribution of Severity Classes')
plt.xlabel('Severity')
plt.ylabel('Count')
plt.grid(True, alpha=0.3, axis='y')
plt.savefig(os.path.join(script_dir, 'severity_distribution.png'), dpi=150, bbox_inches='tight')
print("Saved: severity_distribution.png")

# Define features and target
feature_cols = ['age', 'sex', 'test_time', 'Jitter(%)', 'Jitter(Abs)', 'Jitter:RAP', 
                'Jitter:PPQ5', 'Jitter:DDP', 'Shimmer', 'Shimmer(dB)', 'Shimmer:APQ3', 
                'Shimmer:APQ5', 'Shimmer:APQ11', 'Shimmer:DDA', 'NHR', 'HNR', 'RPDE', 'DFA', 'PPE']

X = df[feature_cols]
y = df['severity']

# Encode target labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)
print(f"\nClass mapping: {dict(zip(le.classes_, le.transform(le.classes_)))}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\nTraining Set Size: {X_train_scaled.shape[0]}")
print(f"Test Set Size: {X_test_scaled.shape[0]}")

# Define classification models
print("\n" + "=" * 60)
print("MODEL DEFINITION")
print("=" * 60)

models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'SVM': SVC(kernel='rbf', C=10, gamma='scale', random_state=42, probability=True),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    'XGBoost': xgb.XGBClassifier(n_estimators=100, random_state=42, n_jobs=-1, learning_rate=0.1),
    'LightGBM': lgb.LGBMClassifier(n_estimators=100, random_state=42, n_jobs=-1, learning_rate=0.1, verbose=-1),
    'CatBoost': cb.CatBoostClassifier(n_estimators=100, random_state=42, learning_rate=0.1, verbose=False)
}

print(f"Total Models: {len(models)}")
for name in models.keys():
    print(f"  - {name}")

# 10-fold cross-validation
print("\n" + "=" * 60)
print("10-FOLD CROSS-VALIDATION RESULTS")
print("=" * 60)

kf = KFold(n_splits=10, shuffle=True, random_state=42)

def evaluate_model_cv(model, X, y, model_name):
    cv_scores = cross_val_score(model, X, y, cv=kf, scoring='accuracy', n_jobs=-1)
    
    print(f"\n{model_name}:")
    print(f"  Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    return {
        'model': model_name,
        'accuracy_mean': cv_scores.mean(),
        'accuracy_std': cv_scores.std()
    }

# Evaluate all models
results = []
for name, model in models.items():
    result = evaluate_model_cv(model, X_train_scaled, y_train, name)
    results.append(result)

# Stacking Ensemble
print("\n" + "=" * 60)
print("STACKING ENSEMBLE")
print("=" * 60)

estimators = [
    ('rf', RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)),
    ('xgb', xgb.XGBClassifier(n_estimators=100, random_state=42, n_jobs=-1, learning_rate=0.1)),
    ('lgb', lgb.LGBMClassifier(n_estimators=100, random_state=42, n_jobs=-1, learning_rate=0.1, verbose=-1)),
    ('cat', cb.CatBoostClassifier(n_estimators=100, random_state=42, learning_rate=0.1, verbose=False))
]

stacking_model = StackingClassifier(
    estimators=estimators,
    final_estimator=LogisticRegression(random_state=42, max_iter=1000),
    n_jobs=-1
)

stack_result = evaluate_model_cv(stacking_model, X_train_scaled, y_train, 'Stacking Ensemble')
results.append(stack_result)

# Convert results to DataFrame and sort
results_df = pd.DataFrame(results).sort_values('accuracy_mean', ascending=False)

print("\n" + "=" * 60)
print("MODEL COMPARISON SUMMARY")
print("=" * 60)
print("\nRanked by Accuracy:")
print(results_df[['model', 'accuracy_mean', 'accuracy_std']].to_string(index=False))

# Train best model on full training set
print("\n" + "=" * 60)
print("TEST SET EVALUATION")
print("=" * 60)

best_model_name = results_df.iloc[0]['model']
print(f"\nBest model: {best_model_name}")

# Get best model
if best_model_name == 'Stacking Ensemble':
    best_model = stacking_model
elif best_model_name == 'Logistic Regression':
    best_model = models['Logistic Regression']
elif best_model_name == 'SVM':
    best_model = models['SVM']
elif best_model_name == 'Random Forest':
    best_model = models['Random Forest']
elif best_model_name == 'XGBoost':
    best_model = models['XGBoost']
elif best_model_name == 'LightGBM':
    best_model = models['LightGBM']
elif best_model_name == 'CatBoost':
    best_model = models['CatBoost']

# Train and evaluate
best_model.fit(X_train_scaled, y_train)
y_pred = best_model.predict(X_test_scaled)

# Save model and scaler for GUI
import joblib
joblib.dump(best_model, os.path.join(script_dir, 'severity_model.pkl'))
joblib.dump(scaler, os.path.join(script_dir, 'scaler.pkl'))
joblib.dump(le, os.path.join(script_dir, 'label_encoder.pkl'))
print("\nModel, scaler, and label encoder saved for GUI use")

# Calculate metrics
accuracy = accuracy_score(y_test, y_pred)
print(f"\nTest Set Accuracy: {accuracy:.4f}")

# Classification report
print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)
print(classification_report(y_test, y_pred, target_names=le.classes_))

# Confusion Matrix
print("\n" + "=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)
cm = confusion_matrix(y_test, y_pred)
print(cm)

# Plot confusion matrix
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=le.classes_, yticklabels=le.classes_)
plt.title(f'Confusion Matrix - {best_model_name}')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.savefig(os.path.join(script_dir, 'confusion_matrix.png'), dpi=150, bbox_inches='tight')
print("Saved: confusion_matrix.png")

# Model comparison visualization
plt.figure(figsize=(12, 6))
results_sorted = results_df.sort_values('accuracy_mean')
plt.barh(results_sorted['model'], results_sorted['accuracy_mean'], xerr=results_sorted['accuracy_std'], 
         capsize=5, alpha=0.7, color='steelblue')
plt.xlabel('Accuracy')
plt.title('Model Comparison - 10-fold Cross-Validation')
plt.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig(os.path.join(script_dir, 'classification_model_comparison.png'), dpi=150, bbox_inches='tight')
print("Saved: classification_model_comparison.png")

# Feature importance (for tree-based models)
if best_model_name in ['Random Forest', 'XGBoost', 'LightGBM', 'CatBoost']:
    print("\n" + "=" * 60)
    print("FEATURE IMPORTANCE")
    print("=" * 60)
    
    if best_model_name == 'Random Forest':
        importances = best_model.feature_importances_
    elif best_model_name == 'XGBoost':
        importances = best_model.feature_importances_
    elif best_model_name == 'LightGBM':
        importances = best_model.feature_importances_
    elif best_model_name == 'CatBoost':
        importances = best_model.feature_importances_
    
    feature_importance_df = pd.DataFrame({
        'feature': feature_cols,
        'importance': importances
    }).sort_values('importance', ascending=False)
    
    print(feature_importance_df.head(10))
    
    # Plot feature importance
    plt.figure(figsize=(12, 8))
    sns.barplot(data=feature_importance_df.head(10), x='importance', y='feature')
    plt.title(f'Top 10 Feature Importances - {best_model_name}')
    plt.xlabel('Importance')
    plt.tight_layout()
    plt.savefig(os.path.join(script_dir, 'feature_importance.png'), dpi=150, bbox_inches='tight')
    print("Saved: feature_importance.png")

print("\n" + "=" * 60)
print("CLASSIFICATION PIPELINE COMPLETED")
print("=" * 60)
print("\nGenerated Files:")
print("  - severity_distribution.png")
print("  - confusion_matrix.png")
print("  - classification_model_comparison.png")
print("  - feature_importance.png")

print("\n" + "=" * 60)
print("SEVERITY THRESHOLDS USED")
print("=" * 60)
print(f"  Mild:     motor_UPDRS < {mild_threshold:.2f}")
print(f"  Moderate: {mild_threshold:.2f} <= motor_UPDRS < {moderate_threshold:.2f}")
print(f"  Severe:   motor_UPDRS >= {moderate_threshold:.2f}")
print("\nNote: Thresholds based on 33rd and 67th percentiles for balanced classes")
