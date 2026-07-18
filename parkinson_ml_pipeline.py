import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import lightgbm as lgb
import catboost as cb
import shap
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

# Load data
script_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(script_dir, "parkinsons_updrs.data")
df = pd.read_csv(data_path)

print("=" * 60)
print("PARKINSON'S TELEMONITORING DATASET - ML PIPELINE")
print("=" * 60)
print(f"\nDataset Shape: {df.shape}")
print(f"\nTarget Variables: motor_UPDRS, total_UPDRS")
print(f"Number of Subjects: {df['subject#'].nunique()}")

# Display basic statistics
print("\n" + "=" * 60)
print("DATA OVERVIEW")
print("=" * 60)
print(df.describe())

# Check for missing values
print("\n" + "=" * 60)
print("MISSING VALUES")
print("=" * 60)
print(df.isnull().sum())

# Define features and targets
# Features: age, sex, test_time, and 16 voice measures
# Targets: motor_UPDRS, total_UPDRS
feature_cols = ['age', 'sex', 'test_time', 'Jitter(%)', 'Jitter(Abs)', 'Jitter:RAP', 
                'Jitter:PPQ5', 'Jitter:DDP', 'Shimmer', 'Shimmer(dB)', 'Shimmer:APQ3', 
                'Shimmer:APQ5', 'Shimmer:APQ11', 'Shimmer:DDA', 'NHR', 'HNR', 'RPDE', 'DFA', 'PPE']

target_cols = ['motor_UPDRS', 'total_UPDRS']

X = df[feature_cols]
y_motor = df['motor_UPDRS']
y_total = df['total_UPDRS']

print(f"\nFeature Count: {len(feature_cols)}")
print(f"Features: {feature_cols}")

# Data visualization
print("\n" + "=" * 60)
print("EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# Distribution of target variables
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.histplot(df['motor_UPDRS'], kde=True, ax=axes[0])
axes[0].set_title('Distribution of motor_UPDRS')
axes[0].set_xlabel('motor_UPDRS Score')
sns.histplot(df['total_UPDRS'], kde=True, ax=axes[1])
axes[1].set_title('Distribution of total_UPDRS')
#kde is kernal density estimate curve and it is a smooth line showing distribution shape
axes[1].set_xlabel('total_UPDRS Score')
plt.tight_layout() #automatically adjusts subplot parameters to prevent overlapping labels/titles
plt.savefig(os.path.join(script_dir, 'target_distributions.png'), dpi=150, bbox_inches='tight')
#creates full file path in script directory, dpi=150 sets resolution to 150 dots,
#bbox_inches='tight' ensures the entire plot fits in the saved image(removes whitespace)
print("Saved: target_distributions.png")

# Correlation heatmap
plt.figure(figsize=(16, 12)) #16 inches wide and 12 inches tall 
correlation_matrix = df[feature_cols + target_cols].corr() 
#basically calculates correlation coefficients between all features and target cols
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, fmt='.2f')
#creates heatmap visulatization of correlation matrix
#annot=true displays correlation values in each cell
#cmap=coolwarm uses blue red color where blue is used for negative and red is used for positive
#center=0 sets center of colormap to zero(no correlation), fmt=.2f formats values to 2 decimal places
plt.title('Feature Correlation Matrix')
plt.tight_layout()
plt.savefig(os.path.join(script_dir, 'correlation_matrix.png'), dpi=150, bbox_inches='tight')
print("Saved: correlation_matrix.png")

# Feature importance analysis (correlation with targets)
motor_corr = df[feature_cols + ['motor_UPDRS']].corr()['motor_UPDRS'].abs().sort_values(ascending=False) 
#features ranked by how strongly they correlate with motor_UPDRS
total_corr = df[feature_cols + ['total_UPDRS']].corr()['total_UPDRS'].abs().sort_values(ascending=False)
#features ranked by how strongly they correlate with total _UPDRS
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
#creates figure with 1 row and 2 columns and it is 16x6 inches
motor_corr[1:].plot(kind='bar', ax=axes[0])
#plots motor_UPDRS CORRELATIONS AS BAR CHART(excludes first row which is motor_UPDRS itself)
axes[0].set_title('Feature Correlation with motor_UPDRS')
axes[0].set_xlabel('Features')
axes[0].set_ylabel('Absolute Correlation')
#sets titles, lables and rotates x axis labels 45 degress for readability
axes[0].tick_params(axis='x', rotation=45)
total_corr[1:].plot(kind='bar', ax=axes[1])
#plots total_UPDRS CORRELATIONS AS BAR CHART(excludes first row which is total_UPDRS itself)
axes[1].set_title('Feature Correlation with total_UPDRS')
axes[1].set_xlabel('Features')
axes[1].set_ylabel('Absolute Correlation')
#sets titles, lables and rotates x axis labels 45 degress for readability
axes[1].tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.savefig(os.path.join(script_dir, 'feature_correlations.png'), dpi=150, bbox_inches='tight')
print("Saved: feature_correlations.png")

# Split data
X_train, X_test, y_motor_train, y_motor_test, y_total_train, y_total_test = train_test_split(
    X, y_motor, y_total, test_size=0.2, random_state=42
    #splits data into 80% training and 20% testing
)

# Scale features
scaler = StandardScaler() #for normalization
X_train_scaled = scaler.fit_transform(X_train)
#fits scaler to training data ( learns mean/std) and transforms it(mean=0,std=1)
X_test_scaled = scaler.transform(X_test)
#transforms test data using same scaler (no data leakage)

print(f"\nTraining Set Size: {X_train_scaled.shape[0]}") #prints dataset size
print(f"Test Set Size: {X_test_scaled.shape[0]}") #prints dataset size

# Define models
print("\n" + "=" * 60)
print("MODEL DEFINITION")
print("=" * 60)

models = {
    'Linear Regression': LinearRegression(),
    'SVR': SVR(kernel='rbf', C=10, gamma='scale'),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    'XGBoost': xgb.XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1, learning_rate=0.1),
    'LightGBM': lgb.LGBMRegressor(n_estimators=100, random_state=42, n_jobs=-1, learning_rate=0.1, verbose=-1),
    'CatBoost': cb.CatBoostRegressor(n_estimators=100, random_state=42, learning_rate=0.1, verbose=False)

    #dictionary of 6 regression models, n_estimators=100 trees in ensemble models, 
    #n_jobs=-1 ->uses all CPU cores
    #learning rate=0.1, step size for gradient boosting
    #kernal='rbf' , radial basis function kernal for SVR
}

print(f"Total Models: {len(models)}")
for name in models.keys():
    print(f"  - {name}")

    #prints model count and names

# 10-fold cross-validation
print("\n" + "=" * 60)
print("10-FOLD CROSS-VALIDATION RESULTS")
print("=" * 60)

kf = KFold(n_splits=10, shuffle=True, random_state=42)
#creates 10 fold cross validation object
#shuffle=true randomly shuffles data before splitting
#random_State=42 ensures reproducibility
def evaluate_model_cv(model, X, y, model_name):
    cv_scores = cross_val_score(model, X, y, cv=kf, scoring='neg_mean_squared_error', n_jobs=-1)
    cv_rmse = np.sqrt(-cv_scores)
    cv_r2 = cross_val_score(model, X, y, cv=kf, scoring='r2', n_jobs=-1)
    
    print(f"\n{model_name}:")
    print(f"  RMSE: {cv_rmse.mean():.4f} (+/- {cv_rmse.std() * 2:.4f})")
    print(f"  R²: {cv_r2.mean():.4f} (+/- {cv_r2.std() * 2:.4f})")
    
    return {
        'model': model_name,
        'rmse_mean': cv_rmse.mean(),
        'rmse_std': cv_rmse.std(),
        'r2_mean': cv_r2.mean(),
        'r2_std': cv_r2.std()
    }

# Evaluate models for motor_UPDRS
print("\n--- motor_UPDRS Prediction ---")
motor_results = []
for name, model in models.items():
    result = evaluate_model_cv(model, X_train_scaled, y_motor_train, name)
    motor_results.append(result)

# Evaluate models for total_UPDRS
print("\n--- total_UPDRS Prediction ---")
total_results = []
for name, model in models.items():
    result = evaluate_model_cv(model, X_train_scaled, y_total_train, name)
    total_results.append(result)

# Stacking Ensemble
print("\n" + "=" * 60)
print("STACKING ENSEMBLE")
print("=" * 60)

# Define base estimators for stacking
estimators = [
    ('rf', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)),
    ('xgb', xgb.XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1, learning_rate=0.1)),
    ('lgb', lgb.LGBMRegressor(n_estimators=100, random_state=42, n_jobs=-1, learning_rate=0.1, verbose=-1)),
    ('cat', cb.CatBoostRegressor(n_estimators=100, random_state=42, learning_rate=0.1, verbose=False))
]

stacking_model = StackingRegressor(
    estimators=estimators,
    final_estimator=LinearRegression(),
    n_jobs=-1
)

# Evaluate stacking for motor_UPDRS
print("\n--- motor_UPDRS Prediction ---")
motor_stack_result = evaluate_model_cv(stacking_model, X_train_scaled, y_motor_train, 'Stacking Ensemble')
motor_results.append(motor_stack_result)

# Evaluate stacking for total_UPDRS
print("\n--- total_UPDRS Prediction ---")
total_stack_result = evaluate_model_cv(stacking_model, X_train_scaled, y_total_train, 'Stacking Ensemble')
total_results.append(total_stack_result)

# Convert results to DataFrame
motor_df = pd.DataFrame(motor_results).sort_values('rmse_mean')
total_df = pd.DataFrame(total_results).sort_values('rmse_mean')

print("\n" + "=" * 60)
print("MODEL COMPARISON SUMMARY")
print("=" * 60)

print("\nmotor_UPDRS - Ranked by RMSE:")
print(motor_df[['model', 'rmse_mean', 'rmse_std', 'r2_mean']].to_string(index=False))

print("\ntotal_UPDRS - Ranked by RMSE:")
print(total_df[['model', 'rmse_mean', 'rmse_std', 'r2_mean']].to_string(index=False))

# Train best models on full training set and evaluate on test set
print("\n" + "=" * 60)
print("TEST SET EVALUATION")
print("=" * 60)

best_motor_model_name = motor_df.iloc[0]['model']
best_total_model_name = total_df.iloc[0]['model']

print(f"\nBest model for motor_UPDRS: {best_motor_model_name}")
print(f"Best model for total_UPDRS: {best_total_model_name}")

# Get best models
if best_motor_model_name == 'Stacking Ensemble':
    best_motor_model = stacking_model
elif best_motor_model_name == 'Linear Regression':
    best_motor_model = models['Linear Regression']
elif best_motor_model_name == 'SVR':
    best_motor_model = models['SVR']
elif best_motor_model_name == 'Random Forest':
    best_motor_model = models['Random Forest']
elif best_motor_model_name == 'XGBoost':
    best_motor_model = models['XGBoost']
elif best_motor_model_name == 'LightGBM':
    best_motor_model = models['LightGBM']
elif best_motor_model_name == 'CatBoost':
    best_motor_model = models['CatBoost']

if best_total_model_name == 'Stacking Ensemble':
    best_total_model = stacking_model
elif best_total_model_name == 'Linear Regression':
    best_total_model = models['Linear Regression']
elif best_total_model_name == 'SVR':
    best_total_model = models['SVR']
elif best_total_model_name == 'Random Forest':
    best_total_model = models['Random Forest']
elif best_total_model_name == 'XGBoost':
    best_total_model = models['XGBoost']
elif best_total_model_name == 'LightGBM':
    best_total_model = models['LightGBM']
elif best_total_model_name == 'CatBoost':
    best_total_model = models['CatBoost']

# Train and evaluate best models
best_motor_model.fit(X_train_scaled, y_motor_train)
motor_pred = best_motor_model.predict(X_test_scaled)

best_total_model.fit(X_train_scaled, y_total_train)
total_pred = best_total_model.predict(X_test_scaled)

print("\n--- motor_UPDRS Test Results ---")
print(f"RMSE: {np.sqrt(mean_squared_error(y_motor_test, motor_pred)):.4f}")
print(f"MAE: {mean_absolute_error(y_motor_test, motor_pred):.4f}")
print(f"R²: {r2_score(y_motor_test, motor_pred):.4f}")

print("\n--- total_UPDRS Test Results ---")
print(f"RMSE: {np.sqrt(mean_squared_error(y_total_test, total_pred)):.4f}")
print(f"MAE: {mean_absolute_error(y_total_test, total_pred):.4f}")
print(f"R²: {r2_score(y_total_test, total_pred):.4f}")

# Prediction vs Actual plots
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
axes[0].scatter(y_motor_test, motor_pred, alpha=0.5)
axes[0].plot([y_motor_test.min(), y_motor_test.max()], [y_motor_test.min(), y_motor_test.max()], 'r--', lw=2)
axes[0].set_xlabel('Actual motor_UPDRS')
axes[0].set_ylabel('Predicted motor_UPDRS')
axes[0].set_title(f'motor_UPDRS: {best_motor_model_name}')
axes[0].grid(True, alpha=0.3)

axes[1].scatter(y_total_test, total_pred, alpha=0.5)
axes[1].plot([y_total_test.min(), y_total_test.max()], [y_total_test.min(), y_total_test.max()], 'r--', lw=2)
axes[1].set_xlabel('Actual total_UPDRS')
axes[1].set_ylabel('Predicted total_UPDRS')
axes[1].set_title(f'total_UPDRS: {best_total_model_name}')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(script_dir, 'prediction_vs_actual.png'), dpi=150, bbox_inches='tight')
print("Saved: prediction_vs_actual.png")

# Model comparison visualization
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

motor_df_sorted = motor_df.sort_values('rmse_mean')
axes[0].barh(motor_df_sorted['model'], motor_df_sorted['rmse_mean'], xerr=motor_df_sorted['rmse_std'], capsize=5, alpha=0.7)
axes[0].set_xlabel('RMSE')
axes[0].set_title('Model Comparison - motor_UPDRS (10-fold CV)')
axes[0].grid(True, alpha=0.3, axis='x')

total_df_sorted = total_df.sort_values('rmse_mean')
axes[1].barh(total_df_sorted['model'], total_df_sorted['rmse_mean'], xerr=total_df_sorted['rmse_std'], capsize=5, alpha=0.7)
axes[1].set_xlabel('RMSE')
axes[1].set_title('Model Comparison - total_UPDRS (10-fold CV)')
axes[1].grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig(os.path.join(script_dir, 'model_comparison.png'), dpi=150, bbox_inches='tight')
print("Saved: model_comparison.png")

print("\n" + "=" * 60)
print("PIPELINE COMPLETED SUCCESSFULLY")
print("=" * 60)
print("\nGenerated Files:")
print("  - target_distributions.png")
print("  - correlation_matrix.png")
print("  - feature_correlations.png")
print("  - model_comparison.png")
print("  - prediction_vs_actual.png")
