import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split, KFold, GridSearchCV, cross_val_score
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
print("PHASE 2: SHAP EXPLAINABILITY & HYPERPARAMETER TUNING")
print("=" * 60)

# Define features and targets
feature_cols = ['age', 'sex', 'test_time', 'Jitter(%)', 'Jitter(Abs)', 'Jitter:RAP', 
                'Jitter:PPQ5', 'Jitter:DDP', 'Shimmer', 'Shimmer(dB)', 'Shimmer:APQ3', 
                'Shimmer:APQ5', 'Shimmer:APQ11', 'Shimmer:DDA', 'NHR', 'HNR', 'RPDE', 'DFA', 'PPE']

X = df[feature_cols]
y_motor = df['motor_UPDRS']
y_total = df['total_UPDRS']

# Split data
X_train, X_test, y_motor_train, y_motor_test, y_total_train, y_total_test = train_test_split(
    X, y_motor, y_total, test_size=0.2, random_state=42
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Convert back to DataFrame for SHAP
X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=feature_cols)
X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=feature_cols)

print("\n" + "=" * 60)
print("HYPERPARAMETER TUNING")
print("=" * 60)

# Define parameter grids
param_grids = {
    'XGBoost': {
        'n_estimators': [100, 200, 300],
        'learning_rate': [0.01, 0.1, 0.2],
        'max_depth': [3, 5, 7],
        'subsample': [0.8, 1.0]
    },
    'LightGBM': {
        'n_estimators': [100, 200, 300],
        'learning_rate': [0.01, 0.1, 0.2],
        'max_depth': [3, 5, 7],
        'num_leaves': [31, 50, 70]
    },
    'CatBoost': {
        'iterations': [100, 200, 300],
        'learning_rate': [0.01, 0.1, 0.2],
        'depth': [4, 6, 8]
    },
    'Random Forest': {
        'n_estimators': [100, 200, 300],
        'max_depth': [None, 10, 20],
        'min_samples_split': [2, 5, 10]
    },
    'SVR': {
        'C': [1, 10, 100],
        'gamma': ['scale', 'auto'],
        'kernel': ['rbf']
    }
}

# Models for tuning
tuning_models = {
    'XGBoost': xgb.XGBRegressor(random_state=42, n_jobs=-1),
    'LightGBM': lgb.LGBMRegressor(random_state=42, n_jobs=-1, verbose=-1),
    'CatBoost': cb.CatBoostRegressor(random_state=42, verbose=False),
    'Random Forest': RandomForestRegressor(random_state=42, n_jobs=-1),
    'SVR': SVR()
}

# Perform hyperparameter tuning for motor_UPDRS
print("\n--- Tuning for motor_UPDRS ---")
best_params_motor = {}
best_scores_motor = {}

for name, model in tuning_models.items():
    print(f"\nTuning {name}...")
    grid_search = GridSearchCV(
        model, 
        param_grids[name], 
        cv=5, 
        scoring='neg_mean_squared_error',
        n_jobs=-1,
        verbose=1
    )
    grid_search.fit(X_train_scaled, y_motor_train)
    
    best_params_motor[name] = grid_search.best_params_
    best_scores_motor[name] = np.sqrt(-grid_search.best_score_)
    
    print(f"  Best RMSE: {best_scores_motor[name]:.4f}")
    print(f"  Best Parameters: {grid_search.best_params_}")

# Perform hyperparameter tuning for total_UPDRS
print("\n--- Tuning for total_UPDRS ---")
best_params_total = {}
best_scores_total = {}

for name, model in tuning_models.items():
    print(f"\nTuning {name}...")
    grid_search = GridSearchCV(
        model, 
        param_grids[name], 
        cv=5, 
        scoring='neg_mean_squared_error',
        n_jobs=-1,
        verbose=1
    )
    grid_search.fit(X_train_scaled, y_total_train)
    
    best_params_total[name] = grid_search.best_params_
    best_scores_total[name] = np.sqrt(-grid_search.best_score_)
    
    print(f"  Best RMSE: {best_scores_total[name]:.4f}")
    print(f"  Best Parameters: {grid_search.best_params_}")

# Summary of tuning results
print("\n" + "=" * 60)
print("HYPERPARAMETER TUNING SUMMARY")
print("=" * 60)

print("\nmotor_UPDRS - Best Models:")
motor_tuning_results = pd.DataFrame({
    'Model': list(best_scores_motor.keys()),
    'Best RMSE': list(best_scores_motor.values())
}).sort_values('Best RMSE')
print(motor_tuning_results.to_string(index=False))

print("\ntotal_UPDRS - Best Models:")
total_tuning_results = pd.DataFrame({
    'Model': list(best_scores_total.keys()),
    'Best RMSE': list(best_scores_total.values())
}).sort_values('Best RMSE')
print(total_tuning_results.to_string(index=False))

# Train best tuned models
print("\n" + "=" * 60)
print("TRAINING BEST TUNED MODELS")
print("=" * 60)

# Get best model for motor_UPDRS
best_motor_name = motor_tuning_results.iloc[0]['Model']
if best_motor_name == 'XGBoost':
    best_motor_model = xgb.XGBRegressor(**best_params_motor[best_motor_name], random_state=42, n_jobs=-1)
elif best_motor_name == 'LightGBM':
    best_motor_model = lgb.LGBMRegressor(**best_params_motor[best_motor_name], random_state=42, n_jobs=-1, verbose=-1)
elif best_motor_name == 'CatBoost':
    best_motor_model = cb.CatBoostRegressor(**best_params_motor[best_motor_name], random_state=42, verbose=False)
elif best_motor_name == 'Random Forest':
    best_motor_model = RandomForestRegressor(**best_params_motor[best_motor_name], random_state=42, n_jobs=-1)
elif best_motor_name == 'SVR':
    best_motor_model = SVR(**best_params_motor[best_motor_name])

# Get best model for total_UPDRS
best_total_name = total_tuning_results.iloc[0]['Model']
if best_total_name == 'XGBoost':
    best_total_model = xgb.XGBRegressor(**best_params_total[best_total_name], random_state=42, n_jobs=-1)
elif best_total_name == 'LightGBM':
    best_total_model = lgb.LGBMRegressor(**best_params_total[best_total_name], random_state=42, n_jobs=-1, verbose=-1)
elif best_total_name == 'CatBoost':
    best_total_model = cb.CatBoostRegressor(**best_params_total[best_total_name], random_state=42, verbose=False)
elif best_total_name == 'Random Forest':
    best_total_model = RandomForestRegressor(**best_params_total[best_total_name], random_state=42, n_jobs=-1)
elif best_total_name == 'SVR':
    best_total_model = SVR(**best_params_total[best_total_name])

print(f"\nBest tuned model for motor_UPDRS: {best_motor_name}")
print(f"Best tuned model for total_UPDRS: {best_total_name}")

# Train models
best_motor_model.fit(X_train_scaled, y_motor_train)
best_total_model.fit(X_train_scaled, y_total_train)

# Evaluate on test set
motor_pred = best_motor_model.predict(X_test_scaled)
total_pred = best_total_model.predict(X_test_scaled)

print("\n--- Test Set Performance ---")
print(f"\nmotor_UPDRS ({best_motor_name}):")
print(f"  RMSE: {np.sqrt(mean_squared_error(y_motor_test, motor_pred)):.4f}")
print(f"  MAE: {mean_absolute_error(y_motor_test, motor_pred):.4f}")
print(f"  R²: {r2_score(y_motor_test, motor_pred):.4f}")

print(f"\ntotal_UPDRS ({best_total_name}):")
print(f"  RMSE: {np.sqrt(mean_squared_error(y_total_test, total_pred)):.4f}")
print(f"  MAE: {mean_absolute_error(y_total_test, total_pred):.4f}")
print(f"  R²: {r2_score(y_total_test, total_pred):.4f}")

print("\n" + "=" * 60)
print("SHAP EXPLAINABILITY")
print("=" * 60)

# SHAP analysis for motor_UPDRS
print("\n--- SHAP Analysis for motor_UPDRS ---")
try:
    explainer_motor = shap.Explainer(best_motor_model, X_train_scaled_df)
    shap_values_motor = explainer_motor(X_test_scaled_df)
    
    # Summary plot
    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values_motor, X_test_scaled_df, show=False)
    plt.title(f'SHAP Summary - motor_UPDRS ({best_motor_name})')
    plt.tight_layout()
    plt.savefig(os.path.join(script_dir, 'shap_summary_motor.png'), dpi=150, bbox_inches='tight')
    print("Saved: shap_summary_motor.png")
    
    # Feature importance plot
    plt.figure(figsize=(10, 6))
    shap.plots.bar(shap_values_motor, show=False)
    plt.title(f'SHAP Feature Importance - motor_UPDRS ({best_motor_name})')
    plt.tight_layout()
    plt.savefig(os.path.join(script_dir, 'shap_importance_motor.png'), dpi=150, bbox_inches='tight')
    print("Saved: shap_importance_motor.png")
    
except Exception as e:
    print(f"SHAP analysis for motor_UPDRS failed: {e}")
    print("Using TreeExplainer as fallback...")
    try:
        explainer_motor = shap.TreeExplainer(best_motor_model)
        shap_values_motor = explainer_motor.shap_values(X_test_scaled)
        
        plt.figure(figsize=(12, 8))
        shap.summary_plot(shap_values_motor, X_test_scaled_df, show=False)
        plt.title(f'SHAP Summary - motor_UPDRS ({best_motor_name})')
        plt.tight_layout()
        plt.savefig(os.path.join(script_dir, 'shap_summary_motor.png'), dpi=150, bbox_inches='tight')
        print("Saved: shap_summary_motor.png")
        
    except Exception as e2:
        print(f"TreeExplainer also failed: {e2}")

# SHAP analysis for total_UPDRS
print("\n--- SHAP Analysis for total_UPDRS ---")
try:
    explainer_total = shap.Explainer(best_total_model, X_train_scaled_df)
    shap_values_total = explainer_total(X_test_scaled_df)
    
    # Summary plot
    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values_total, X_test_scaled_df, show=False)
    plt.title(f'SHAP Summary - total_UPDRS ({best_total_name})')
    plt.tight_layout()
    plt.savefig(os.path.join(script_dir, 'shap_summary_total.png'), dpi=150, bbox_inches='tight')
    print("Saved: shap_summary_total.png")
    
    # Feature importance plot
    plt.figure(figsize=(10, 6))
    shap.plots.bar(shap_values_total, show=False)
    plt.title(f'SHAP Feature Importance - total_UPDRS ({best_total_name})')
    plt.tight_layout()
    plt.savefig(os.path.join(script_dir, 'shap_importance_total.png'), dpi=150, bbox_inches='tight')
    print("Saved: shap_importance_total.png")
    
except Exception as e:
    print(f"SHAP analysis for total_UPDRS failed: {e}")
    print("Using TreeExplainer as fallback...")
    try:
        explainer_total = shap.TreeExplainer(best_total_model)
        shap_values_total = explainer_total.shap_values(X_test_scaled)
        
        plt.figure(figsize=(12, 8))
        shap.summary_plot(shap_values_total, X_test_scaled_df, show=False)
        plt.title(f'SHAP Summary - total_UPDRS ({best_total_name})')
        plt.tight_layout()
        plt.savefig(os.path.join(script_dir, 'shap_summary_total.png'), dpi=150, bbox_inches='tight')
        print("Saved: shap_summary_total.png")
        
    except Exception as e2:
        print(f"TreeExplainer also failed: {e2}")

print("\n" + "=" * 60)
print("PHASE 2 COMPLETED SUCCESSFULLY")
print("=" * 60)
print("\nGenerated Files:")
print("  - shap_summary_motor.png")
print("  - shap_importance_motor.png")
print("  - shap_summary_total.png")
print("  - shap_importance_total.png")
