
# ============================================================
# PIPELINE ESG – GRIDSEARCH (RF + XGBOOST) + SVD
# ============================================================

# ============================================================
# 1. IMPORTATION DES LIBRAIRIES
# ============================================================
import pandas as pd
import numpy as np
import os

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectFromModel
from sklearn.decomposition import TruncatedSVD
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge

from xgboost import XGBRegressor

# ============================================================
# 2. FONCTION DE DIAGNOSTIC OVERFITTING
# ============================================================
def overfitting_check(model_name, y_train, y_train_pred, y_test, y_test_pred):
    r2_train = r2_score(y_train, y_train_pred)
    r2_test = r2_score(y_test, y_test_pred)
    print(f"\nDiagnostic {model_name}:")
    print(f"R² Train: {r2_train:.4f}")
    print(f"R² Test : {r2_test:.4f}")
    if r2_train - r2_test > 0.1:
        print("⚠️ Risque de surapprentissage détecté")
    else:
        print("✅ Pas de surapprentissage significatif")

# ============================================================
# 3. CHARGEMENT DU DATASET
# ============================================================
dataset_path = "data/esg_dataset.csv"
if not os.path.exists(dataset_path):
    dataset_path = "esg_dataset.csv"

df = pd.read_csv(dataset_path)

categorical_columns = ['Sector']

# ============================================================
# 4. NETTOYAGE DES DONNÉES
# ============================================================
for col in df.columns:
    if df[col].dtype == 'object' and col not in categorical_columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

df = df.dropna(subset=['ESG_Score'])

df = pd.get_dummies(df, columns=categorical_columns, drop_first=True)

# ============================================================
# 5. TRAITEMENT DES OUTLIERS (IQR)
# ============================================================
numeric_features = df.select_dtypes(include=np.number).columns.tolist()
numeric_features.remove('ESG_Score')
if 'Company_ID' in numeric_features:
    numeric_features.remove('Company_ID')

for col in numeric_features:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    df[col] = np.clip(df[col], lower, upper)

# ============================================================
# 6. DÉFINITION X / y
# ============================================================
features = df.select_dtypes(include=np.number).columns.tolist()
features.remove('ESG_Score')
if 'Company_ID' in features:
    features.remove('Company_ID')

X = df[features]
y = df['ESG_Score']

# ============================================================
# 7. TRAIN / TEST SPLIT
# ============================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ============================================================
# 8. FEATURE SELECTION
# ============================================================
selector = SelectFromModel(
    RandomForestRegressor(n_estimators=300, random_state=42),
    threshold="median"
)

selector.fit(X_train, y_train)
selected_features = X_train.columns[selector.get_support()]

X_train = X_train[selected_features]
X_test = X_test[selected_features]

print("Features sélectionnées :", list(selected_features))

# ============================================================
# 9. RANDOM FOREST – GRIDSEARCH
# ============================================================
rf = RandomForestRegressor(random_state=42)

rf_param_grid = {
    'n_estimators': [150, 250],
    'max_depth': [3, 5, None],
    'min_samples_split': [10, 20],
    'min_samples_leaf': [5, 10],
    'max_features': ['sqrt']
}

grid_rf = GridSearchCV(rf, rf_param_grid, cv=5, scoring='r2', n_jobs=-1)

grid_rf.fit(X_train, y_train)
best_rf = grid_rf.best_estimator_

rf_train_preds = best_rf.predict(X_train)
rf_test_preds = best_rf.predict(X_test)

# ============================================================
# 10. XGBOOST – GRIDSEARCH
# ============================================================
xgb_model = XGBRegressor(
    objective='reg:squarederror',
    n_estimators=1000,
    learning_rate=0.01,
    random_state=42
)

xgb_param_grid = {
    'max_depth': [2, 3],
    'subsample': [0.7, 0.8],
    'colsample_bytree': [0.7, 0.8],
    'reg_alpha': [10, 20],
    'reg_lambda': [10, 20]
}

grid_xgb = GridSearchCV(xgb_model, xgb_param_grid, cv=3, scoring='r2', n_jobs=-1)

grid_xgb.fit(X_train, y_train)
best_xgb = grid_xgb.best_estimator_

xgb_train_preds = best_xgb.predict(X_train)
xgb_test_preds = best_xgb.predict(X_test)

# ============================================================
# 11. SVD + RIDGE (ANTI-OVERFITTING)
# ============================================================
svd_ridge = Pipeline([
    ('svd', TruncatedSVD(n_components=3, random_state=42)),
    ('ridge', Ridge(alpha=10))
])

svd_ridge.fit(X_train, y_train)

svd_train_preds = svd_ridge.predict(X_train)
svd_test_preds = svd_ridge.predict(X_test)

# ============================================================
# 12. MÉTRIQUES
# ============================================================
def compute_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    return r2, rmse, mae, mape

rf_metrics = compute_metrics(y_test, rf_test_preds)
xgb_metrics = compute_metrics(y_test, xgb_test_preds)
svd_metrics = compute_metrics(y_test, svd_test_preds)

# ============================================================
# 13. DIAGNOSTIC OVERFITTING
# ============================================================
overfitting_check("Random Forest", y_train, rf_train_preds, y_test, rf_test_preds)
overfitting_check("XGBoost", y_train, xgb_train_preds, y_test, xgb_test_preds)
overfitting_check("SVD + Ridge", y_train, svd_train_preds, y_test, svd_test_preds)

# ============================================================
# 14. SAUVEGARDE DES RÉSULTATS
# ============================================================
os.makedirs("prediction_sans_cls", exist_ok=True)

metrics_df = pd.DataFrame([
    ['Random Forest', *rf_metrics],
    ['XGBoost', *xgb_metrics],
    ['SVD + Ridge', *svd_metrics]
], columns=['Model', 'R2', 'RMSE', 'MAE', 'MAPE'])

metrics_df.to_csv("prediction_sans_cls/metrics_sans_clustering.csv", index=False)

pred_df = pd.DataFrame({
    'True_Value': y_test.values,
    'RF_Predicted': rf_test_preds,
    'XGB_Predicted': xgb_test_preds,
    'SVD_Predicted': svd_test_preds
})

pred_df.to_csv("prediction_sans_cls/predictions_sans_clustering.csv", index=False)

print("\nPipeline exécuté avec succès – GridSearch + SVD")
