# ============================================================
# STOCK HEALTH PREDICTION PROJECT (FINAL WORKING VERSION)
# ============================================================

# ========================
# 1. Import Libraries
# ========================
import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

# ========================
# 2. Download Stock Data
# ========================
print("Downloading stock data...")

df = yf.download("AAPL", start="2015-01-01", end="2024-01-01")

# ✅ FIX: Remove multi-level columns if present
try:
    df.columns = df.columns.get_level_values(0)
except:
    pass

df.to_csv("raw_stock_data.csv")
print("Raw data saved as raw_stock_data.csv")

# ========================
# 3. Data Cleaning
# ========================
print("Cleaning data...")

df.dropna(inplace=True)
df.drop_duplicates(inplace=True)
df.reset_index(inplace=True)

print("Data cleaned")

# ========================
# 4. Feature Engineering
# ========================
print("Creating features...")

# Daily Return
df['Daily_Return'] = df['Close'].pct_change()

# Moving Averages
df['MA_10'] = df['Close'].rolling(window=10).mean()
df['MA_50'] = df['Close'].rolling(window=50).mean()

# Volatility
df['Volatility'] = df['Daily_Return'].rolling(window=10).std()

# RSI Indicator
delta = df['Close'].diff()
gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
rs = gain / loss
df['RSI'] = 100 - (100 / (1 + rs))

# ========================
# 5. Create Target Variable
# ========================
print("Creating target variable...")

df['Future_Close'] = df['Close'].shift(-30)

# ✅ FIX: Ensure single column math
df['Growth_%'] = (df['Future_Close'] - df['Close']) / df['Close']

# Healthy = 1, Risky = 0
df['Health'] = df['Growth_%'].apply(lambda x: 1 if x > 0.05 else 0)

# ========================
# 6. Remove Missing Values
# ========================
df.dropna(inplace=True)

# ========================
# 7. Select Features & Target
# ========================
features = ['Daily_Return', 'MA_10', 'MA_50', 'Volatility', 'RSI']

X = df[features]
y = df['Health']

# ========================
# 8. Handle Class Imbalance
# ========================
print("Balancing classes using SMOTE...")

smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

# ========================
# 9. Train-Test Split
# ========================
X_train, X_test, y_train, y_test = train_test_split(
    X_resampled, y_resampled,
    test_size=0.2,
    random_state=42
)

# ========================
# 10. Train Random Forest
# ========================
print("Training Random Forest...")

rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

# ========================
# 11. Train XGBoost
# ========================
print("Training XGBoost...")

xgb_model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
xgb_model.fit(X_train, y_train)

xgb_pred = xgb_model.predict(X_test)

# ========================
# 12. Model Evaluation
# ========================
print("\n========== MODEL PERFORMANCE ==========\n")

print("Random Forest Accuracy:", accuracy_score(y_test, rf_pred))
print("XGBoost Accuracy:", accuracy_score(y_test, xgb_pred))

print("\nRandom Forest Report:\n", classification_report(y_test, rf_pred))
print("\nXGBoost Report:\n", classification_report(y_test, xgb_pred))

print("\nRandom Forest Confusion Matrix:\n", confusion_matrix(y_test, rf_pred))
print("\nXGBoost Confusion Matrix:\n", confusion_matrix(y_test, xgb_pred))

# ========================
# 13. Predictions on Full Data
# ========================
print("\nMaking final predictions...")

df['RF_Prediction'] = rf_model.predict(X)
df['XGB_Prediction'] = xgb_model.predict(X)

# ========================
# 14. Feature Importance Plot
# ========================
print("Generating feature importance plot...")

importances = rf_model.feature_importances_
feature_names = features

plt.figure()
plt.bar(feature_names, importances)
plt.title("Feature Importance (Random Forest)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.close()

# ========================
# 15. Save Final Dataset
# ========================
df.to_csv("final_stock_health_predictions.csv", index=False)

print("\n✅ Project Completed Successfully!")
print("📁 Files Generated:")
print("   • raw_stock_data.csv")
print("   • final_stock_health_predictions.csv")
print("   • feature_importance.png")
print("\n📊 Upload final_stock_health_predictions.csv to Power BI")
print("=======================================================")