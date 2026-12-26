"""
Gradient Descent: Predicting Car Prices
------------------------------------------------------------------------------
A comprehensive implementation of Linear Regression optimized via Batch, 
Mini-Batch, and Stochastic Gradient Descent (SGD) from scratch using NumPy.
Includes hyperparameter tuning, Scikit-Learn comparison, polynomial feature engineering,
and visualization plots.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Set aesthetic visual theme
sns.set_theme(style="whitegrid")
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
np.random.seed(42)

# =============================================================================
# 1. DATA LOADING AND EXPLORATION
# =============================================================================
print("=" * 80)
print("STEP 1: DATA LOADING AND EXPLORATION")
print("=" * 80)

data_path = "data/car_price.csv"

# Load dataset or create a representative synthetic dataset if file is not found
if os.path.exists(data_path):
    print(f"Loading dataset from '{data_path}'...")
    df = pd.read_csv(data_path)
else:
    print(f"Dataset file '{data_path}' not found. Generating a synthetic car price dataset...")
    os.makedirs("data", exist_ok=True)
    n_samples = 300
    horsepower = np.random.uniform(60, 250, n_samples)
    engine_size = np.random.uniform(90, 320, n_samples)
    curb_weight = np.random.uniform(1800, 4000, n_samples)
    highway_mpg = np.random.uniform(16, 50, n_samples)
    
    # Target price with non-linear relationships and noise
    price = (
        10000 
        + 120 * horsepower 
        + 45 * engine_size 
        + 4.5 * curb_weight 
        - 180 * highway_mpg 
        + 0.15 * (horsepower ** 2) 
        + np.random.normal(0, 1500, n_samples)
    )
    
    df = pd.DataFrame({
        'horsepower': horsepower,
        'engine_size': engine_size,
        'curb_weight': curb_weight,
        'highway_mpg': highway_mpg,
        'price': price
    })
    df.to_csv(data_path, index=False)
    print(f"Synthetic dataset created and saved to '{data_path}'.")

# Dataset Exploration
print("\nFirst 5 rows of the dataset:")
print(df.head())

print(f"\nDataset Shape: {df.shape[0]} rows, {df.shape[1]} columns")

print("\nMissing values per column:")
print(df.isnull().sum())

# Handle missing values if any
if df.isnull().sum().sum() > 0:
    df = df.fillna(df.median(numeric_only=True))
    print("Missing values imputed with median.")

# Feature & Target Selection
feature_cols = [c for c in df.columns if c != 'price' and pd.api.types.is_numeric_dtype(df[c].dtype)]
target_col = 'price'

X = df[feature_cols].values
y = df[target_col].values.reshape(-1, 1)

# Train/Test Split (80% train, 20% test)
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# Feature Normalization / Scaling
scaler_X = StandardScaler()
X_train = scaler_X.fit_transform(X_train_raw)
X_test = scaler_X.transform(X_test_raw)

scaler_y = StandardScaler()
y_train_scaled = scaler_y.fit_transform(y_train)
y_test_scaled = scaler_y.transform(y_test)

print(f"\nFeatures scaled using StandardScaler across {len(feature_cols)} predictor columns.")

# =============================================================================
# 2. DEFINE LINEAR REGRESSION & GRADIENT DESCENT IMPLEMENTATION
# =============================================================================
print("\n" + "=" * 80)
print("STEP 2 & 3: CUSTOM GRADIENT DESCENT IMPLEMENTATIONS")
print("=" * 80)

class CustomLinearRegressionGD:
    """
    Linear Regression model optimized using custom Gradient Descent implementations.
    """
    def __init__(self, learning_rate=0.01, iterations=1000, mode='batch', batch_size=32):
        self.lr = learning_rate
        self.iterations = iterations
        self.mode = mode
        self.batch_size = batch_size
        self.weights = None
        self.bias = None
        self.cost_history = []

    def compute_cost(self, X, y):
        """Mean Squared Error (MSE) Cost Function."""
        m = len(y)
        predictions = X.dot(self.weights) + self.bias
        cost = (1 / (2 * m)) * np.sum((predictions - y) ** 2)
        return cost

    def fit(self, X, y):
        m, n = X.shape
        self.weights = np.zeros((n, 1))
        self.bias = 0.0
        self.cost_history = []

        for i in range(self.iterations):
            if self.mode == 'batch':
                # Batch Gradient Descent (entire dataset)
                y_pred = X.dot(self.weights) + self.bias
                dw = (1 / m) * X.T.dot(y_pred - y)
                db = (1 / m) * np.sum(y_pred - y)
                
                self.weights -= self.lr * dw
                self.bias -= self.lr * db

            elif self.mode == 'minibatch':
                # Mini-Batch Gradient Descent
                indices = np.random.permutation(m)
                X_shuffled = X[indices]
                y_shuffled = y[indices]
                
                for k in range(0, m, self.batch_size):
                    X_b = X_shuffled[k:k + self.batch_size]
                    y_b = y_shuffled[k:k + self.batch_size]
                    m_b = len(y_b)
                    
                    y_pred = X_b.dot(self.weights) + self.bias
                    dw = (1 / m_b) * X_b.T.dot(y_pred - y_b)
                    db = (1 / m_b) * np.sum(y_pred - y_b)
                    
                    self.weights -= self.lr * dw
                    self.bias -= self.lr * db

            elif self.mode == 'sgd':
                # Stochastic Gradient Descent (sample by sample)
                indices = np.random.permutation(m)
                for idx in indices:
                    x_i = X[idx:idx+1]
                    y_i = y[idx:idx+1]
                    
                    y_pred = x_i.dot(self.weights) + self.bias
                    dw = x_i.T.dot(y_pred - y_i)
                    db = np.sum(y_pred - y_i)
                    
                    self.weights -= self.lr * dw
                    self.bias -= self.lr * db

            current_cost = self.compute_cost(X, y)
            self.cost_history.append(current_cost)

        return self

    def predict(self, X):
        return X.dot(self.weights) + self.bias

print("Custom Linear Regression class built supporting Batch, Mini-Batch, and SGD.")

# =============================================================================
# 4. EXPERIMENT WITH HYPERPARAMETERS (LEARNING RATES)
# =============================================================================
print("\n" + "=" * 80)
print("STEP 4: EXPERIMENT WITH LEARNING RATES")
print("=" * 80)

learning_rates = [0.001, 0.01, 0.1, 0.5]
lr_histories = {}

plt.figure(figsize=(10, 5))
for alpha in learning_rates:
    model_lr = CustomLinearRegressionGD(learning_rate=alpha, iterations=200, mode='batch')
    model_lr.fit(X_train, y_train_scaled)
    lr_histories[alpha] = model_lr.cost_history
    plt.plot(range(1, 201), model_lr.cost_history, label=f'α = {alpha}')

plt.title("Cost Function Convergence Across Different Learning Rates (α)")
plt.xlabel("Iterations")
plt.ylabel("Cost (MSE)")
plt.yscale("log")
plt.legend()
plt.tight_layout()
plt.show()

print("Learning rate experiment complete. Higher alpha (e.g., 0.1, 0.5) converges faster if stable.")

# =============================================================================
# 5. MODEL TRAINING AND EVALUATION (BATCH GD BASELINE)
# =============================================================================
print("\n" + "=" * 80)
print("STEP 5: MODEL EVALUATION (BATCH GRADIENT DESCENT)")
print("=" * 80)

batch_model = CustomLinearRegressionGD(learning_rate=0.05, iterations=500, mode='batch')
batch_model.fit(X_train, y_train_scaled)

# Predictions in original target scale
y_train_pred_scaled = batch_model.predict(X_train)
y_test_pred_scaled = batch_model.predict(X_test)

y_train_pred = scaler_y.inverse_transform(y_train_pred_scaled)
y_test_pred = scaler_y.inverse_transform(y_test_pred_scaled)

mse_train = mean_squared_error(y_train, y_train_pred)
r2_train = r2_score(y_train, y_train_pred)

mse_test = mean_squared_error(y_test, y_test_pred)
r2_test = r2_score(y_test, y_test_pred)

print(f"Train MSE : ${mse_train:,.2f} | Train R²: {r2_train:.4f}")
print(f"Test MSE  : ${mse_test:,.2f} | Test R² : {r2_test:.4f}")

# Sample prediction comparison table
comparison_df = pd.DataFrame({
    'Actual Price': y_test.flatten()[:5],
    'Predicted Price': y_test_pred.flatten()[:5],
    'Difference': np.abs(y_test.flatten()[:5] - y_test_pred.flatten()[:5])
})
print("\nSample Test Prediction Comparisons:")
print(comparison_df.to_string(index=False))

# =============================================================================
# BONUS CHALLENGES: MINI-BATCH, SGD, SKLEARN & POLYNOMIAL FEATURES
# =============================================================================
print("\n" + "=" * 80)
print("BONUS CHALLENGES: COMPARING OPTIMIZATION TECHNIQUES & POLYNOMIAL FEATURES")
print("=" * 80)

# 1. Mini-Batch GD
minibatch_model = CustomLinearRegressionGD(learning_rate=0.01, iterations=500, mode='minibatch', batch_size=32)
minibatch_model.fit(X_train, y_train_scaled)
y_test_pred_mb = scaler_y.inverse_transform(minibatch_model.predict(X_test))
mse_mb = mean_squared_error(y_test, y_test_pred_mb)
r2_mb = r2_score(y_test, y_test_pred_mb)

# 2. Stochastic GD
sgd_model = CustomLinearRegressionGD(learning_rate=0.005, iterations=200, mode='sgd')
sgd_model.fit(X_train, y_train_scaled)
y_test_pred_sgd = scaler_y.inverse_transform(sgd_model.predict(X_test))
mse_sgd = mean_squared_error(y_test, y_test_pred_sgd)
r2_sgd = r2_score(y_test, y_test_pred_sgd)

# 3. Scikit-Learn LinearRegression
sklearn_model = LinearRegression()
sklearn_model.fit(X_train, y_train_scaled)
y_test_pred_sk = scaler_y.inverse_transform(sklearn_model.predict(X_test))
mse_sk = mean_squared_error(y_test, y_test_pred_sk)
r2_sk = r2_score(y_test, y_test_pred_sk)

# 4. Polynomial Features (Degree 2)
poly = PolynomialFeatures(degree=2, include_bias=False)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

poly_model = CustomLinearRegressionGD(learning_rate=0.01, iterations=1000, mode='batch')
poly_model.fit(X_train_poly, y_train_scaled)
y_test_pred_poly = scaler_y.inverse_transform(poly_model.predict(X_test_poly))
mse_poly = mean_squared_error(y_test, y_test_pred_poly)
r2_poly = r2_score(y_test, y_test_pred_poly)

# Optimization Summary Table
summary_table = pd.DataFrame({
    'Method / Model': ['Batch GD', 'Mini-Batch GD', 'Stochastic GD (SGD)', 'Sklearn LinearRegression', 'Polynomial GD (Degree 2)'],
    'Test MSE ($)': [mse_test, mse_mb, mse_sgd, mse_sk, mse_poly],
    'Test R² Score': [r2_test, r2_mb, r2_sgd, r2_sk, r2_poly]
})

print("\nMethod Performance Summary:")
print(summary_table.to_string(index=False))

# =============================================================================
# 6. VISUALIZATIONS
# =============================================================================
print("\n" + "=" * 80)
print("STEP 6: VISUALIZATIONS")
print("=" * 80)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Plot 1: Convergence Curves Comparison
axes[0].plot(batch_model.cost_history, label='Batch GD', color='blue')
axes[0].plot(minibatch_model.cost_history, label='Mini-Batch GD', color='green', alpha=0.7)
axes[0].plot(sgd_model.cost_history[:200], label='SGD', color='orange', alpha=0.5)
axes[0].set_title('Cost Convergence Comparison')
axes[0].set_xlabel('Iterations')
axes[0].set_ylabel('Cost (MSE)')
axes[0].set_yscale('log')
axes[0].legend()

# Plot 2: Actual vs Predicted Prices
axes[1].scatter(y_test, y_test_pred, alpha=0.7, color='tab:blue', label='Batch GD Predictions')
min_p, max_p = min(y_test.min(), y_test_pred.min()), max(y_test.max(), y_test_pred.max())
axes[1].plot([min_p, max_p], [min_p, max_p], 'r--', lw=2, label='Perfect Fit (y=x)')
axes[1].set_title('Actual vs Predicted Prices')
axes[1].set_xlabel('Actual Price ($)')
axes[1].set_ylabel('Predicted Price ($)')
axes[1].legend()

# Plot 3: Key Feature (Horsepower) vs Price
hp_idx = feature_cols.index('horsepower') if 'horsepower' in feature_cols else 0
hp_test_raw = scaler_X.inverse_transform(X_test)[:, hp_idx]

axes[2].scatter(hp_test_raw, y_test, alpha=0.6, color='gray', label='Actual Data')
axes[2].scatter(hp_test_raw, y_test_pred, color='tab:blue', alpha=0.8, label='Linear Model Preds')
axes[2].scatter(hp_test_raw, y_test_pred_poly, color='tab:red', alpha=0.8, label='Poly Model Preds')
axes[2].set_title('Horsepower vs Car Price')
axes[2].set_xlabel('Horsepower')
axes[2].set_ylabel('Price ($)')
axes[2].legend()

plt.tight_layout()
plt.show()