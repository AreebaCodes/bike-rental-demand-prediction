import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# Load the cleaned dataset from Phase 3
df = pd.read_csv('bike_sharing_cleaned.csv')

# 1. Feature / Target Separation
X = df.drop(columns=['cnt'])  # Features
y = df['cnt']  # Target variable (total rental count)

print('--- 1. FEATURE / TARGET SEPARATION ---')
print(f'Features (X) shape: {X.shape}')
print(f'Target (y) shape:   {y.shape}')

# 2. Train / Test Split (80% Training, 20% Testing)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print('\n--- 2. TRAIN / TEST SPLIT ---')
print(f'X_train shape: {X_train.shape} | y_train shape: {y_train.shape}')
print(f'X_test shape:  {X_test.shape}  | y_test shape:  {y_test.shape}')

# 3. Model Training (Linear Regression)
model = LinearRegression()
model.fit(X_train, y_train)

print('\n--- 3. MODEL TRAINING ---')
print('Linear Regression model trained successfully!')
print(f'Model Intercept: {model.intercept_:.2f}')
print(f'Training R² Score: {model.score(X_train, y_train):.4f}')

# 4. Sample Predictions
y_pred = model.predict(X_test)

results = pd.DataFrame({
    'Actual_Rentals': y_test.values[:10],
    'Predicted_Rentals': y_pred[:10].round(1),
})

print('\n--- 4. SAMPLE PREDICTIONS (FIRST 10 TEST ROWS) ---')
print(results.to_string(index=False))

# 5. Model Evaluation (Day 21)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print('\n--- 5. MODEL EVALUATION (TEST DATA) ---')
print(f'MAE:      {mae:.4f}')
print(f'MSE:      {mse:.4f}')
print(f'RMSE:     {rmse:.4f}')
print(f'R² Score: {r2:.4f}')

# Actual vs Predicted Chart
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.4, color='royalblue', label='Predictions')
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    'r--',
    lw=2,
    label='Ideal Fit (Actual = Predicted)',
)
plt.xlabel('Actual Rentals (cnt)')
plt.ylabel('Predicted Rentals')
plt.title('Actual vs. Predicted Bike Rentals')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('day21_actual_vs_predicted.png', dpi=300)
plt.show()
