import json

def create_notebook():
    notebook = {
        "cells": [],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {
                    "name": "ipython",
                    "version": 3
                },
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.10.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }

    def add_markdown(text):
        lines = [line + '\n' for line in text.split('\n')]
        if lines:
            lines[-1] = lines[-1][:-1]
        notebook["cells"].append({
            "cell_type": "markdown",
            "metadata": {},
            "source": lines
        })

    def add_code(text):
        lines = [line + '\n' for line in text.split('\n')]
        if lines:
            lines[-1] = lines[-1][:-1]
        notebook["cells"].append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": lines
        })

    add_markdown("# Lab 14: Linear Regression Tasks\nThis notebook contains the code for all 8 tasks related to Linear Regression.")

    add_code("""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')""")

    # Task 1
    add_markdown("## Task 1: Basic Understanding of Linear Regression\nRunning a simple regression example.")
    add_code("""# Hours studied vs Exam Score
hours = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
scores = np.array([35, 42, 50, 55, 61, 68, 74, 79, 85, 92])

m, b = np.polyfit(hours, scores, 1)
x_line = np.linspace(0.5, 10.5, 100)

plt.figure(figsize=(8, 5))
plt.scatter(hours, scores, color='blue', s=80, label='Actual data')
plt.plot(x_line, m * x_line + b, color='red', lw=2.5, label=f'Best fit: y = {m:.1f}x + {b:.1f}')
plt.title('Hours Studied vs Exam Score', fontsize=14, fontweight='bold')
plt.xlabel('Hours Studied')
plt.ylabel('Exam Score')
plt.legend()
plt.show()

print(f"Equation: Score = {m:.2f} * Hours + {b:.2f}")""")

    # Task 2
    add_markdown("## Task 2: Residuals and Cost Function\nPlotting residual errors.")
    add_code("""predictions = m * hours + b
residuals = scores - predictions

plt.figure(figsize=(8, 5))
plt.scatter(hours, scores, color='blue', s=80, label='Actual data')
plt.plot(hours, predictions, color='red', lw=2.5, label='Regression Line')

# Plot residuals
for i in range(len(hours)):
    plt.plot([hours[i], hours[i]], [scores[i], predictions[i]], color='green', linestyle='--', lw=1.5)

plt.title('Residuals (Errors)', fontsize=14, fontweight='bold')
plt.xlabel('Hours Studied')
plt.ylabel('Exam Score')
plt.legend()
plt.show()

mse = np.mean(residuals**2)
print(f"Calculated Mean Squared Error (MSE): {mse:.2f}")""")

    # Task 3 & 4
    add_markdown("## Task 3 & 4: Gradient Descent Implementation and Effect of Learning Rate\nImplementing GD from scratch and testing different learning rates.")
    add_code("""def gradient_descent(X, y, learning_rate, iterations=100):
    m = 0
    b = 0
    n = len(X)
    loss_history = []
    
    for i in range(iterations):
        y_pred = m * X + b
        loss = (1/(2*n)) * np.sum((y_pred - y)**2)
        loss_history.append(loss)
        
        dm = (1/n) * np.sum(X * (y_pred - y))
        db = (1/n) * np.sum(y_pred - y)
        
        m = m - learning_rate * dm
        b = b - learning_rate * db
        
    return m, b, loss_history

# Standardize X for better GD convergence
X_std = (hours - np.mean(hours)) / np.std(hours)

lrs = [0.01, 0.1, 1.1] # optimal, fast, too high
plt.figure(figsize=(10, 6))

for lr in lrs:
    _, _, losses = gradient_descent(X_std, scores, learning_rate=lr, iterations=50)
    plt.plot(range(50), losses, label=f'LR = {lr}')

plt.title('Cost Function Loss over Iterations for different Learning Rates')
plt.xlabel('Iterations')
plt.ylabel('Loss (MSE / 2)')
plt.legend()
plt.show()""")

    # Task 5
    add_markdown("## Task 5: Scikit-Learn Linear Regression\nTraining a model on 'Years of Experience and Salary'.")
    add_code("""# Synthetic dataset: Years of Experience vs Salary
np.random.seed(42)
years_exp = np.random.uniform(1, 10, 100).reshape(-1, 1)
salary = 30000 + 9000 * years_exp.flatten() + np.random.normal(0, 5000, 100)

X_train, X_test, y_train, y_test = train_test_split(years_exp, salary, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

print(f"Coefficient (Slope): {model.coef_[0]:.2f}")
print(f"Intercept: {model.intercept_:.2f}")

y_pred = model.predict(X_test)

plt.figure(figsize=(8, 5))
plt.scatter(X_test, y_test, color='blue', label='Actual Test Data')
plt.plot(X_test, y_pred, color='red', linewidth=2, label='Predicted Regression Line')
plt.title('Years of Experience vs Salary (Test Set)')
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.legend()
plt.show()""")

    # Task 6
    add_markdown("## Task 6: Evaluation Metrics\nCalculating MAE, MSE, RMSE, and R2 Score for training and testing datasets.")
    add_code("""y_train_pred = model.predict(X_train)

# Training metrics
mae_train = mean_absolute_error(y_train, y_train_pred)
mse_train = mean_squared_error(y_train, y_train_pred)
rmse_train = np.sqrt(mse_train)
r2_train = r2_score(y_train, y_train_pred)

# Testing metrics
mae_test = mean_absolute_error(y_test, y_pred)
mse_test = mean_squared_error(y_test, y_pred)
rmse_test = np.sqrt(mse_test)
r2_test = r2_score(y_test, y_pred)

print("--- Training Performance ---")
print(f"MAE:  {mae_train:.2f}")
print(f"MSE:  {mse_train:.2f}")
print(f"RMSE: {rmse_train:.2f}")
print(f"R2:   {r2_train:.4f}")

print("\\n--- Testing Performance ---")
print(f"MAE:  {mae_test:.2f}")
print(f"MSE:  {mse_test:.2f}")
print(f"RMSE: {rmse_test:.2f}")
print(f"R2:   {r2_test:.4f}")""")

    # Task 7
    add_markdown("## Task 7: Assumptions of Linear Regression\nDiagnostic plots for LINE assumptions.")
    add_code("""# Calculate residuals for the test set
test_residuals = y_test - y_pred

fig, ax = plt.subplots(1, 2, figsize=(14, 5))

# 1. Residuals vs Predicted (Check for Homoscedasticity)
sns.scatterplot(x=y_pred, y=test_residuals, ax=ax[0], color='purple')
ax[0].axhline(0, color='black', linestyle='--')
ax[0].set_title('Residuals vs Predicted (Homoscedasticity)')
ax[0].set_xlabel('Predicted Salary')
ax[0].set_ylabel('Residuals')

# 2. Distribution of Residuals (Check for Normality)
sns.histplot(test_residuals, kde=True, ax=ax[1], color='green')
ax[1].set_title('Distribution of Residuals (Normality)')
ax[1].set_xlabel('Residuals')

plt.tight_layout()
plt.show()""")

    with open("linear_regression_tasks.ipynb", "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=1)

if __name__ == "__main__":
    create_notebook()
