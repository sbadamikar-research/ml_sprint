import numpy as np
from sklearn.model_selection import train_test_split
from utils.parameters import Solver
import joblib

# Import your model here (replace with your custom class if needed)
# Example: from linear_regression import LinearRegression
from linear_regression import LinearRegression as Model

def main():
    # Example synthetic data (replace with real dataset loading)
    X = 2 * np.random.rand(100, 1)
    y = 4 + 3 * X + np.random.randn(100, 1)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Initialize and train model
    model = Model(solver=Solver.GRADIENT_DESCENT, learning_rate=0.001, n_iterations=10000)
    model.fit(X_train, y_train)

    # Evaluate
    print("Coefficients:", getattr(model, "coef_", None))
    print("Intercept:", getattr(model, "intercept_", None))
    if hasattr(model, "score"):
        print("R^2 on test:", model.score(X_test, y_test))

    # Save model
    joblib.dump(model, "ml_sprint/models/LinearRegression.joblib")
    print("Model saved as LinearRegression.joblib")

if __name__ == "__main__":
    main()
