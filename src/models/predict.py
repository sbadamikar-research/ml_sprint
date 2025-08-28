import numpy as np
import joblib

def main():
    # Load trained model
    model = joblib.load("ml_sprint/models/LinearRegression.joblib")

    # Example new input (replace with your own data)
    X_new = np.array([[1.5], [3.2], [5.0]])
    preds = model.predict(X_new)

    print("Input:", X_new.flatten())
    print("Predictions:", preds.flatten())
    print("Scores:", model.score(X_new, preds))

if __name__ == "__main__":
    main()
