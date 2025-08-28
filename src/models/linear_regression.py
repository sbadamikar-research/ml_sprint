import numpy as np
import pandas as pd
from utils.parameters import Solver, GradientDescentParams
    
class LinearRegression:
    """
    Simple Linear Regression model implemented from scratch using
    the Normal Equation (closed-form solution).

    API similar to sklearn:
        model = LinearRegression()
        model.fit(X, y)
        preds = model.predict(X_test)
    """

    def __init__(self, 
                 solver=Solver.CLOSED_FORM, 
                 fit_intercept=True,
                 learning_rate=0.01, 
                 n_iterations=1000):
        
        self.solver_mode_ = solver
        self.fit_intercept = fit_intercept
        self.coef_ = None
        self.intercept_ = None
        self._theta = None  # full parameter vector (intercept + coef)
        
        match self.solver_mode_:
            case Solver.CLOSED_FORM:
                pass
            case Solver.GRADIENT_DESCENT:
                self.params = GradientDescentParams(learning_rate, n_iterations)
            case _:
                raise ValueError(f"Invalid solver mode: {self.solver_mode_}")
        
    def fit(self, X: np.ndarray, y: np.ndarray):
        """
        Fit linear regression model.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)
            Training data.
        y : np.ndarray, shape (n_samples,)
            Target values.
        """
        
        if y.ndim == 1:
            y = y.reshape(-1, 1)
            
        if self.fit_intercept:
            X = np.c_[np.ones((X.shape[0], 1)), X]  # add bias column
        
        match self.solver_mode_:
            case Solver.CLOSED_FORM:
                print("Solver: Closed Form")
                self.fit_closed_form(X, y)                
            case Solver.GRADIENT_DESCENT:
                print("Solver: Gradient Descent")
                self.fit_gradient_descent(X, y)
            case _:
                raise ValueError(f"Invalid solver mode: {self.solver_mode_}")
        
        return self

    def fit_closed_form(self, X: np.ndarray, y: np.ndarray):
        """
        Fit linear regression model using Normal Equation.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)
            Training data.
        y : np.ndarray, shape (n_samples,)
            Target values.
        """
            
        # Normal Equation: θ = (X^T X)^(-1) X^T y
        self._theta = y @ X @ np.linalg.pinv(X.transpose() @ X)

        if self.fit_intercept:
            self.intercept_ = float(self._theta[0])
            self.coef_ = self._theta[1:].flatten()
        else:
            self.intercept_ = 0.0
            self.coef_ = self._theta.flatten()
            
        return self


    def fit_gradient_descent(self, X: np.ndarray, y: np.ndarray):
        """
        Fit linear regression model using Gradient Descent.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)
            Training data.
        y : np.ndarray, shape (n_samples,)
            Target values.
        """
        
        converged = False
        
        n_samples, n_features = X.shape
        self._theta = np.zeros((n_features, 1))
        
        iteration = 0
        while ((not converged) and (iteration < self.params.n_iterations)):
            iteration += 1
            
            y_pred = X @ self._theta 
            
            # Using the Mean Least Squared loss function

            # Gradient = (-1/n) * X_transpose * Error
            
            gradient = -1 * (X.transpose() @ (y_pred - y)) / n_samples
            
            self._theta = self._theta + (self.params.learning_rate * gradient)
        
        if self.fit_intercept:
            self.intercept_ = float(self._theta[0])
            self.coef_ = self._theta[1:].flatten()
        else:
            self.intercept_ = 0.0
            self.coef_ = self._theta.flatten()
            
        return self
        
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict using the linear regression model.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)
            Samples.

        Returns
        -------
        y_pred : np.ndarray, shape (n_samples,)
        """
        if self.fit_intercept:
            X = np.c_[np.ones((X.shape[0], 1)), X]
            
        return X @ self._theta

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        Returns the R^2 score of the prediction.

        Parameters
        ----------
        X : np.ndarray
            Test samples.
        y : np.ndarray
            True values.

        Returns
        -------
        score : float
            R^2 score.
        """
        y_pred = self.predict(X)
        u = ((y - y_pred) ** 2).sum()
        v = ((y - y.mean()) ** 2).sum()
        return 1 - u / v
