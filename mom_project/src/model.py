"""Machine Learning module for student learning behavior analysis and prediction."""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List, Tuple
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    mean_squared_error, r2_score, mean_absolute_error
)
from sklearn.preprocessing import LabelEncoder, StandardScaler
import logging

logger = logging.getLogger(__name__)


class MLModel:
    """Handles machine learning model training, evaluation, and comparison."""

    def __init__(self, df: pd.DataFrame, target_column: str):
        self.df = df.copy()
        self.target_column = target_column
        self.models: Dict[str, Any] = {}
        self.results: Dict[str, Dict] = {}
        self.label_encoders: Dict[str, LabelEncoder] = {}
        self.scaler = StandardScaler()

    def prepare_features(self, feature_columns: Optional[List[str]] = None) -> Tuple:
        """Prepare features and target for model training.
        
        Args:
            feature_columns: List of feature column names. If None, use all except target.
            
        Returns:
            Tuple of (X, y) where X is feature matrix and y is target
        """
        if feature_columns is None:
            feature_columns = [c for c in self.df.columns if c != self.target_column]
        
        X = self.df[feature_columns].copy()
        y = self.df[self.target_column].copy()
        
        # Encode categorical features
        for col in X.columns:
            if X[col].dtype == 'object' or X[col].dtype == 'bool':
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col].astype(str))
                self.label_encoders[col] = le
        
        # Scale numerical features
        numerical_cols = X.select_dtypes(include=['float64', 'int64']).columns.tolist()
        if numerical_cols:
            X[numerical_cols] = self.scaler.fit_transform(X[numerical_cols])
        
        return X, y

    def train_random_forest_classification(self, test_size: float = 0.2, **kwargs) -> Dict:
        """Train Random Forest classification model.
        
        Args:
            test_size: Proportion of test data
            **kwargs: Additional RandomForest parameters
            
        Returns:
            Dictionary with model results
        """
        X, y = self.prepare_features()
        
        # Handle classification target
        if y.dtype == 'object' or y.nunique() < 10:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42
            )
            
            model = RandomForestClassifier(**kwargs, random_state=42)
            model.fit(X_train, y_train)
            
            y_pred = model.predict(X_test)
            
            results = {
                "accuracy": accuracy_score(y_test, y_pred),
                "report": classification_report(y_test, y_pred, output_dict=True),
                "model": model,
                "type": "classification"
            }
            
            self.models["random_forest"] = model
            self.results["random_forest"] = results
            logger.info(f"Random Forest classification accuracy: {results['accuracy']:.4f}")
            return results
        else:
            logger.warning("Target column appears to be regression, not classification")
            return {}

    def train_random_forest_regression(self, test_size: float = 0.2, **kwargs) -> Dict:
        """Train Random Forest regression model.
        
        Args:
            test_size: Proportion of test data
            **kwargs: Additional RandomForest parameters
            
        Returns:
            Dictionary with model results
        """
        X, y = self.prepare_features()
        
        # Ensure target is numeric
        if not np.issubdtype(y.dtype, np.number):
            le = LabelEncoder()
            y = le.fit_transform(y.astype(str))
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        model = RandomForestRegressor(**kwargs, random_state=42)
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        
        results = {
            "mse": mean_squared_error(y_test, y_pred),
            "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
            "r2": r2_score(y_test, y_pred),
            "mae": mean_absolute_error(y_test, y_pred),
            "model": model,
            "type": "regression"
        }
        
        self.models["random_forest"] = model
        self.results["random_forest"] = results
        logger.info(f"Random Forest regression R2: {results['r2']:.4f}")
        return results

    def train_linear_regression(self, test_size: float = 0.2, **kwargs) -> Dict:
        """Train Linear Regression model.
        
        Args:
            test_size: Proportion of test data
            **kwargs: Additional LinearRegression parameters
            
        Returns:
            Dictionary with model results
        """
        X, y = self.prepare_features()
        
        # Ensure target is numeric
        if not np.issubdtype(y.dtype, np.number):
            le = LabelEncoder()
            y = le.fit_transform(y.astype(str))
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        model = LinearRegression(**kwargs)
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        
        results = {
            "mse": mean_squared_error(y_test, y_pred),
            "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
            "r2": r2_score(y_test, y_pred),
            "mae": mean_absolute_error(y_test, y_pred),
            "model": model,
            "type": "regression"
        }
        
        self.models["linear_regression"] = model
        self.results["linear_regression"] = results
        logger.info(f"Linear Regression R2: {results['r2']:.4f}")
        return results

    def train_logistic_regression(self, test_size: float = 0.2, **kwargs) -> Dict:
        """Train Logistic Regression model.
        
        Args:
            test_size: Proportion of test data
            **kwargs: Additional LogisticRegression parameters
            
        Returns:
            Dictionary with model results
        """
        X, y = self.prepare_features()
        
        # Ensure target is suitable for classification
        if y.dtype == 'object' or (y.nunique() < 10 and np.issubdtype(y.dtype, np.number)):
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42
            )
            
            model = LogisticRegression(**kwargs, random_state=42, max_iter=1000)
            model.fit(X_train, y_train)
            
            y_pred = model.predict(X_test)
            
            results = {
                "accuracy": accuracy_score(y_test, y_pred),
                "report": classification_report(y_test, y_pred, output_dict=True),
                "model": model,
                "type": "classification"
            }
            
            self.models["logistic_regression"] = model
            self.results["logistic_regression"] = results
            logger.info(f"Logistic Regression accuracy: {results['accuracy']:.4f}")
            return results
        else:
            logger.warning("Target column not suitable for logistic regression")
            return {}

    def compare_models(self) -> pd.DataFrame:
        """Compare all trained models and return results DataFrame.
        
        Returns:
            DataFrame with model comparison metrics
        """
        comparison_data = []
        
        for model_name, result in self.results.items():
            row = {"model": model_name, "type": result["type"]}
            
            if result["type"] == "regression":
                row.update({
                    "mse": result["mse"],
                    "rmse": result["rmse"],
                    "r2": result["r2"],
                    "mae": result["mae"]
                })
            elif result["type"] == "classification":
                row.update({
                    "accuracy": result["accuracy"],
                })
            
            comparison_data.append(row)
        
        return pd.DataFrame(comparison_data)

    def get_feature_importance(self, model_name: str = "random_forest", top_n: int = 10) -> Optional[pd.DataFrame]:
        """Get feature importance from a trained model.
        
        Args:
            model_name: Name of the model in self.models
            top_n: Number of top features to return
            
        Returns:
            DataFrame with feature importance or None
        """
        if model_name not in self.models:
            logger.error(f"Model '{model_name}' not found")
            return None
        
        model = self.models[model_name]
        
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            # Get feature names from the prepared features
            feature_names = [f"feature_{i}" for i in range(len(importances))]
            importance_df = pd.DataFrame({
                "feature": feature_names,
                "importance": importances
            }).sort_values("importance", ascending=False).head(top_n)
            
            return importance_df
        
        return None