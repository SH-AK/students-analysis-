"""Data preprocessing module for cleaning and transforming student learning behavior data."""

import pandas as pd
import numpy as np
import logging
from typing import List, Optional, Tuple
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Handles data cleaning, feature engineering, and preprocessing for the analysis project."""

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.encoders = {}
        self.scaler = StandardScaler()

    def handle_missing_values(self, strategy: str = "mean") -> pd.DataFrame:
        """Handle missing values in the dataset.
        
        Args:
            strategy: Strategy for filling missing values ("mean", "median", "mode", "drop")
            
        Returns:
            DataFrame with missing values handled
        """
        initial_shape = self.df.shape
        
        if strategy == "drop":
            self.df = self.df.dropna()
        else:
            for col in self.df.columns:
                if self.df[col].isnull().any():
                    if strategy == "mean":
                        if self.df[col].dtype in [np.float64, np.int64]:
                            self.df[col] = self.df[col].fillna(self.df[col].mean())
                    elif strategy == "median":
                        if self.df[col].dtype in [np.float64, np.int64]:
                            self.df[col] = self.df[col].fillna(self.df[col].median())
                    elif strategy == "mode":
                        self.df[col] = self.df[col].fillna(self.df[col].mode()[0])
        
        logger.info(f"Handled missing values: {initial_shape} -> {self.df.shape}")
        return self.df

    def encode_categorical_features(self, columns: Optional[List[str]] = None) -> pd.DataFrame:
        """Encode categorical features using LabelEncoder.
        
        Args:
            columns: List of columns to encode. If None, encode all categorical columns.
            
        Returns:
            DataFrame with encoded features
        """
        if columns is None:
            columns = self.df.select_dtypes(include=['object', 'category']).columns.tolist()
        
        for col in columns:
            le = LabelEncoder()
            self.df[col] = le.fit_transform(self.df[col].astype(str))
            self.encoders[col] = le
        
        logger.info(f"Encoded categorical columns: {columns}")
        return self.df

    def scale_numerical_features(self, columns: Optional[List[str]] = None) -> pd.DataFrame:
        """Scale numerical features using StandardScaler.
        
        Args:
            columns: List of columns to scale. If None, scale all numerical columns.
            
        Returns:
            DataFrame with scaled features
        """
        if columns is None:
            columns = self.df.select_dtypes(include=['float64', 'int64']).columns.tolist()
        
        # Exclude target-like columns
        exclude = ["student_id", "academic_performance"] if "academic_performance" in columns else []
        cols_to_scale = [c for c in columns if c not in exclude]
        
        if cols_to_scale:
            self.df[cols_to_scale] = self.scaler.fit_transform(self.df[cols_to_scale])
        
        logger.info(f"Scaled numerical columns: {cols_to_scale}")
        return self.df

    def create_interaction_features(self, col1: str, col2: str, new_col: str) -> pd.DataFrame:
        """Create interaction features between two columns.
        
        Args:
            col1: First column name
            col2: Second column name  
            new_col: Name for the new interaction feature
            
        Returns:
            DataFrame with new interaction feature
        """
        if col1 in self.df.columns and col2 in self.df.columns:
            self.df[new_col] = self.df[col1].astype(str) + "_" + self.df[col2].astype(str)
            logger.info(f"Created interaction feature: {new_col}")
        return self.df

    def split_data(self, target_column: str, test_size: float = 0.2, random_state: int = 42) -> Tuple:
        """Split data into training and testing sets.
        
        Args:
            target_column: Name of the target column
            test_size: Proportion of data for testing
            random_state: Random seed for reproducibility
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        if target_column not in self.df.columns:
            raise ValueError(f"Target column '{target_column}' not found in dataset")
        
        X = self.df.drop(columns=[target_column], errors='ignore')
        y = self.df[target_column]
        
        return train_test_split(X, y, test_size=test_size, random_state=random_state)

    def get_processed_data(self) -> pd.DataFrame:
        """Return the processed dataset.
        
        Returns:
            Cleaned and preprocessed DataFrame
        """
        return self.df