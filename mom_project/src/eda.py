"""Exploratory Data Analysis module for student learning behavior insights."""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
from typing import Optional, List

logger = logging.getLogger(__name__)


class EDA:
    """Performs exploratory data analysis on student learning behavior datasets."""

    def __init__(self, df: pd.DataFrame):
        self.df = df
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (10, 6)

    def plot_distribution(self, column: str, title: Optional[str] = None) -> None:
        """Plot distribution of a numerical column.
        
        Args:
            column: Column name to plot
            title: Optional title for the plot
        """
        if column not in self.df.columns:
            logger.error(f"Column '{column}' not found in dataset")
            return
        
        fig, ax = plt.subplots()
        sns.histplot(self.df[column], kde=True, ax=ax)
        ax.set_title(title or f"Distribution of {column}")
        ax.set_xlabel(column)
        ax.set_ylabel("Frequency")
        plt.tight_layout()
        plt.show()

    def plot_correlation_matrix(self, columns: Optional[List[str]] = None) -> None:
        """Plot correlation matrix for numerical features.
        
        Args:
            columns: List of columns to include. If None, use all numerical columns.
        """
        if columns is None:
            numerical_df = self.df.select_dtypes(include=['float64', 'int64'])
            columns = numerical_df.columns.tolist()
        
        # Filter to only existing columns
        columns = [c for c in columns if c in self.df.columns]
        
        corr = self.df[columns].corr()
        
        fig, ax = plt.subplots()
        sns.heatmap(corr, annot=True, cmap='coolwarm', ax=ax, fmt=".2f")
        ax.set_title("Correlation Matrix")
        plt.tight_layout()
        plt.show()

    def compare_groups(self, group_column: str, value_columns: List[str]) -> None:
        """Compare values across groups (e.g., pre/post AI adoption).
        
        Args:
            group_column: Column defining groups (e.g., "pre_ai_adoption")
            value_columns: List of numerical columns to compare
        """
        if group_column not in self.df.columns:
            logger.error(f"Group column '{group_column}' not found")
            return
        
        for col in value_columns:
            if col not in self.df.columns:
                logger.error(f"Value column '{col}' not found")
                continue
            
            fig, ax = plt.subplots()
            sns.boxplot(x=group_column, y=col, data=self.df, ax=ax)
            ax.set_title(f"{col} by {group_column}")
            ax.set_xlabel(group_column)
            ax.set_ylabel(col)
            plt.tight_layout()
            plt.show()

    def analyze_ai_usage_patterns(self, ai_column: str, target_columns: List[str]) -> None:
        """Analyze patterns based on AI tool usage.
        
        Args:
            ai_column: Column indicating AI tool usage
            target_columns: List of columns to analyze against AI usage
        """
        if ai_column not in self.df.columns:
            logger.error(f"AI column '{ai_column}' not found")
            return
        
        # Get unique AI usage categories
        ai_usage = self.df[ai_column].unique()
        
        for target in target_columns:
            if target not in self.df.columns:
                continue
            
            fig, ax = plt.subplots()
            sns.boxplot(x=ai_column, y=target, data=self.df, ax=ax)
            ax.set_title(f"{target} by AI Usage: {ai_column}")
            ax.set_xlabel(ai_column)
            ax.set_ylabel(target)
            plt.tight_layout()
            plt.show()

    def generate_summary_stats(self) -> pd.DataFrame:
        """Generate summary statistics for the dataset.
        
        Returns:
            DataFrame with summary statistics
        """
        return self.df.describe(include='all').transpose()