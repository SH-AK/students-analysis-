"""Data ingestion module for collecting student learning behavior datasets."""

import os
import json
import logging
from pathlib import Path
from typing import List, Dict, Optional, Any

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


class DatasetLoader:
    """Loads datasets from various public sources for the analysis project."""

    def __init__(self, raw_data_dir: str = "data/raw"):
        self.raw_data_dir = Path(raw_data_dir)
        self.raw_data_dir.mkdir(parents=True, exist_ok=True)

    def load_kaggle_dataset(self, dataset_ref: str, download: bool = False) -> Optional[pd.DataFrame]:
        """Load a dataset from Kaggle.
        
        Args:
            dataset_ref: Kaggle dataset reference (e.g., "dataset/name")
            download: Whether to download the dataset
            
        Returns:
            DataFrame containing the dataset or None if failed
        """
        try:
            import kaggle
            if download:
                kaggle.api.dataset_download_files(dataset_ref, path=self.raw_data_dir, unzip=True)
            # List files in the downloaded directory
            files = list(self.raw_data_dir.rglob("*.csv")) + list(self.raw_data_dir.rglob("*.json"))
            if files:
                df = pd.read_csv(files[0]) if files[0].suffix == '.csv' else pd.read_json(files[0])
                logger.info(f"Loaded Kaggle dataset: {dataset_ref}")
                return df
            else:
                logger.warning(f"No CSV/JSON files found in {self.raw_data_dir}")
                return None
        except ImportError:
            logger.error("Kaggle not installed. Run: pip install kaggle")
            return None
        except Exception as e:
            logger.error(f"Error loading Kaggle dataset: {e}")
            return None

    def load_uci_dataset(self, dataset_name: str) -> Optional[pd.DataFrame]:
        """Load a dataset from UCI Machine Learning Repository.
        
        Args:
            dataset_name: Name of the UCI dataset
            
        Returns:
            DataFrame containing the dataset or None if failed
        """
        try:
            from uciutils import fetch_dataset
            df = fetch_dataset(dataset_name)
            if df is not None:
                file_path = self.raw_data_dir / f"{dataset_name}.csv"
                df.to_csv(file_path, index=False)
                logger.info(f"Loaded UCI dataset: {dataset_name}")
                return df
            return None
        except ImportError:
            logger.error("uciutils not installed. Run: pip install uciutils")
            return None
        except Exception as e:
            logger.error(f"Error loading UCI dataset: {e}")
            return None

    def load_huggingface_dataset(self, dataset_id: str) -> Optional[pd.DataFrame]:
        """Load a dataset from Hugging Face.
        
        Args:
            dataset_id: Hugging Face dataset identifier
            
        Returns:
            DataFrame containing the dataset or None if failed
        """
        try:
            from datasets import load_dataset
            ds = load_dataset(dataset_id, split="train")
            df = ds.to_pandas()
            file_path = self.raw_data_dir / f"{dataset_id.split('/')[-1]}.csv"
            df.to_csv(file_path, index=False)
            logger.info(f"Loaded Hugging Face dataset: {dataset_id}")
            return df
        except ImportError:
            logger.error("datasets not installed. Run: pip install datasets")
            return None
        except Exception as e:
            logger.error(f"Error loading Hugging Face dataset: {e}")
            return None

    def create_synthetic_dataset(self, n_samples: int = 1000) -> pd.DataFrame:
        """Create a synthetic dataset for demonstration purposes.
        
        Args:
            n_samples: Number of student records
            
        Returns:
            DataFrame with synthetic student learning data
        """
        np.random.seed(42)
        data = {
            "student_id": range(1, n_samples + 1),
            "daily_study_hours": np.random.uniform(1, 8, n_samples),
            "study_method": np.random.choice(["traditional", "hybrid", "ai-assisted"], n_samples),
            "pre_ai_adoption": np.random.choice([0, 1], n_samples, p=[0.6, 0.4]),
            "ai_tool_usage": np.random.choice(["none", "chatgpt", "gemini", "copilot", "multiple"], n_samples),
            "ai_tool_frequency": np.random.choice(["never", "rarely", "sometimes", "often", "very often"], n_samples),
            "problem_solving_approach": np.random.choice(["independent", "guided", "AI-first"], n_samples),
            "research_method": np.random.choice(["library", "internet", "AI_assisted", "hybrid"], n_samples),
            "academic_performance": np.random.uniform(50, 100, n_samples),
            "critical_thinking_score": np.random.uniform(1, 10, n_samples),
            "ai_dependency_score": np.random.uniform(1, 5, n_samples),
            "learning_confidence": np.random.uniform(1, 10, n_samples),
        }
        df = pd.DataFrame(data)
        file_path = self.raw_data_dir / "synthetic_student_data.csv"
        df.to_csv(file_path, index=False)
        logger.info(f"Created synthetic dataset with {n_samples} samples")
        return df

    def load_dataset(self, source: str = "synthetic", **kwargs) -> pd.DataFrame:
        """Load dataset from specified source.
        
        Args:
            source: Data source ("kaggle", "uci", "huggingface", or "synthetic")
            **kwargs: Additional arguments for specific loaders
            
        Returns:
            DataFrame with the loaded dataset
        """
        if source == "synthetic":
            return self.create_synthetic_dataset(kwargs.get("n_samples", 1000))
        elif source == "kaggle":
            return self.load_kaggle_dataset(kwargs.get("dataset_ref", ""), kwargs.get("download", False))
        elif source == "uci":
            return self.load_uci_dataset(kwargs.get("dataset_name", ""))
        elif source == "huggingface":
            return self.load_huggingface_dataset(kwargs.get("dataset_id", ""))
        else:
            raise ValueError(f"Unsupported data source: {source}")