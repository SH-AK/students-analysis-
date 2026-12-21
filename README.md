# students-analysis-
# Comparative Analysis of Student Learning Behaviour Before and After Generative AI

## Project Overview

This project investigates how students' learning habits, study methodologies, academic behaviour, and problem-solving approaches have changed with the emergence and adoption of Generative Artificial Intelligence (AI).

The study compares traditional learning approaches used before the widespread adoption of generative AI with modern learning approaches that incorporate AI tools such as ChatGPT, Google Gemini, and Microsoft Copilot.

The project uses publicly available datasets, existing research, and primary survey data to analyse these changes using data science and machine learning techniques.

## Objectives

1. **Analyze** how students studied before the widespread adoption of generative AI
2. **Examine** how students currently use AI tools for learning and academic activities
3. **Identify** changes in independent learning, critical thinking, research methods, and problem-solving behaviour
4. **Investigate** whether AI adoption is associated with improvements or declines in learning efficiency and academic performance
5. **Identify** patterns in student behaviour through machine learning
6. **Explore** whether existing pretrained models can perform the required analysis or whether a new model needs to be trained

## Dataset Requirements

The project investigates and collects datasets containing:

- Student study habits and daily study hours
- Learning resources and educational methods
- AI tool usage frequency
- Independent problem-solving behaviour
- Research and information-gathering methods
- Academic performance and assessment results
- Critical thinking and learning confidence
- Student dependency on AI tools

**Priority** is given to authentic, publicly available datasets from research repositories, educational institutions, and recognised dataset platforms.

**Potential sources:**
- Kaggle
- UCI Machine Learning Repository
- Hugging Face Datasets
- Mendeley Data
- Google Dataset Search

## Existing Model Investigation

The project investigates whether pretrained machine learning models or educational analytics models already exist for:

- Student learning behaviour classification
- Academic performance prediction
- AI dependency analysis
- Learning pattern identification
- Educational outcome prediction

Suitable existing models are evaluated before deciding whether to train a new model or develop a customised approach.

## Proposed Methodology

1. Dataset identification and collection
2. Data cleaning and preprocessing
3. Exploratory data analysis
4. Feature extraction and selection
5. Investigation of existing pretrained models
6. Model training, evaluation, and comparison
7. Identification of differences between traditional and AI-assisted learning
8. Result visualization and interpretation

## Expected Outcomes

- A comparative analysis of student learning behaviour before and after generative AI adoption
- Identification of major changes in learning methodologies
- Machine learning-based identification of student learning patterns
- Analysis of the relationship between AI usage and academic outcomes
- A visual dashboard presenting the research findings

## Expected Deliverables

- Collected and processed datasets
- Literature review and existing-model analysis
- Trained and evaluated machine learning model, if appropriate
- Comparative analysis report
- Visualizations and final project presentation

## Proposed Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- PyTorch (if required)
- Matplotlib and Seaborn
- Streamlit

## Research Significance

This project aims to understand the educational impact of generative AI by examining how learning behaviour has evolved. It will investigate both the potential benefits and limitations of AI-assisted education, providing evidence-based insights into the changing relationship between students, technology, and learning.

## Project Structure

```
D:\mom_project\
├── data/
│   ├── raw/               - Raw dataset files (synthetic or downloaded)
│   └── processed/         - Cleaned and preprocessed datasets
├── notebooks/             - Jupyter notebooks for analysis
├── src/
│   ├── __init__.py        - Package initialization
│   ├── config.py          - Project configuration constants
│   ├── data_ingestion.py  - Dataset loading from various sources
│   ├── preprocessing.py   - Data cleaning and feature engineering
│   ├── eda.py             - Exploratory data analysis
│   └── model.py           - Machine learning model training and evaluation
├── streamlit_app/
│   └── app.py             - Interactive dashboard application
├── requirements.txt       - Python dependencies
└── README.md              - This file
```

## Getting Started

### Prerequisites

- Python 3.8+
- pip package manager

### Installation

1. Clone the repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Quick Start

```python
from src.data_ingestion import DatasetLoader
from src.preprocessing import DataPreprocessor
from src.eda import EDA
from src.model import MLModel

# Load synthetic dataset for demonstration
loader = DatasetLoader()
df = loader.create_synthetic_dataset(100)

# Preprocess data
preprocessor = DataPreprocessor(df)
df_processed = preprocessor.handle_missing_values('mean')
df_processed = preprocessor.encode_categorical_features()
df_processed = preprocessor.scale_numerical_features()

# Perform EDA
eda = EDA(df_processed)
summary = eda.generate_summary_stats()

# Train ML model
model = MLModel(df_processed, 'academic_performance')
results = model.train_random_forest_regression()
print(f"R2 Score: {results['r2']:.4f}")
```

### Running the Dashboard

```bash
streamlit run streamlit_app/app.py
```

The dashboard provides:
- Data upload and loading from public sources
- Exploratory data analysis visualizations
- Machine learning model training and comparison
- Interactive charts and metrics

## Contributing

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Create a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.
