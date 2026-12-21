"""Streamlit dashboard for visualizing student learning behavior analysis results."""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from src.data_ingestion import DatasetLoader
from src.preprocessing import DataPreprocessor
from src.eda import EDA
from src.model import MLModel
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    st.set_page_config(
        page_title="Student Learning Behavior Analysis",
        page_icon="📚",
        layout="wide"
    )
    
    st.title("📚 Comparative Analysis: Student Learning Behavior Before and After Generative AI")
    st.markdown("---")
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Select Page", ["Data Upload", "Exploratory Analysis", "Machine Learning", "Dashboard"])
    
    # Initialize session state
    if "df" not in st.session_state:
        st.session_state.df = None
    if "preprocessor" not in st.session_state:
        st.session_state.preprocessor = None
    
    # Data Upload Section
    if page == "Data Upload":
        show_data_upload()
    elif page == "Exploratory Analysis":
        show_eda()
    elif page == "Machine Learning":
        show_ml()
    elif page == "Dashboard":
        show_dashboard()


def show_data_upload():
    st.header("📁 Data Upload & Collection")
    st.markdown("Upload a dataset or load from public sources.")
    
    # Upload CSV
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
    if uploaded_file is not None:
        st.session_state.df = pd.read_csv(uploaded_file)
        st.success(f"Dataset loaded: {st.session_state.df.shape[0]} rows, {st.session_state.df.shape[1]} columns")
        st.dataframe(st.session_state.df.head())
    
    # Load synthetic data
    if st.button("Load Synthetic Dataset"):
        loader = DatasetLoader()
        st.session_state.df = loader.create_synthetic_dataset(500)
        st.success(f"Synthetic dataset loaded: {st.session_state.df.shape[0]} rows")
        st.dataframe(st.session_state.df.head())
    
    # Load from sources
    st.markdown("### Or load from public sources")
    source = st.selectbox("Select source", ["Kaggle", "UCI", "Hugging Face", "Synthetic"])
    
    if st.button("Load Dataset"):
        loader = DatasetLoader()
        try:
            if source == "Kaggle":
                dataset_ref = st.text_input("Kaggle dataset ref (e.g., dataset/name)")
                df = loader.load_kaggle_dataset(dataset_ref, download=True)
            elif source == "UCI":
                dataset_name = st.text_input("UCI dataset name")
                df = loader.load_uci_dataset(dataset_name)
            elif source == "Hugging Face":
                dataset_id = st.text_input("Hugging Face dataset ID")
                df = loader.load_huggingface_dataset(dataset_id)
            else:
                df = loader.create_synthetic_dataset(500)
            
            if df is not None:
                st.session_state.df = df
                st.success(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
                st.dataframe(df.head())
        except Exception as e:
            st.error(f"Error loading dataset: {e}")
    
    if st.session_state.df is not None:
        st.markdown("### Dataset Preview")
        st.dataframe(st.session_state.df.describe())
        st.markdown("### Columns")
        st.write(list(st.session_state.df.columns))


def show_eda():
    st.header("📊 Exploratory Data Analysis")
    
    if st.session_state.df is None:
        st.warning("Please upload or load a dataset first.")
        return
    
    df = st.session_state.df
    eda = EDA(df)
    
    # Summary stats
    st.subheader("Summary Statistics")
    st.dataframe(eda.generate_summary_stats())
    
    # Column selection
    column = st.selectbox("Select column to analyze", df.columns.tolist())
    
    # Distribution plot
    if df[column].dtype in ['float64', 'int64']:
        st.subheader(f"Distribution of {column}")
        fig = eda.plot_distribution(column, f"Distribution of {column}")
        st.plotly_chart(fig, use_container_width=True)
    
    # Correlation matrix
    if st.button("Show Correlation Matrix"):
        fig = eda.plot_correlation_matrix()
        st.plotly_chart(fig, use_container_width=True)
    
    # Compare groups
    st.subheader("Compare Groups")
    group_column = st.selectbox("Group column", [c for c in df.columns if df[c].nunique() < 10])
    value_columns = st.multiselect("Value columns to compare", df.select_dtypes(include=['float64', 'int64']).columns.tolist())
    
    if st.button("Generate Comparison") and group_column and value_columns:
        eda.compare_groups(group_column, value_columns)
    
    # AI usage patterns
    st.subheader("AI Usage Patterns")
    ai_column = st.selectbox("AI usage column", [c for c in df.columns if "ai" in c.lower() or "tool" in c.lower()])
    target_cols = st.multiselect("Target columns", df.columns.tolist())
    
    if st.button("Analyze AI Patterns") and ai_column and target_cols:
        eda.analyze_ai_usage_patterns(ai_column, target_cols)


def show_ml():
    st.header("🤖 Machine Learning Models")
    
    if st.session_state.df is None:
        st.warning("Please upload or load a dataset first.")
        return
    
    df = st.session_state.df
    
    # Target column selection
    target_column = st.selectbox("Select target column", df.columns.tolist())
    
    if st.button("Train Models"):
        model = MLModel(df, target_column)
        
        # Train classification models if target is suitable
        if target_column in df.columns:
            # Try classification first
            with st.spinner("Training Random Forest Classification..."):
                cls_results = model.train_random_forest_classification()
                if cls_results:
                    st.success(f"Classification Accuracy: {cls_results['accuracy']:.4f}")
                    st.json(classification_report(
                        model.results.get('random_forest', {}).get('y_test', []),
                        model.results.get('random_forest', {}).get('y_pred', []),
                        output_dict=False
                    ) or "No report available")
            
            # Try regression
            with st.spinner("Training Random Forest Regression..."):
                reg_results = model.train_random_forest_regression()
                if reg_results:
                    st.success(f"Regression R2: {reg_results['r2']:.4f}")
                    st.write(f"RMSE: {reg_results['rmse']:.4f}")
                    st.write(f"MAE: {reg_results['mae']:.4f}")
        
        st.session_state.preprocessor = model
    
    # Model comparison
    if st.session_state.preprocessor and st.session_state.preprocessor.results:
        st.subheader("Model Comparison")
        comparison = st.session_state.preprocessor.compare_models()
        st.dataframe(comparison)
    
    # Feature importance
    if st.session_state.preprocessor:
        st.subheader("Feature Importance")
        importance = st.session_state.preprocessor.get_feature_importance("random_forest", top_n=10)
        if importance is not None:
            fig = px.bar(importance, x="importance", y="feature", orientation='h', title="Feature Importance")
            st.plotly_chart(fig, use_container_width=True)


def show_dashboard():
    st.header("📈 Interactive Dashboard")
    
    if st.session_state.df is None:
        st.warning("Please upload or load a dataset first.")
        return
    
    df = st.session_state.df
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Students", df.shape[0])
    with col2:
        st.metric("Features", df.shape[1])
    with col3:
        if "academic_performance" in df.columns:
            st.metric("Avg Performance", f"{df['academic_performance'].mean():.1f}")
    with col4:
        if "daily_study_hours" in df.columns:
            st.metric("Avg Study Hours", f"{df['daily_study_hours'].mean():.2f}")
    
    # Charts
    st.subheader("Study Hours Distribution")
    if "daily_study_hours" in df.columns:
        fig = px.histogram(df, x="daily_study_hours", nbins=20, title="Daily Study Hours Distribution")
        st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("AI Tool Usage")
    ai_cols = [c for c in df.columns if "ai" in c.lower()]
    if ai_cols:
        fig = px.pie(df, names=ai_cols[0], title=f"Distribution of {ai_cols[0]}")
        st.plotly_chart(fig, use_container_width=True)
    
    # Correlation heatmap
    st.subheader("Feature Correlations")
    numerical_df = df.select_dtypes(include=['float64', 'int64'])
    if not numerical_df.empty:
        corr = numerical_df.corr()
        fig = px.imshow(corr, title="Correlation Heatmap", color_continuous_scale="RdBu_r")
        st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
    main()