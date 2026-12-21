"""Configuration settings for the Generative AI Learning Behavior Analysis project."""

PROJECT_NAME = "Comparative Analysis of Student Learning Behaviour Before and After Generative AI"
DATA_RAW_DIR = "data/raw"
DATA_PROCESSED_DIR = "data/processed"
SOURCE_URLS = {
    "kaggle": [],
    "uci": [],
    "huggingface": [],
}
DEFAULT_STUDY_HABITS_COLUMNS = [
    "student_id",
    "daily_study_hours",
    "study_method",
    "pre_ai_adoption",
    "ai_tool_usage",
    "ai_tool_frequency",
    "problem_solving_approach",
    "research_method",
    "academic_performance",
    "critical_thinking_score",
    "ai_dependency_score",
    "learning_confidence",
]