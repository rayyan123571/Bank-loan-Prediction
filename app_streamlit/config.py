"""
Configuration and Constants for Loan Prediction Application
"""

# Application Settings
APP_TITLE = "Bank Personal Loan Prediction"
APP_SUBTITLE = "AI-Powered Loan Acceptance Prediction System"
APP_DESCRIPTION = """
Predict whether a customer will accept a personal loan offer using machine learning.
This application uses a trained Decision Tree model with 98.87% accuracy.
"""

# Model Configuration
MODEL_PATH = "models/best_decision_tree_model.pkl"
SCALER_PATH = "models/feature_scaler.pkl"

# Feature Information
FEATURE_DESCRIPTIONS = {
    "Age": {
        "description": "Customer's age in years",
        "min": 23,
        "max": 67,
        "default": 45,
        "unit": "years"
    },
    "Experience": {
        "description": "Years of professional experience",
        "min": 0,
        "max": 43,
        "default": 20,
        "unit": "years"
    },
    "Income": {
        "description": "Annual income in thousands of dollars",
        "min": 25,
        "max": 224,
        "default": 75,
        "unit": "$1000s"
    },
    "Family": {
        "description": "Number of family members",
        "min": 1,
        "max": 4,
        "default": 2,
        "unit": "members"
    },
    "CCAvg": {
        "description": "Average credit card spending in thousands of dollars",
        "min": 0,
        "max": 10,
        "default": 2,
        "unit": "$1000s"
    },
    "Education": {
        "description": "Education level (1=Undergrad, 2=Graduate, 3=Advanced)",
        "min": 1,
        "max": 3,
        "default": 1,
        "unit": "level"
    },
    "Mortgage": {
        "description": "Mortgage amount in thousands of dollars",
        "min": 0,
        "max": 635,
        "default": 50,
        "unit": "$1000s"
    },
}

# Feature Categories
DEMOGRAPHIC_FEATURES = {
    "Age": FEATURE_DESCRIPTIONS["Age"],
    "Family": FEATURE_DESCRIPTIONS["Family"],
    "Education": FEATURE_DESCRIPTIONS["Education"],
}

FINANCIAL_FEATURES = {
    "Income": FEATURE_DESCRIPTIONS["Income"],
    "CCAvg": FEATURE_DESCRIPTIONS["CCAvg"],
    "Mortgage": FEATURE_DESCRIPTIONS["Mortgage"],
}

PROFESSIONAL_FEATURES = {
    "Experience": FEATURE_DESCRIPTIONS["Experience"],
}

# Feature Importance (from trained model)
FEATURE_IMPORTANCE = {
    "Income": 0.382,
    "CCAvg": 0.285,
    "Experience": 0.163,
    "Age": 0.114,
    "Mortgage": 0.056,
}

# Model Performance Metrics
MODEL_METRICS = {
    "accuracy": 0.9887,
    "precision": 0.9320,
    "recall": 0.9514,
    "f1_score": 0.9416,
    "cv_mean": 0.9873,
    "cv_std": 0.0098,
}

# Color Scheme
COLORS = {
    "accept": "#00D084",      # Green for loan acceptance
    "reject": "#FF5252",      # Red for loan rejection
    "neutral": "#4F8FFF",     # Blue for neutral elements
    "warning": "#FFB800",     # Orange for warnings
    "background": "#F5F7FA",  # Light background
    "text_primary": "#1E293B", # Dark text
    "text_secondary": "#64748B", # Gray text
}

# Education Mapping
EDUCATION_MAPPING = {
    1: "Undergraduate",
    2: "Graduate",
    3: "Advanced Degree"
}

# Threshold Settings
ACCEPTANCE_THRESHOLD = 0.5  # Can be adjusted for business needs

# Feature Order in Model
FEATURE_ORDER = [
    "Age",
    "Experience", 
    "Income",
    "Family",
    "CCAvg",
    "Education",
    "Mortgage",
]

# Display Settings
SHOW_MODEL_DETAILS = True
SHOW_FEATURE_IMPORTANCE = True
SHOW_PREDICTION_CONFIDENCE = True

# Default Sample Data (for demo purposes)
SAMPLE_PROFILES = {
    "Conservative Profile": {
        "Age": 35,
        "Experience": 10,
        "Income": 50,
        "Family": 2,
        "CCAvg": 1.0,
        "Education": 1,
        "Mortgage": 0,
    },
    "Moderate Profile": {
        "Age": 45,
        "Experience": 20,
        "Income": 100,
        "Family": 3,
        "CCAvg": 3.0,
        "Education": 2,
        "Mortgage": 100,
    },
    "Premium Profile": {
        "Age": 55,
        "Experience": 30,
        "Income": 180,
        "Family": 4,
        "CCAvg": 8.0,
        "Education": 3,
        "Mortgage": 300,
    },
}

# Messages
MESSAGES = {
    "welcome": "Welcome to the Bank Personal Loan Prediction System",
    "input_features": "Enter customer details below",
    "prediction": "Prediction Result",
    "confidence": "Confidence Score",
    "accepted": "Loan Likely to be ACCEPTED",
    "rejected": "Loan Likely to be REJECTED",
    "model_info": "Model Information",
    "feature_info": "Feature Information",
}
