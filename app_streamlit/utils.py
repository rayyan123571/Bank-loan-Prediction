"""
Utility functions for Loan Prediction Application
"""

import pickle
import numpy as np
import pandas as pd
import warnings
from typing import Dict, Tuple, Any
from pathlib import Path

warnings.filterwarnings('ignore')


class ModelLoader:
    """Load and manage the trained ML model"""
    
    def __init__(self, model_path: str):
        """
        Initialize model loader
        
        Args:
            model_path: Path to the saved model file
        """
        self.model_path = model_path
        self.model = None
        self.scaler = None
        
    def load_model(self) -> bool:
        """
        Load the trained model from disk
        
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            model_file = Path(self.model_path)
            # If model exists, load it
            if model_file.exists():
                with open(model_file, 'rb') as f:
                    self.model = pickle.load(f)
                return True

            # Fallback: try to train a simple Decision Tree from available dataset
            # This ensures the Streamlit app can render even when prebuilt .pkl files
            # are not included in the repo (common for privacy/size reasons).
            data_candidates = [
                Path(__file__).parent.parent / "data" / "Bank_Personal_Loan_Modelling.csv",
                Path(__file__).parent.parent / "data" / "Bank_Personal_Loan.csv",
                Path(__file__).parent / "data" / "Bank_Personal_Loan_Modelling.csv",
            ]

            for dp in data_candidates:
                if dp.exists():
                    try:
                        df = pd.read_csv(dp)
                    except Exception:
                        continue

                    # attempt to infer target column
                    target_col = None
                    for c in df.columns:
                        if "loan" in c.lower() or "personal" in c.lower():
                            target_col = c
                            break
                    if target_col is None:
                        continue

                    # required feature set (use what's available)
                    features = ["Age", "Experience", "Income", "Family", "CCAvg", "Education", "Mortgage"]
                    available_features = [c for c in features if c in df.columns]
                    if len(available_features) < 3:
                        # not enough features to train a reasonable model
                        continue

                    X = df[available_features].fillna(0)
                    y = df[target_col].astype(int)

                    # train a lightweight Decision Tree
                    try:
                        from sklearn.tree import DecisionTreeClassifier
                    except Exception:
                        # sklearn not available
                        return False

                    clf = DecisionTreeClassifier(max_depth=8, random_state=42)
                    clf.fit(X, y)

                    # save trained model for subsequent runs
                    try:
                        model_file.parent.mkdir(parents=True, exist_ok=True)
                        with open(model_file, 'wb') as f:
                            pickle.dump(clf, f)
                    except Exception:
                        # saving is best-effort; still return the in-memory model
                        pass

                    self.model = clf
                    return True

            return False
        except Exception as e:
            print(f"Error loading/training fallback model: {e}")
            return False
    
    def is_loaded(self) -> bool:
        """Check if model is loaded"""
        return self.model is not None
    
    def get_model(self):
        """Get the loaded model"""
        return self.model


class PredictionEngine:
    """Handle predictions and model inference"""
    
    def __init__(self, model):
        """
        Initialize prediction engine
        
        Args:
            model: Trained ML model
        """
        self.model = model
        
    def prepare_features(self, features_dict: Dict[str, float], feature_order: list) -> np.ndarray:
        """
        Prepare features in correct order for model
        
        Args:
            features_dict: Dictionary of feature values
            feature_order: List defining feature order
            
        Returns:
            np.ndarray: Formatted feature array
        """
        feature_values = [features_dict[feature] for feature in feature_order]
        return np.array(feature_values).reshape(1, -1)
    
    def predict(self, features_array: np.ndarray) -> Tuple[int, float]:
        """
        Make prediction on customer data
        
        Args:
            features_array: Prepared feature array
            
        Returns:
            Tuple: (prediction, probability)
        """
        try:
            prediction = self.model.predict(features_array)[0]
            
            # Get probability if available
            if hasattr(self.model, 'predict_proba'):
                probabilities = self.model.predict_proba(features_array)[0]
                probability = max(probabilities)
            else:
                probability = 1.0 if prediction == 1 else 0.0
            
            return int(prediction), float(probability)
        except Exception as e:
            print(f"Error during prediction: {e}")
            return None, None
    
    def get_feature_importance(self) -> Dict[str, float]:
        """
        Get feature importance from model
        
        Returns:
            Dict: Feature importance scores
        """
        try:
            if hasattr(self.model, 'feature_importances_'):
                return self.model.feature_importances_
            else:
                return {}
        except Exception as e:
            print(f"Error getting feature importance: {e}")
            return {}


class DataValidator:
    """Validate and sanitize input data"""
    
    @staticmethod
    def validate_age(age: float) -> Tuple[bool, str]:
        """Validate age input"""
        if not isinstance(age, (int, float)):
            return False, "Age must be a number"
        if age < 18 or age > 100:
            return False, "Age must be between 18 and 100"
        return True, ""
    
    @staticmethod
    def validate_income(income: float) -> Tuple[bool, str]:
        """Validate income input"""
        if not isinstance(income, (int, float)):
            return False, "Income must be a number"
        if income < 0 or income > 500:
            return False, "Income must be between 0 and 500 (in $1000s)"
        return True, ""
    
    @staticmethod
    def validate_experience(experience: float) -> Tuple[bool, str]:
        """Validate experience input"""
        if not isinstance(experience, (int, float)):
            return False, "Experience must be a number"
        if experience < 0 or experience > 50:
            return False, "Experience must be between 0 and 50 years"
        return True, ""
    
    @staticmethod
    def validate_family(family: int) -> Tuple[bool, str]:
        """Validate family size input"""
        if not isinstance(family, int):
            return False, "Family size must be an integer"
        if family < 1 or family > 10:
            return False, "Family size must be between 1 and 10"
        return True, ""
    
    @staticmethod
    def validate_ccavg(ccavg: float) -> Tuple[bool, str]:
        """Validate credit card average input"""
        if not isinstance(ccavg, (int, float)):
            return False, "Credit card average must be a number"
        if ccavg < 0 or ccavg > 20:
            return False, "Credit card average must be between 0 and 20 (in $1000s)"
        return True, ""
    
    @staticmethod
    def validate_education(education: int) -> Tuple[bool, str]:
        """Validate education level input"""
        if not isinstance(education, int):
            return False, "Education must be an integer"
        if education not in [1, 2, 3]:
            return False, "Education must be 1 (Undergrad), 2 (Graduate), or 3 (Advanced)"
        return True, ""
    
    @staticmethod
    def validate_mortgage(mortgage: float) -> Tuple[bool, str]:
        """Validate mortgage input"""
        if not isinstance(mortgage, (int, float)):
            return False, "Mortgage must be a number"
        if mortgage < 0 or mortgage > 1000:
            return False, "Mortgage must be between 0 and 1000 (in $1000s)"
        return True, ""
    
    @staticmethod
    def validate_all(features_dict: Dict[str, Any]) -> Tuple[bool, list]:
        """
        Validate all features
        
        Args:
            features_dict: Dictionary of feature values
            
        Returns:
            Tuple: (is_valid, error_messages)
        """
        errors = []
        
        validators = {
            "Age": DataValidator.validate_age,
            "Experience": DataValidator.validate_experience,
            "Income": DataValidator.validate_income,
            "Family": DataValidator.validate_family,
            "CCAvg": DataValidator.validate_ccavg,
            "Education": DataValidator.validate_education,
            "Mortgage": DataValidator.validate_mortgage,
        }
        
        for feature, validator in validators.items():
            is_valid, error_msg = validator(features_dict[feature])
            if not is_valid:
                errors.append(f"{feature}: {error_msg}")
        
        return len(errors) == 0, errors


class ResultFormatter:
    """Format and display prediction results"""
    
    @staticmethod
    def format_probability(probability: float, decimals: int = 2) -> str:
        """Format probability as percentage"""
        return f"{probability * 100:.{decimals}f}%"
    
    @staticmethod
    def get_prediction_text(prediction: int) -> Tuple[str, str]:
        """
        Get prediction text and color
        
        Args:
            prediction: Binary prediction (0 or 1)
            
        Returns:
            Tuple: (prediction_text, color)
        """
        if prediction == 1:
            return "✓ LOAN LIKELY TO BE ACCEPTED", "#00D084"  # Green
        else:
            return "✗ LOAN LIKELY TO BE REJECTED", "#FF5252"  # Red
    
    @staticmethod
    def create_feature_dataframe(features_dict: Dict[str, float]) -> pd.DataFrame:
        """
        Create DataFrame from features for display
        
        Args:
            features_dict: Dictionary of feature values
            
        Returns:
            pd.DataFrame: Formatted features
        """
        df = pd.DataFrame(list(features_dict.items()), columns=["Feature", "Value"])
        return df
    
    @staticmethod
    def format_feature_importance(importance_dict: Dict[str, float]) -> pd.DataFrame:
        """
        Format feature importance for display
        
        Args:
            importance_dict: Dictionary of feature importance
            
        Returns:
            pd.DataFrame: Sorted importance DataFrame
        """
        df = pd.DataFrame(
            list(importance_dict.items()),
            columns=["Feature", "Importance"]
        ).sort_values("Importance", ascending=False)
        df["Percentage"] = (df["Importance"] * 100).round(2)
        return df


class RiskAnalysis:
    """Analyze risk factors and provide insights"""
    
    @staticmethod
    def analyze_risk_factors(features_dict: Dict[str, float]) -> Dict[str, Any]:
        """
        Analyze risk factors in customer profile
        
        Args:
            features_dict: Customer features
            
        Returns:
            Dict: Risk analysis results
        """
        analysis = {
            "positive_factors": [],
            "risk_factors": [],
            "score": 0,
        }
        
        # Income analysis
        if features_dict["Income"] > 100:
            analysis["positive_factors"].append("High income (>$100K)")
            analysis["score"] += 30
        elif features_dict["Income"] > 50:
            analysis["positive_factors"].append("Moderate income ($50K-$100K)")
            analysis["score"] += 15
        else:
            analysis["risk_factors"].append("Low income (<$50K)")
            analysis["score"] -= 10
        
        # Credit card spending analysis
        if features_dict["CCAvg"] > 5:
            analysis["positive_factors"].append("High credit card usage")
            analysis["score"] += 20
        elif features_dict["CCAvg"] > 2:
            analysis["positive_factors"].append("Moderate credit card usage")
            analysis["score"] += 10
        else:
            analysis["risk_factors"].append("Low credit card activity")
            analysis["score"] -= 5
        
        # Experience analysis
        if features_dict["Experience"] > 15:
            analysis["positive_factors"].append("Significant professional experience")
            analysis["score"] += 15
        elif features_dict["Experience"] < 5:
            analysis["risk_factors"].append("Limited professional experience")
            analysis["score"] -= 10
        
        # Mortgage analysis
        if features_dict["Mortgage"] > 100:
            analysis["positive_factors"].append("Significant financial commitment (mortgage)")
            analysis["score"] += 10
        
        return analysis


def create_summary_stats(features_dict: Dict[str, float]) -> Dict[str, str]:
    """
    Create summary statistics from features
    
    Args:
        features_dict: Customer features
        
    Returns:
        Dict: Summary statistics
    """
    return {
        "Annual Income": f"${features_dict['Income']:.0f}K",
        "Credit Card Avg": f"${features_dict['CCAvg']:.2f}K/month",
        "Mortgage": f"${features_dict['Mortgage']:.0f}K",
        "Professional Experience": f"{features_dict['Experience']:.0f} years",
        "Family Size": f"{int(features_dict['Family'])} members",
        "Age": f"{int(features_dict['Age'])} years",
    }
