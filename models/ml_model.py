import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

class CreditCardMLModel:
    """
    Machine Learning model for predicting user credit card preferences
    using Random Forest classifier
    """
    
    def __init__(self):
        self.model = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            max_depth=10,
            min_samples_split=5
        )
        self.label_encoders = {}
        self.feature_columns = [
            'age', 'monthly_salary', 'shopping_spend', 'dining_spend',
            'travel_spend', 'fuel_spend', 'lifestyle_encoded', 'card_usage_encoded'
        ]
        self.is_trained = False
        
    def _encode_categorical_features(self, df, fit=True):
        """Encode categorical features using LabelEncoder"""
        df_encoded = df.copy()
        
        categorical_columns = ['lifestyle', 'card_usage']
        
        for col in categorical_columns:
            if col in df_encoded.columns:
                if fit:
                    self.label_encoders[col] = LabelEncoder()
                    df_encoded[f'{col}_encoded'] = self.label_encoders[col].fit_transform(df_encoded[col])
                else:
                    if col in self.label_encoders:
                        # Handle unknown categories by using the most frequent category
                        try:
                            df_encoded[f'{col}_encoded'] = self.label_encoders[col].transform(df_encoded[col])
                        except ValueError:
                            # If unknown category, use the most frequent one (index 0)
                            df_encoded[f'{col}_encoded'] = 0
                    else:
                        df_encoded[f'{col}_encoded'] = 0
        
        return df_encoded
    
    def _prepare_features(self, df):
        """Prepare features for training/prediction"""
        # Encode categorical features
        df_encoded = self._encode_categorical_features(df, fit=not self.is_trained)
        
        # Select feature columns
        X = df_encoded[self.feature_columns]
        
        return X
    
    def train(self, customers_df):
        """Train the Random Forest model on customer data"""
        try:
            print("Training credit card recommendation model...")
            
            # Prepare features
            X = self._prepare_features(customers_df)
            
            # Prepare target variable
            if 'preferred_card_type' in customers_df.columns:
                self.target_encoder = LabelEncoder()
                y = self.target_encoder.fit_transform(customers_df['preferred_card_type'])
            else:
                raise ValueError("Target column 'preferred_card_type' not found in training data")
            
            # Split data for validation (use smaller test size for limited data)
            # Adjust test_size based on dataset size to ensure enough samples per class
            n_samples = len(X)
            n_classes = len(np.unique(y))
            test_size = max(0.1, min(0.3, (n_classes * 2) / n_samples))
            
            # Only stratify if we have enough samples
            if n_samples >= n_classes * 2:
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, random_state=42, stratify=y
                )
            else:
                # Don't stratify if too few samples
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, random_state=42
                )
            
            # Train the model
            self.model.fit(X_train, y_train)
            
            # Validate the model
            y_pred = self.model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            
            print(f"Model training completed. Accuracy: {accuracy:.2%}")
            print("\nFeature Importance:")
            for feature, importance in zip(self.feature_columns, self.model.feature_importances_):
                print(f"  {feature}: {importance:.3f}")
            
            self.is_trained = True
            
            # Save the trained model
            self._save_model()
            
            return True
            
        except Exception as e:
            print(f"Error training model: {str(e)}")
            return False
    
    def predict_user_preferences(self, user_data):
        """Predict user preferences based on their profile"""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        try:
            # Convert user data to DataFrame
            user_df = pd.DataFrame([user_data])
            
            # Prepare features
            X_user = self._prepare_features(user_df)
            
            # Get prediction probabilities
            pred_proba = self.model.predict_proba(X_user)[0]
            
            # Get class predictions
            predictions = {}
            classes = self.target_encoder.classes_
            
            for i, class_name in enumerate(classes):
                predictions[class_name] = pred_proba[i]
            
            # Also get the top prediction
            top_prediction_idx = np.argmax(pred_proba)
            top_prediction = classes[top_prediction_idx]
            
            predictions['top_prediction'] = top_prediction
            predictions['confidence'] = pred_proba[top_prediction_idx]
            
            return predictions
            
        except Exception as e:
            print(f"Error making prediction: {str(e)}")
            return {}
    
    def get_feature_importance(self):
        """Get feature importance scores"""
        if not self.is_trained:
            return {}
        
        importance_dict = {}
        for feature, importance in zip(self.feature_columns, self.model.feature_importances_):
            importance_dict[feature] = importance
        
        return importance_dict
    
    def _save_model(self):
        """Save the trained model and encoders"""
        try:
            os.makedirs('saved_models', exist_ok=True)
            
            # Save the model
            joblib.dump(self.model, 'saved_models/credit_card_model.pkl')
            
            # Save encoders
            joblib.dump(self.label_encoders, 'saved_models/label_encoders.pkl')
            joblib.dump(self.target_encoder, 'saved_models/target_encoder.pkl')
            
            print("Model saved successfully!")
            
        except Exception as e:
            print(f"Error saving model: {str(e)}")
    
    def load_model(self):
        """Load a pre-trained model"""
        try:
            if (os.path.exists('saved_models/credit_card_model.pkl') and 
                os.path.exists('saved_models/label_encoders.pkl') and
                os.path.exists('saved_models/target_encoder.pkl')):
                
                self.model = joblib.load('saved_models/credit_card_model.pkl')
                self.label_encoders = joblib.load('saved_models/label_encoders.pkl')
                self.target_encoder = joblib.load('saved_models/target_encoder.pkl')
                
                self.is_trained = True
                print("Model loaded successfully!")
                return True
            else:
                print("No saved model found. Training new model...")
                return False
                
        except Exception as e:
            print(f"Error loading model: {str(e)}")
            return False
