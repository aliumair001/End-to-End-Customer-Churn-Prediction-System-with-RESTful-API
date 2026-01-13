import os
import sys
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_preprocessing import ChurnDataPreprocessor
from src.utils import load_data, save_model, print_section


class ChurnModelTrainer:
    
    
    def __init__(self):
        """Initialize the trainer with model configurations."""
        self.models = {
            'Logistic Regression': LogisticRegression(
                max_iter=1000,
                random_state=42,
                class_weight='balanced'
            ),
            'Random Forest': RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                class_weight='balanced',
                n_jobs=-1
            )
        }
        self.trained_models = {}
        self.results = {}
        
    def train_model(self, model_name: str, X_train: pd.DataFrame, y_train: pd.Series):
        
        print(f"\nTraining {model_name}...")
        
        model = self.models[model_name]
        model.fit(X_train, y_train)
        
        self.trained_models[model_name] = model
        print(f"✓ {model_name} trained successfully")
        
    def train_all_models(self, X_train: pd.DataFrame, y_train: pd.Series):
        
        print_section("Training Models")
        
        for model_name in self.models.keys():
            self.train_model(model_name, X_train, y_train)
            
    def evaluate_model(
        self, 
        model_name: str, 
        X_test: pd.DataFrame, 
        y_test: pd.Series
    ) -> dict:
        
        model = self.trained_models[model_name]
        y_pred = model.predict(X_test)
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1_score': f1_score(y_test, y_pred, zero_division=0)
        }
        
        self.results[model_name] = metrics
        
        return metrics
    
    def evaluate_all_models(self, X_test: pd.DataFrame, y_test: pd.Series):
        
        print_section("Evaluating Models")
        
        for model_name in self.trained_models.keys():
            metrics = self.evaluate_model(model_name, X_test, y_test)
            
            print(f"\n{model_name} Performance:")
            print(f"  Accuracy:  {metrics['accuracy']:.4f}")
            print(f"  Precision: {metrics['precision']:.4f}")
            print(f"  Recall:    {metrics['recall']:.4f}")
            print(f"  F1-Score:  {metrics['f1_score']:.4f}")
    
    def get_best_model(self, metric: str = 'f1_score') -> tuple:
        
        if not self.results:
            raise ValueError("No models have been evaluated yet")
        
        best_model_name = max(self.results, key=lambda x: self.results[x][metric])
        best_model = self.trained_models[best_model_name]
        best_metrics = self.results[best_model_name]
        
        return best_model_name, best_model, best_metrics
    
    def save_best_model(self, filepath: str, preprocessor: ChurnDataPreprocessor):
        
        best_model_name, best_model, best_metrics = self.get_best_model()
        
        # Create a pipeline dictionary
        pipeline = {
            'model': best_model,
            'preprocessor': preprocessor,
            'model_name': best_model_name,
            'metrics': best_metrics
        }
        
        save_model(pipeline, filepath)
        
        print(f"\n✓ Best model saved: {best_model_name}")
        print(f"  F1-Score: {best_metrics['f1_score']:.4f}")
        print(f"  Accuracy: {best_metrics['accuracy']:.4f}")


def main():
    """Main training pipeline."""
    print_section("Customer Churn Prediction - Model Training")
    
    # Paths
    data_path = os.path.join('data', 'churn.csv')
    model_path = os.path.join('models', 'churn_model.pkl')
    
    # Load data
    print("\n[1/4] Loading data...")
    df = load_data(data_path)
    
    # Preprocess data
    print("\n[2/4] Preprocessing data...")
    preprocessor = ChurnDataPreprocessor()
    X_train, X_test, y_train, y_test = preprocessor.prepare_data(df)
    
    # Train models
    print("\n[3/4] Training models...")
    trainer = ChurnModelTrainer()
    trainer.train_all_models(X_train, y_train)
    
    # Evaluate models
    print("\n[4/4] Evaluating models...")
    trainer.evaluate_all_models(X_test, y_test)
    
    # Save best model
    print_section("Saving Best Model")
    trainer.save_best_model(model_path, preprocessor)
    
    print("\n" + "=" * 60)
    print("  ✓ Training pipeline completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
