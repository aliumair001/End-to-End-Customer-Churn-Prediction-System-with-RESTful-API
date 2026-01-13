
import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc
)
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import load_model, load_data, print_section
from src.data_preprocessing import ChurnDataPreprocessor


class ChurnModelEvaluator:
    
    
    def __init__(self, model_path: str):
       
        pipeline = load_model(model_path)
        self.model = pipeline['model']
        self.preprocessor = pipeline['preprocessor']
        self.model_name = pipeline['model_name']
        self.training_metrics = pipeline.get('metrics', {})
        
    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
       
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1_score': f1_score(y_test, y_pred, zero_division=0),
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'classification_report': classification_report(y_test, y_pred)
        }
        
        return metrics, y_pred, y_pred_proba
    
    def print_metrics(self, metrics: dict):
        
        print_section(f"{self.model_name} - Evaluation Results")
        
        print(f"\nAccuracy:  {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall:    {metrics['recall']:.4f}")
        print(f"F1-Score:  {metrics['f1_score']:.4f}")
        
        print("\n" + "-" * 60)
        print("Confusion Matrix:")
        print("-" * 60)
        cm = metrics['confusion_matrix']
        print(f"  True Negatives:  {cm[0][0]:>6}")
        print(f"  False Positives: {cm[0][1]:>6}")
        print(f"  False Negatives: {cm[1][0]:>6}")
        print(f"  True Positives:  {cm[1][1]:>6}")
        
        print("\n" + "-" * 60)
        print("Classification Report:")
        print("-" * 60)
        print(metrics['classification_report'])
    
    def plot_confusion_matrix(self, cm: np.ndarray, save_path: str = None):
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm, 
            annot=True, 
            fmt='d', 
            cmap='Blues',
            xticklabels=['No Churn', 'Churn'],
            yticklabels=['No Churn', 'Churn']
        )
        plt.title(f'Confusion Matrix - {self.model_name}')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Confusion matrix saved to: {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_roc_curve(self, y_test: pd.Series, y_pred_proba: np.ndarray, save_path: str = None):
        
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {self.model_name}')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ ROC curve saved to: {save_path}")
        else:
            plt.show()
        
        plt.close()


def main():
    """Main evaluation pipeline."""
    print_section("Customer Churn Prediction - Model Evaluation")
    
    # Paths
    data_path = os.path.join('data', 'churn.csv')
    model_path = os.path.join('models', 'churn_model.pkl')
    viz_dir = os.path.join('visualizations')
    
    # Create visualizations directory
    os.makedirs(viz_dir, exist_ok=True)
    
    # Load data
    print("\n[1/3] Loading data...")
    df = load_data(data_path)
    
    # Preprocess data
    print("\n[2/3] Preprocessing data...")
    preprocessor = ChurnDataPreprocessor()
    X_train, X_test, y_train, y_test = preprocessor.prepare_data(df)
    
    # Evaluate model
    print("\n[3/3] Evaluating model...")
    evaluator = ChurnModelEvaluator(model_path)
    metrics, y_pred, y_pred_proba = evaluator.evaluate(X_test, y_test)
    
    # Print metrics
    evaluator.print_metrics(metrics)
    
    # Generate and save plots
    print("\n" + "=" * 60)
    print("  Generating visualizations...")
    print("=" * 60)
    
    cm_path = os.path.join(viz_dir, 'confusion_matrix.png')
    roc_path = os.path.join(viz_dir, 'roc_curve.png')
    
    evaluator.plot_confusion_matrix(metrics['confusion_matrix'], save_path=cm_path)
    evaluator.plot_roc_curve(y_test, y_pred_proba, save_path=roc_path)
    
    print("\n" + "=" * 60)
    print("  ✓ Evaluation completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
