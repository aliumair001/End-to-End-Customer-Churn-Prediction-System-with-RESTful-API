
import os
import sys
import joblib
from typing import Optional

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class ModelLoader:
   
    
    _instance = None
    _model = None
    _preprocessor = None
    _model_name = None
    _metrics = None
    
    def __new__(cls):
        """Implement singleton pattern."""
        if cls._instance is None:
            cls._instance = super(ModelLoader, cls).__new__(cls)
        return cls._instance
    
    def load_model(self, model_path: str) -> bool:
        
        try:
            if not os.path.exists(model_path):
                print(f"❌ Model file not found: {model_path}")
                return False
            
            # Load the pipeline
            pipeline = joblib.load(model_path)
            
            self._model = pipeline['model']
            self._preprocessor = pipeline['preprocessor']
            self._model_name = pipeline.get('model_name', 'Unknown')
            self._metrics = pipeline.get('metrics', {})
            
            print(f"✓ Model loaded successfully: {self._model_name}")
            if self._metrics:
                print(f"  Training F1-Score: {self._metrics.get('f1_score', 'N/A'):.4f}")
                print(f"  Training Accuracy: {self._metrics.get('accuracy', 'N/A'):.4f}")
            
            return True
            
        except Exception as e:
            print(f"❌ Error loading model: {str(e)}")
            return False
    
    def is_loaded(self) -> bool:
        
        return self._model is not None and self._preprocessor is not None
    
    def get_model(self):
        
        if not self.is_loaded():
            raise RuntimeError("Model not loaded. Call load_model() first.")
        return self._model
    
    def get_preprocessor(self):
       
        if not self.is_loaded():
            raise RuntimeError("Preprocessor not loaded. Call load_model() first.")
        return self._preprocessor
    
    def get_model_name(self) -> Optional[str]:
        
        return self._model_name
    
    def get_metrics(self) -> Optional[dict]:
       
        return self._metrics


# Global instance
model_loader = ModelLoader()
