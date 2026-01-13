import os
import joblib
import pandas as pd
from typing import Any, Tuple


def load_data(filepath: str) -> pd.DataFrame:
   
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Data file not found: {filepath}")
    
    try:
        df = pd.read_csv(filepath)
        print(f"✓ Data loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns")
        return df
    except pd.errors.EmptyDataError:
        raise pd.errors.EmptyDataError(f"The file {filepath} is empty")


def save_model(model: Any, filepath: str) -> None:
    
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(model, filepath)
    print(f"✓ Model saved to: {filepath}")


def load_model(filepath: str) -> Any:
    
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Model file not found: {filepath}")
    
    model = joblib.load(filepath)
    print(f"✓ Model loaded from: {filepath}")
    return model


def print_section(title: str) -> None:
   
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)
