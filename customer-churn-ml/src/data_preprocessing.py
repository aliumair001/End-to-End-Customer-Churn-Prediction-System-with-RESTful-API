import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from typing import Tuple
import warnings
warnings.filterwarnings('ignore')


class ChurnDataPreprocessor:
    
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.feature_columns = None
        
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
       
        df = df.copy()
        
        # Drop customerID as it's not useful for prediction
        if 'customerID' in df.columns:
            df = df.drop('customerID', axis=1)
        
        # Convert TotalCharges to numeric (it might be object type with spaces)
        if 'TotalCharges' in df.columns:
            df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
            
            # Fill missing TotalCharges with 0 (likely new customers)
            df['TotalCharges'].fillna(0, inplace=True)
        
        # Convert SeniorCitizen to string for consistency
        if 'SeniorCitizen' in df.columns:
            df['SeniorCitizen'] = df['SeniorCitizen'].map({0: 'No', 1: 'Yes'})
        
        print(f"✓ Data cleaned: {df.shape[0]} rows, {df.shape[1]} columns")
        print(f"✓ Missing values: {df.isnull().sum().sum()}")
        
        return df
    
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        
        df = df.copy()
        
        # Create tenure groups
        if 'tenure' in df.columns:
            df['tenure_group'] = pd.cut(
                df['tenure'], 
                bins=[0, 12, 24, 48, 72],
                labels=['0-1 year', '1-2 years', '2-4 years', '4+ years']
            )
        
        # Create average monthly charges
        if 'TotalCharges' in df.columns and 'tenure' in df.columns:
            df['avg_monthly_charges'] = df.apply(
                lambda row: row['TotalCharges'] / row['tenure'] if row['tenure'] > 0 else row['MonthlyCharges'],
                axis=1
            )
        
        print(f"✓ Features engineered: {df.shape[1]} total columns")
        
        return df
    
    def encode_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        
        df = df.copy()
        
        # Identify categorical columns (excluding target if present)
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        
        # Remove 'Churn' from categorical columns if present
        if 'Churn' in categorical_cols:
            categorical_cols.remove('Churn')
        
        # Encode categorical features
        for col in categorical_cols:
            if fit:
                self.label_encoders[col] = LabelEncoder()
                df[col] = self.label_encoders[col].fit_transform(df[col].astype(str))
            else:
                if col in self.label_encoders:
                    # Handle unseen categories
                    df[col] = df[col].astype(str).apply(
                        lambda x: x if x in self.label_encoders[col].classes_ else self.label_encoders[col].classes_[0]
                    )
                    df[col] = self.label_encoders[col].transform(df[col])
        
        print(f"✓ Encoded {len(categorical_cols)} categorical features")
        
        return df
    
    def scale_features(self, X: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
       
        if fit:
            X_scaled = self.scaler.fit_transform(X)
            self.feature_columns = X.columns.tolist()
        else:
            X_scaled = self.scaler.transform(X)
        
        X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
        
        print(f"✓ Scaled {X_scaled_df.shape[1]} features")
        
        return X_scaled_df
    
    def prepare_data(
        self, 
        df: pd.DataFrame, 
        target_col: str = 'Churn',
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        
        # Clean data
        df = self.clean_data(df)
        
        # Engineer features
        df = self.engineer_features(df)
        
        # Encode target variable
        if target_col in df.columns:
            y = df[target_col].map({'No': 0, 'Yes': 1})
            X = df.drop(target_col, axis=1)
        else:
            raise ValueError(f"Target column '{target_col}' not found in dataframe")
        
        # Encode categorical features
        X = self.encode_features(X, fit=True)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"✓ Data split: Train={X_train.shape[0]}, Test={X_test.shape[0]}")
        
        # Scale features
        X_train = self.scale_features(X_train, fit=True)
        X_test = self.scale_features(X_test, fit=False)
        
        return X_train, X_test, y_train, y_test
    
    def transform_new_data(self, df: pd.DataFrame) -> pd.DataFrame:
        
        df = self.clean_data(df)
        
        # Engineer features
        df = self.engineer_features(df)
        
        # Remove target if present
        if 'Churn' in df.columns:
            df = df.drop('Churn', axis=1)
        
        # Encode categorical features
        df = self.encode_features(df, fit=False)
        
        # Scale features
        df = self.scale_features(df, fit=False)
        
        return df


if __name__ == "__main__":
    # Example usage
    from utils import load_data, print_section
    
    print_section("Data Preprocessing Demo")
    
    # Load data
    df = load_data('../data/churn.csv')
    
    # Initialize preprocessor
    preprocessor = ChurnDataPreprocessor()
    
    # Prepare data
    X_train, X_test, y_train, y_test = preprocessor.prepare_data(df)
    
    print(f"\n✓ Preprocessing complete!")
    print(f"  Training set: {X_train.shape}")
    print(f"  Test set: {X_test.shape}")
    print(f"  Target distribution (train): {y_train.value_counts().to_dict()}")
