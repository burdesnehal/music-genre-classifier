# Comprehensive Music Genre Classification Trainer
# This script trains models using both feature files and handles data properly

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

def load_and_prepare_data(feature_file):
    """Load and prepare feature data for training"""
    print(f"Loading data from {feature_file}...")
    
    # Load the dataset
    df = pd.read_csv(feature_file)
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
    # Separate features and labels
    # Drop filename and label columns to get only numeric features
    feature_columns = [col for col in df.columns if col not in ['filename', 'label']]
    X = df[feature_columns]
    y = df['label']
    
    print(f"Features shape: {X.shape}")
    print(f"Number of features: {len(feature_columns)}")
    print(f"Unique genres: {y.unique()}")
    print(f"Genre distribution:")
    print(y.value_counts())
    
    return X, y, feature_columns

def train_models(X, y, dataset_name):
    """Train multiple models and return them with their scores"""
    print(f"\n--- Training Models for {dataset_name} ---")
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    
    # Scale the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Initialize models
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'SVM': SVC(probability=True, random_state=42)
    }
    
    # Train and evaluate models
    results = {}
    trained_models = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train_scaled, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"{name} Accuracy: {accuracy:.4f}")
        
        # Store results
        results[name] = {
            'model': model,
            'accuracy': accuracy,
            'predictions': y_pred,
            'test_labels': y_test
        }
        trained_models[name] = model
    
    return trained_models, scaler, results, X_test_scaled, y_test

def save_models(models, scaler, dataset_name, feature_columns):
    """Save the trained models and scaler"""
    print(f"\n--- Saving Models for {dataset_name} ---")
    
    # Create a directory for this dataset's models
    model_dir = f"models_{dataset_name}"
    os.makedirs(model_dir, exist_ok=True)
    
    # Save scaler
    scaler_path = os.path.join(model_dir, 'scaler.joblib')
    joblib.dump(scaler, scaler_path)
    print(f"Scaler saved to {scaler_path}")
    
    # Save models
    for name, model in models.items():
        model_name = name.lower().replace(' ', '_')
        model_path = os.path.join(model_dir, f'{model_name}_model.joblib')
        joblib.dump(model, model_path)
        print(f"{name} model saved to {model_path}")
    
    # Save feature column names for reference
    feature_path = os.path.join(model_dir, 'feature_columns.joblib')
    joblib.dump(feature_columns, feature_path)
    print(f"Feature columns saved to {feature_path}")

def main():
    """Main training function"""
    print("=== Comprehensive Music Genre Classification Trainer ===\n")
    
    # Check which feature files are available
    feature_files = []
    if os.path.exists('features_30_sec.csv'):
        feature_files.append(('features_30_sec.csv', '30sec'))
    if os.path.exists('Data/features_3_sec.csv'):
        feature_files.append(('Data/features_3_sec.csv', '3sec'))
    
    if not feature_files:
        print("No feature files found! Please ensure you have either:")
        print("- features_30_sec.csv")
        print("- Data/features_3_sec.csv")
        return
    
    print(f"Found {len(feature_files)} feature files to process:")
    for file_path, name in feature_files:
        print(f"- {file_path} ({name})")
    
    all_results = {}
    
    # Process each feature file
    for file_path, dataset_name in feature_files:
        print(f"\n{'='*60}")
        print(f"Processing {dataset_name} dataset: {file_path}")
        print(f"{'='*60}")
        
        try:
            # Load and prepare data
            X, y, feature_columns = load_and_prepare_data(file_path)
            
            # Train models
            models, scaler, results, X_test, y_test = train_models(X, y, dataset_name)
            
            # Save models
            save_models(models, scaler, dataset_name, feature_columns)
            
            # Store results for comparison
            all_results[dataset_name] = results
            
            # Print detailed classification report for best model
            best_model_name = max(results.keys(), key=lambda k: results[k]['accuracy'])
            best_model = results[best_model_name]
            
            print(f"\n--- Best Model for {dataset_name}: {best_model_name} ---")
            print(f"Accuracy: {best_model['accuracy']:.4f}")
            print("\nDetailed Classification Report:")
            print(classification_report(
                best_model['test_labels'], 
                best_model['predictions'],
                target_names=sorted(y.unique())
            ))
            
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            continue
    
    # Print final comparison
    print(f"\n{'='*60}")
    print("FINAL RESULTS COMPARISON")
    print(f"{'='*60}")
    
    for dataset_name, results in all_results.items():
        print(f"\n{dataset_name.upper()} Dataset:")
        for model_name, result in results.items():
            print(f"  {model_name}: {result['accuracy']:.4f}")
    
    # Find overall best model
    if all_results:
        best_overall = None
        best_accuracy = 0
        best_dataset = None
        
        for dataset_name, results in all_results.items():
            for model_name, result in results.items():
                if result['accuracy'] > best_accuracy:
                    best_accuracy = result['accuracy']
                    best_overall = model_name
                    best_dataset = dataset_name
        
        print(f"\n🏆 OVERALL BEST MODEL:")
        print(f"   Dataset: {best_dataset}")
        print(f"   Model: {best_overall}")
        print(f"   Accuracy: {best_accuracy:.4f}")
        
        # Copy best model to main directory for easy access
        model_dir = f"models_{best_dataset}"
        best_model_file = f"{best_overall.lower().replace(' ', '_')}_model.joblib"
        
        import shutil
        shutil.copy(os.path.join(model_dir, 'scaler.joblib'), 'scaler.joblib')
        shutil.copy(os.path.join(model_dir, best_model_file), f'best_model.joblib')
        shutil.copy(os.path.join(model_dir, 'feature_columns.joblib'), 'feature_columns.joblib')
        
        print(f"\n✅ Best model files copied to main directory:")
        print(f"   - scaler.joblib")
        print(f"   - best_model.joblib")
        print(f"   - feature_columns.joblib")

if __name__ == "__main__":
    main()