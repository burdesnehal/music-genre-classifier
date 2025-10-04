# Import necessary libraries
import pandas as pd
import numpy as np
import joblib 
import tensorflow as tf 
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
# Import visualization libraries
import matplotlib.pyplot as plt
import seaborn as sns

print("--- Model Evaluation Script ---")

try:
    # --- 1. Load Data ---
    print("\n[1/6] Loading and preparing test data...")
    features_df = pd.read_csv("features_30_sec.csv")
    # Drop non-numeric columns: filename and label
    X = features_df.drop(['filename', 'label'], axis=1)
    y = features_df['label']
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # --- 2. Load Scaler & Models ---
    print("\n[2/6] Loading scaler and models...")
    scaler = joblib.load('scaler.joblib')
    log_reg_model = joblib.load('logistic_regression_model.joblib')
    svm_model = joblib.load('svm_model.joblib')
    rf_model = joblib.load('random_forest_model.joblib')
    
    # Try to load CNN model, use quick version if full version not available
    try:
        cnn_model = tf.keras.models.load_model('music_genre_cnn.h5', compile=False)
        cnn_label_encoder = joblib.load('cnn_label_encoder.joblib')
        print("Full CNN model loaded.")
    except FileNotFoundError:
        print("Full CNN model not found. Loading quick test CNN model...")
        cnn_model = tf.keras.models.load_model('music_genre_cnn_quick.h5', compile=False)
        cnn_label_encoder = joblib.load('cnn_label_encoder_quick.joblib')
        print("Quick CNN model loaded (note: this was trained on limited data)")

    # --- 3. Prepare Test Data ---
    print("\n[3/6] Preparing test data for predictions...")
    X_test_scaled = scaler.transform(X_test)
    
    # Note: CNN was trained on image data, not feature data
    # For demonstration, we'll skip CNN evaluation since it needs image inputs
    print("Note: CNN model requires spectrogram image inputs, not feature vectors.")
    print("CNN evaluation will be skipped in this feature-based evaluation.")

    # --- 4. Generate Predictions ---
    print("\n[4/6] Generating predictions...")
    y_pred_log_reg = log_reg_model.predict(X_test_scaled)
    y_pred_svm = svm_model.predict(X_test_scaled)
    y_pred_rf = rf_model.predict(X_test_scaled)
    
    # Skip CNN predictions for feature-based evaluation
    print("Skipping CNN predictions (requires image input, not features)")

    # --- 5. Classification Reports ---
    genre_names = [
        'blues', 'classical', 'country', 'disco', 'hiphop', 
        'jazz', 'metal', 'pop', 'reggae', 'rock'
    ]

    print("\n" + "="*60)
    print("      Classification Report: Logistic Regression")
    print("="*60)
    print(classification_report(y_test, y_pred_log_reg, target_names=genre_names))

    print("\n" + "="*60)
    print("      Classification Report: Support Vector Machine (SVM)")
    print("="*60)
    print(classification_report(y_test, y_pred_svm, target_names=genre_names))

    print("\n" + "="*60)
    print("      Classification Report: Random Forest")
    print("="*60)
    print(classification_report(y_test, y_pred_rf, target_names=genre_names))

    print("\n" + "="*60)
    print("      NOTE: CNN Evaluation Skipped")
    print("="*60)
    print("CNN model requires spectrogram images as input, not feature vectors.")
    print("To evaluate CNN, use the spectrogram images from Data/images_original/")

    # --- 6. Confusion Matrices ---
    print("\n[5/6] Computing confusion matrices...")
    cm_log_reg = confusion_matrix(y_test, y_pred_log_reg)
    cm_svm = confusion_matrix(y_test, y_pred_svm)
    cm_rf = confusion_matrix(y_test, y_pred_rf)
    print("Confusion matrices computed successfully.")

    # --- 7. Visualize Confusion Matrices ---
    print("\n[6/6] Plotting confusion matrices...")
    
    def plot_confusion_matrix(cm, labels, title, ax):
        """Helper function to plot confusion matrices as heatmaps."""
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=labels,
            yticklabels=labels,
            ax=ax
        )
        ax.set_title(title, fontsize=14)
        ax.set_xlabel('Predicted Label')
        ax.set_ylabel('True Label')

    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Confusion Matrices for Traditional ML Models', fontsize=20)

    plot_confusion_matrix(cm_log_reg, genre_names, 'Logistic Regression', axes[0, 0])
    plot_confusion_matrix(cm_svm, genre_names, 'Support Vector Machine', axes[0, 1])
    plot_confusion_matrix(cm_rf, genre_names, 'Random Forest', axes[1, 0])
    
    # Add text explanation in the 4th subplot
    axes[1, 1].text(0.5, 0.5, 'CNN Evaluation\nRequires Spectrogram\nImage Inputs\n\n(Not Feature Vectors)', 
                    horizontalalignment='center', verticalalignment='center', 
                    transform=axes[1, 1].transAxes, fontsize=16, 
                    bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
    axes[1, 1].set_xticks([])
    axes[1, 1].set_yticks([])
    axes[1, 1].set_title('CNN Model Note', fontsize=14)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

    print("\n✅ Evaluation complete. Reports and confusion matrices generated for traditional ML models.")
    print("Note: CNN evaluation requires spectrogram image inputs and was skipped in this feature-based evaluation.")

except FileNotFoundError as e:
    print(f"\n❌ ERROR: A required file was not found: {e.filename}")
    print("Please ensure all model files ('scaler.joblib', '*.joblib', 'music_genre_cnn.h5') and 'features.csv' are in the correct directory.")
except Exception as e:
    print(f"\n❌ An unexpected error occurred: {e}")
