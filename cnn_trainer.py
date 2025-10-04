# --- 1. Imports ---
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import cv2
import os
import joblib

# --- 2. Data Loading & Preparation ---
print("Loading spectrogram images...")

# Define the path to images and genres
data_path = "Data/images_original"
genres = ['blues', 'classical', 'country', 'disco', 'hiphop', 'jazz', 'metal', 'pop', 'reggae', 'rock']

# Initialize lists to store images and labels
X = []
y = []

# Load images for each genre
for i, genre in enumerate(genres):
    genre_path = os.path.join(data_path, genre)
    print(f"Loading {genre} images...")
    
    for filename in os.listdir(genre_path):
        if filename.endswith('.png'):
            img_path = os.path.join(genre_path, filename)
            
            # Load image in grayscale
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            
            # Resize image to consistent size (128x128)
            img = cv2.resize(img, (128, 128))
            
            # Normalize pixel values to 0-1 range
            img = img / 255.0
            
            X.append(img)
            y.append(genre)

# Convert to numpy arrays
X = np.array(X)
y = np.array(y)

print(f"Loaded {len(X)} images")
print(f"Image shape: {X[0].shape}")
print(f"Genres: {set(y)}")

# Encode labels to integers
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Reshape for CNN (adding channel dimension)
X = X.reshape(-1, 128, 128, 1)

print(f"Final X shape: {X.shape}")
print(f"Final y shape: {y_encoded.shape}")
print(f"Number of classes: {len(genres)}")

# Split dataset into train/test
X_train_cnn, X_test_cnn, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)

print("Train shape:", X_train_cnn.shape)
print("Test shape:", X_test_cnn.shape)

# --- 3. CNN Model Architecture ---
print("\n--- Building the CNN Model ---")
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(128, 128, 1)),
    MaxPooling2D((2,2)),
    
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D((2,2)),
    
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(10, activation='softmax')   # 10 genres
])

model.summary()

# --- 4. Compile the Model ---
print("\n--- Compiling the CNN Model ---")
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
print("Model compiled successfully. It is now ready to be trained.")

# --- 5. Train the Model ---
print("\n--- Starting Model Training ---")
history = model.fit(
    X_train_cnn, y_train,
    epochs=10,             # keep small for testing, can increase to 50
    batch_size=32,
    validation_split=0.2
)
print("\n--- Model Training Complete ---")

# --- 6. Plot Training History ---
print("\n--- Plotting Training and Validation History ---")

def plot_history(history):
    """Plots accuracy and loss for training and validation sets."""
    fig, axs = plt.subplots(2, 1, figsize=(10, 10))

    # Accuracy
    axs[0].plot(history.history["accuracy"], label="Training Accuracy")
    axs[0].plot(history.history["val_accuracy"], label="Validation Accuracy")
    axs[0].set_ylabel("Accuracy")
    axs[0].set_title("Training and Validation Accuracy")
    axs[0].legend(loc="lower right")

    # Loss
    axs[1].plot(history.history["loss"], label="Training Loss")
    axs[1].plot(history.history["val_loss"], label="Validation Loss")
    axs[1].set_ylabel("Loss")
    axs[1].set_xlabel("Epoch")
    axs[1].set_title("Training and Validation Loss")
    axs[1].legend(loc="upper right")

    plt.tight_layout()
    plt.show()

plot_history(history)

# --- 7. Save the Trained Model ---
print("\n--- Saving the trained CNN model to disk ---")
model.save("music_genre_cnn.h5")
print("\nModel successfully saved as 'music_genre_cnn.h5' in your project directory.")

# Save the label encoder for future predictions
joblib.dump(label_encoder, 'cnn_label_encoder.joblib')
print("Label encoder saved as 'cnn_label_encoder.joblib'")
print(f"Genre mapping: {dict(zip(range(len(genres)), genres))}")

# --- 8. Evaluate on Test Set ---
print("\n--- Evaluating the Model on Test Data ---")
loss, acc = model.evaluate(X_test_cnn, y_test)
print(f"Test Accuracy: {acc:.2f}")
print(f"Test Loss: {loss:.4f}")

# --- 9. Reload and Verify ---
print("\n--- Reloading model to verify ---")
loaded_model = load_model("music_genre_cnn.h5")
loss, acc = loaded_model.evaluate(X_test_cnn, y_test)
print(f"Reloaded Model Accuracy: {acc:.2f}")
