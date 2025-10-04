# --- Quick CNN Test Version (loads fewer images) ---
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from sklearn.model_selection import train_test_split
import cv2
import os
from sklearn.preprocessing import LabelEncoder
import joblib

print("Loading spectrogram images (quick test - 20 images per genre)...")

# Define the path to images and genres
data_path = "Data/images_original"
genres = ['blues', 'classical', 'country', 'disco', 'hiphop', 'jazz', 'metal', 'pop', 'reggae', 'rock']

# Initialize lists to store images and labels
X = []
y = []

# Load limited images for each genre (for quick testing)
max_images_per_genre = 20

for i, genre in enumerate(genres):
    genre_path = os.path.join(data_path, genre)
    print(f"Loading {genre} images...")
    
    count = 0
    for filename in os.listdir(genre_path):
        if filename.endswith('.png') and count < max_images_per_genre:
            img_path = os.path.join(genre_path, filename)
            
            # Load image in grayscale
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            
            # Resize image to consistent size (64x64 for faster processing)
            img = cv2.resize(img, (64, 64))
            
            # Normalize pixel values to 0-1 range
            img = img / 255.0
            
            X.append(img)
            y.append(genre)
            count += 1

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
X = X.reshape(-1, 64, 64, 1)

print(f"Final X shape: {X.shape}")
print(f"Final y shape: {y_encoded.shape}")
print(f"Number of classes: {len(genres)}")

# Split dataset into train/test
X_train_cnn, X_test_cnn, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)

print("Train shape:", X_train_cnn.shape)
print("Test shape:", X_test_cnn.shape)

# --- CNN Model Architecture (smaller for quick test) ---
print("\n--- Building the CNN Model ---")
model = Sequential([
    Conv2D(16, (3,3), activation='relu', input_shape=(64, 64, 1)),
    MaxPooling2D((2,2)),
    
    Conv2D(32, (3,3), activation='relu'),
    MaxPooling2D((2,2)),
    
    Flatten(),
    Dense(64, activation='relu'),
    Dropout(0.5),
    Dense(10, activation='softmax')   # 10 genres
])

model.summary()

# --- Compile the Model ---
print("\n--- Compiling the CNN Model ---")
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
print("Model compiled successfully. It is now ready to be trained.")

# --- Train the Model (fewer epochs for quick test) ---
print("\n--- Starting Model Training (Quick Test) ---")
history = model.fit(
    X_train_cnn, y_train,
    epochs=5,              # reduced for quick test
    batch_size=16,         # smaller batch size
    validation_split=0.2,
    verbose=1
)
print("\n--- Model Training Complete ---")

# --- Evaluate on Test Set ---
print("\n--- Evaluating the Model on Test Data ---")
loss, acc = model.evaluate(X_test_cnn, y_test)
print(f"Test Accuracy: {acc:.2f}")
print(f"Test Loss: {loss:.4f}")

# --- Save the Quick Test Model ---
print("\n--- Saving the quick test CNN model to disk ---")
model.save("music_genre_cnn_quick.h5")
joblib.dump(label_encoder, 'cnn_label_encoder_quick.joblib')
print("Quick test model saved as 'music_genre_cnn_quick.h5'")
print("Quick test label encoder saved as 'cnn_label_encoder_quick.joblib'")
print(f"Genre mapping: {dict(zip(range(len(genres)), genres))}")