# app.py
# -------------------------------------------------------------------------
# Music Genre Classification Web App
# -------------------------------------------------------------------------

# --- Import Necessary Libraries ---
import streamlit as st
import tensorflow as tf
import numpy as np
import librosa
import joblib

# --- Load Model and Scaler (cached for performance) ---
@st.cache_data
def load_model_and_scaler():
    try:
        # Load the best model (Random Forest from 3-second dataset)
        try:
            model = joblib.load('best_model.joblib')
            model_type = "Random Forest (Best)"
            st.info("Using Random Forest model trained on 3-second segments (86.6% accuracy).")
        except FileNotFoundError:
            # Fallback to original random forest model
            model = joblib.load('random_forest_model.joblib')
            model_type = "Random Forest"
            st.info("Using Random Forest model for predictions (79% accuracy).")
        
        scaler = joblib.load('scaler.joblib')
        
        # Load feature columns for validation
        try:
            feature_columns = joblib.load('feature_columns.joblib')
            st.info(f"Expected {len(feature_columns)} features from model.")
        except FileNotFoundError:
            feature_columns = None
        
        genre_mapping = {
            0: 'blues', 1: 'classical', 2: 'country', 3: 'disco', 4: 'hiphop',
            5: 'jazz', 6: 'metal', 7: 'pop', 8: 'reggae', 9: 'rock'
        }
        return model, scaler, genre_mapping, model_type, feature_columns
    except FileNotFoundError as e:
        st.error(f"Error loading model or scaler file: {e}. Please ensure the files are in the correct directory.")
        st.stop()
    except Exception as e:
        st.error(f"Unexpected error while loading model/scaler: {e}")
        st.stop()

# --- Feature Extraction ---
def extract_features(audio_file, sample_rate=22050):
    try:
        # Load audio file
        y, sr = librosa.load(audio_file, sr=sample_rate, duration=30)
        
        # Extract all features to match the training data (58 features)
        features = []
        
        # 1. Length
        features.append(len(y))
        
        # 2-3. Chroma STFT (mean and var)
        chroma_stft = librosa.feature.chroma_stft(y=y, sr=sr)
        features.append(np.mean(chroma_stft))
        features.append(np.var(chroma_stft))
        
        # 4-5. RMS (mean and var)
        rms = librosa.feature.rms(y=y)
        features.append(np.mean(rms))
        features.append(np.var(rms))
        
        # 6-7. Spectral Centroid (mean and var)
        spec_cent = librosa.feature.spectral_centroid(y=y, sr=sr)
        features.append(np.mean(spec_cent))
        features.append(np.var(spec_cent))
        
        # 8-9. Spectral Bandwidth (mean and var)
        spec_bw = librosa.feature.spectral_bandwidth(y=y, sr=sr)
        features.append(np.mean(spec_bw))
        features.append(np.var(spec_bw))
        
        # 10-11. Rolloff (mean and var)
        rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
        features.append(np.mean(rolloff))
        features.append(np.var(rolloff))
        
        # 12-13. Zero Crossing Rate (mean and var)
        zcr = librosa.feature.zero_crossing_rate(y)
        features.append(np.mean(zcr))
        features.append(np.var(zcr))
        
        # 14-15. Harmony (mean and var)
        harmony = librosa.effects.harmonic(y)
        features.append(np.mean(harmony))
        features.append(np.var(harmony))
        
        # 16-17. Perceptr (mean and var) - using percussive component
        perceptr = librosa.effects.percussive(y)
        features.append(np.mean(perceptr))
        features.append(np.var(perceptr))
        
        # 18. Tempo
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        features.append(float(tempo))
        
        # 19-58. MFCC features (20 MFCCs, each with mean and var = 40 features)
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
        for i in range(20):
            features.append(np.mean(mfccs[i]))
            features.append(np.var(mfccs[i]))
        
        # Ensure all features are scalar values
        features = [float(f) for f in features]
        
        return np.array(features)
        
    except Exception as e:
        st.error(f"Error processing audio file: {e}")
        return None

# --- Prediction Function ---
def predict_genre(audio_file):
    model, scaler, genre_mapping, model_type, feature_columns = load_model_and_scaler()
    features = extract_features(audio_file)
    if features is None:
        return "Error: Could not process audio file. Please try a different file."
    
    # Debug: Show feature count
    expected_features = len(feature_columns) if feature_columns else 58
    st.info(f"Extracted {len(features)} features from audio file (expected: {expected_features})")
    
    try:
        features_scaled = scaler.transform(features.reshape(1, -1))
    except Exception as e:
        st.error(f"Error during feature scaling: {e}")
        return "Error: Feature scaling failed."
    
    try:
        # Use sklearn model (Random Forest)
        prediction = model.predict(features_scaled)
        probabilities = model.predict_proba(features_scaled)
        
        # Get the predicted genre
        predicted_genre = prediction[0]
        
        # Get confidence score
        max_prob = np.max(probabilities[0])
        confidence = f"{max_prob:.2%}"
        
        # Display confidence information
        st.info(f"Prediction confidence: {confidence}")
        
        return predicted_genre
            
    except Exception as e:
        st.error(f"Error during model prediction: {e}")
        return "Error: Model prediction failed."

# --- Main Streamlit App ---
def main():
    st.title("🎵 Music Genre Classification App")
    st.write(
        "Welcome! This application uses machine learning to "
        "predict the genre of a music track."
    )
    st.write("**Instructions:** Please upload a short audio file in `.wav` format to get started.")
    st.write("**Supported formats:** WAV files (MP3 support can be added)")
    st.write("**Model:** Using Random Forest Classifier trained on 3-second segments (86.6% accuracy)")

    uploaded_file = st.file_uploader("Drag and drop your audio file here", type=['wav'])

    if uploaded_file is not None:
        # Play the uploaded audio file
        st.audio(uploaded_file, format='audio/wav')

        # Show spinner while predicting
        with st.spinner("Classifying your track... 🎶"):
            predicted_genre = predict_genre(uploaded_file)

        # Display prediction result
        st.success(f"Predicted Genre: **{predicted_genre}**")

# --- Entry Point ---
if __name__ == '__main__':
    main()
