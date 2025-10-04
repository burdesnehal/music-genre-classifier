# Music Genre Classifier

A machine learning project that classifies music genres using both traditional ML models (Random Forest, SVM, Logistic Regression) and Convolutional Neural Networks (CNN) for spectrogram analysis.

## Features

- **Multiple ML Models**: Random Forest, SVM, Logistic Regression
- **CNN for Spectrograms**: Deep learning approach using image classification
- **Interactive Web App**: Streamlit-based interface for real-time predictions
- **Comprehensive Training**: Support for both 30-second and 3-second audio segments
- **High Accuracy**: Best model achieves 86.6% accuracy

## Project Structure

```
music-genre-classifier/
├── app.py                      # Streamlit web application
├── comprehensive_trainer.py    # Train and evaluate all models
├── cnn_trainer.py             # CNN training for spectrograms
├── feature_extractor.py       # Audio feature extraction utilities
├── model_evaluator.py         # Model evaluation utilities
├── requirements.txt           # Python dependencies
├── Data/
│   ├── features_3_sec.csv     # Features from 3-second segments
│   └── images_original/       # Spectrogram images by genre
├── genres_original/           # Original audio files by genre
├── models_30sec/             # Trained models for 30-second data
├── models_3sec/              # Trained models for 3-second data
└── best_model.joblib         # Best performing model
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/music-genre-classifier.git
cd music-genre-classifier
```

2. Create a virtual environment:
```bash
python -m venv venv
```

3. Activate the virtual environment:
```bash
# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

4. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Training Models

1. **Train all models comprehensively**:
```bash
python comprehensive_trainer.py
```

2. **Train CNN for spectrograms**:
```bash
python cnn_trainer.py
```

### Running the Web App

```bash
streamlit run app.py
```

The web app will open in your browser where you can upload audio files for genre classification.

## Model Performance

- **Random Forest (3-second data)**: 86.6% accuracy
- **SVM**: ~79% accuracy
- **Logistic Regression**: ~75% accuracy
- **CNN (Spectrograms)**: Training in progress

## Supported Genres

- Blues
- Classical
- Country
- Disco
- Hip-hop
- Jazz
- Metal
- Pop
- Reggae
- Rock

## Technical Details

### Feature Extraction
- MFCC (Mel-Frequency Cepstral Coefficients)
- Spectral features (centroid, bandwidth, rolloff)
- Zero crossing rate
- Tempo and rhythm features
- Total: 58 features per audio segment

### Data Processing
- Audio files processed in both 30-second and 3-second segments
- Feature normalization using StandardScaler
- Train/test split: 80/20

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is open source and available under the [MIT License](LICENSE).

## Acknowledgments

- Dataset: GTZAN Genre Collection
- Libraries: scikit-learn, TensorFlow, librosa, Streamlit
- Feature extraction techniques based on music information retrieval research