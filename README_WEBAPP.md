# Facial Expression Recognition Web Application

A complete, responsive web application for real-time facial expression recognition with drag-and-drop image upload, webcam support, and a results dashboard.

## Features

### 🎯 Core Functionality
- **Image Upload**: Drag-and-drop or click to upload images for emotion detection
- **Webcam Support**: Live facial analysis using device webcam
- **Result Display**: Clear emotion prediction with confidence scores
- **Visualization**: Face detection with bounding box overlay
- **Results Dashboard**: Performance metrics and visualizations
- **Reset Button**: Easy cleanup to upload new images
- **Loading Indicators**: Progress feedback during processing
- **Error Handling**: Clear messages for invalid images or no face detection

### 🎨 Design Features
- **Modern UI**: Gradient background with clean, minimal design
- **Responsive Layout**: Works seamlessly on desktop, tablet, and mobile
- **Interactive Elements**: Smooth animations and hover effects
- **Color-Coded Emotions**: Each emotion has its own distinct color

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager
- A trained model file (`best-weights.pt`) or the ability to train one

### Setup Steps

1. **Install Python Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Download Model Weights (Optional)**
   If you don't have a trained model, you'll need to:
   - Train the model using `code.py`
   - Or download a pre-trained model and place it as `best-weights.pt` in the project root

3. **Install Frontend Dependencies**
   ```bash
   cd function
   npm install
   ```

## Running the Application

### Start the Flask Backend
```bash
python app.py
```

The server will start on `http://localhost:5000`

### Access the Web Interface
Open your browser and navigate to:
```
http://localhost:5000
```

## Usage

### Upload an Image
1. Click or drag-and-drop an image into the upload area
2. Wait for processing (usually 1-2 seconds)
3. View the detected emotion and confidence scores

### Use Webcam
1. Click the "Use Webcam" button
2. Allow camera access when prompted
3. Click "Capture" when ready
4. View results

### View Dashboard
- Scroll down to see performance metrics
- View confusion matrix, accuracy trends, and loss trends
- All visualizations are automatically generated

## API Endpoints

### POST /predict
Upload an image for emotion prediction

**Request:**
- Method: POST
- Content-Type: multipart/form-data
- Body: FormData with 'file' field containing an image

**Response:**
```json
{
  "success": true,
  "predictions": [
    {"emotion": "happy", "confidence": 0.85},
    {"emotion": "neutral", "confidence": 0.10},
    ...
  ],
  "dominant": "happy",
  "confidence": 0.85,
  "face_detected": true,
  "face_count": 1
}
```

### GET /health
Check server status and model availability

**Response:**
```json
{
  "status": "healthy",
  "device": "cuda",
  "model_loaded": true
}
```

## Project Structure

```
FacialExpressionRecognition-main/
├── index.html          # Main web interface
├── app.py              # Flask backend server
├── requirements.txt    # Python dependencies
├── code.py            # Model training code
├── best-weights.pt    # Trained model weights (not included)
└── function/          # Firebase functions
    ├── index.js
    ├── package.json
```

## Supported Emotions

The application recognizes 7 different facial expressions:
1. 😠 Angry
2. 🤢 Disgust
3. 😨 Fear
4. 😊 Happy
5. 😐 Neutral
6. 😢 Sad
7. 😮 Surprise

## Technical Details

### Backend
- **Framework**: Flask
- **Model**: EfficientNet-B0
- **Face Detection**: OpenCV Haar Cascade
- **Device**: Automatically uses GPU if available

### Frontend
- **Pure HTML/CSS/JavaScript**: No frameworks required
- **Responsive Design**: CSS Grid and Flexbox
- **Live Webcam**: MediaDevices API
- **Visualization**: Canvas API for charts

## Troubleshooting

### "No face detected" Error
- Ensure the image contains a clear, frontal face
- Good lighting helps with detection
- Try a different image or adjust your webcam angle

### Model Loading Issues
- Check that `best-weights.pt` exists in the project root
- Verify the model architecture matches the training code
- Check console for specific error messages

### Webcam Not Working
- Ensure camera permissions are granted
- Try refreshing the page and granting permissions again
- Check browser compatibility (Chrome, Firefox, Edge recommended)

## Customization

### Modify Emotion Colors
Edit the `EMOTION_COLORS` array in `index.html`:
```javascript
const EMOTION_COLORS = ['#FF6B6B', '#4ECDC4', '#95E1D3', '#FECA57', '#A8E6CF', '#6C5CE7', '#FFD93D'];
```

### Change Server Port
In `app.py`, modify the port in the last line:
```python
app.run(host='0.0.0.0', port=8080, debug=True)
```

## Development

### Training a New Model
1. Follow the instructions in `code.py`
2. Ensure you have the dataset
3. Adjust hyperparameters as needed
4. Save the trained weights as `best-weights.pt`

### Extending Functionality
- Add new emotions by modifying the `emotions` array
- Integrate with other ML models
- Add user authentication
- Store prediction history

## License

This project is open-source. See the main README.md for details.

## Credits

- Built with PyTorch and Flask
- EfficientNet model for feature extraction
- OpenCV for face detection
- Modern web technologies for the interface

