# Facial Expression Recognition Web Application

A complete web-based facial expression recognition system using EfficientNet-B0 deep learning model.

## ✅ Status: READY TO USE

The application is **fully functional** and ready to classify emotions!

- **Web Interface**: http://localhost:5000
- **Model**: EfficientNet-B0 (PyTorch)
- **Status**: Model loaded successfully
- **Device**: CPU
- **Supported Emotions**: Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise

## 🚀 Quick Start

1. **Server is already running** at http://localhost:5000

2. **Open your browser** and navigate to: http://localhost:5000

3. **Upload an image** with a face to detect emotions!

## 🎯 Features

- ✅ Drag-and-drop image upload
- ✅ Webcam support for live capture
- ✅ Real-time emotion detection
- ✅ Confidence scores for all 7 emotions
- ✅ Results dashboard with visualizations
- ✅ Face detection with bounding boxes
- ✅ Responsive design (works on all devices)
- ✅ Reset functionality
- ✅ Loading indicators
- ✅ Error handling

## 📊 Supported Emotions

1. 😠 Angry
2. 🤢 Disgust
3. 😨 Fear
4. 😊 Happy
5. 😐 Neutral
6. 😢 Sad
7. 😮 Surprise

## 🎨 How to Use

### Upload an Image
1. Click or drag-and-drop an image into the upload area
2. Wait 1-2 seconds for processing
3. View the detected emotion and confidence scores

### Use Webcam
1. Click "📹 Use Webcam" button
2. Allow camera permissions
3. Click "📸 Capture" when ready
4. View results

## 🛠️ Technical Details

### Backend
- **Framework**: Flask
- **Deep Learning**: PyTorch
- **Model**: EfficientNet-B0
- **Face Detection**: OpenCV Haar Cascade
- **Image Processing**: torchvision

### Frontend
- **Pure HTML/CSS/JavaScript**
- **Responsive Design**
- **No frameworks required**

### Model Architecture
```python
EfficientNet-B0
├── Input: 48x48x3 RGB images
├── EfficientNet Backbone (pre-trained)
└── Output: 7 emotion classes
```

## 📁 Project Structure

```
FacialExpressionRecognition-main/
├── app.py              # Flask backend with PyTorch model
├── index.html          # Web interface
├── best-weights.pt     # Trained model weights ✨
├── requirements.txt    # Python dependencies
├── model_training_code.py  # Training code
└── README.md           # This file
```

## 🔧 API Endpoints

### POST /predict
Upload an image for emotion prediction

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
  "face_count": 1,
  "box": {"x": 100, "y": 50, "w": 150, "h": 150}
}
```

### GET /health
Check server status

**Response:**
```json
{
  "status": "healthy",
  "device": "cpu",
  "model_type": "EfficientNet-B0 (PyTorch)",
  "model_loaded": true,
  "emotions": ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
}
```

## 📦 Dependencies

- Flask (web framework)
- PyTorch (deep learning)
- torchvision (image transforms)
- OpenCV (face detection)
- Pillow (image processing)
- numpy (numerical operations)
- timm (EfficientNet model)

## 🎉 Usage Tips

1. **Best Results**: Use clear, frontal face photos with good lighting
2. **Image Format**: JPG, PNG, JPEG, GIF, BMP
3. **Face Size**: Ensure the face is clearly visible (at least 100x100 pixels)
4. **Lighting**: Good lighting improves accuracy
5. **Multiple Faces**: The app detects the first face found

## 🐛 Troubleshooting

### "No face detected" error?
- Use a clear, frontal face photo
- Ensure good lighting
- Try a different image or angle

### Server not starting?
- Check if port 5000 is available
- Ensure all dependencies are installed
- Check console for error messages

### Webcam not working?
- Grant camera permissions
- Refresh the page
- Try a different browser (Chrome recommended)

## 📈 Performance

- **Inference Time**: ~500ms per image (CPU)
- **Accuracy**: Trained on facial expression dataset
- **Face Detection**: OpenCV Haar Cascade
- **Model Size**: ~18MB (best-weights.pt)

## 🌟 Credits

- Built with PyTorch and Flask
- EfficientNet for feature extraction
- OpenCV for face detection
- Modern web technologies for interface

---

**Happy emotion detecting! 😊**
