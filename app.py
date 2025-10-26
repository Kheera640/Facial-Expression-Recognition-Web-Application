from flask import Flask, request, jsonify, render_template_string, send_from_directory
from PIL import Image
import numpy as np
import io
import cv2
import os
import torch
import torchvision.transforms as T
import timm

app = Flask(__name__)

# Enable CORS manually for local development
@app.after_request
def after_request(response):
    response.headers.add('Access-Control-Allow-Origin', '*')
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
    response.headers.add('Access-Control-Allow-Methods', 'GET,PUT,POST,DELETE,OPTIONS')
    return response

# Load the PyTorch emotion detection model
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model_path = 'best-weights.pt'
emotions = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
labels = {i: emotion for i, emotion in enumerate(emotions)}

# Model architecture
class FaceModel(torch.nn.Module):
    def __init__(self):
        super(FaceModel, self).__init__()
        self.eff_net = timm.create_model('efficientnet_b0', pretrained=False, num_classes=7)

    def forward(self, images, labels=None):
        logits = self.eff_net(images)
        if labels is not None:
            loss = torch.nn.CrossEntropyLoss()(logits, labels)
            return logits, loss
        return logits

# Initialize model
model = FaceModel()
model.to(device)

# Load model weights
try:
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        print(f"Model loaded successfully from {model_path}")
    else:
        print(f"Warning: Model weights not found at {model_path}")
except Exception as e:
    print(f"Warning: Could not load model: {e}")
    model = None

# Transform for preprocessing
transform = T.Compose([
    T.Resize((48, 48)),
    T.Grayscale(num_output_channels=3),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Load face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')


def preprocess_image(image_bytes):
    """Preprocess image for model inference"""
    image = Image.open(io.BytesIO(image_bytes))
    
    # Convert to RGB if necessary
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Apply transformations
    input_tensor = transform(image).unsqueeze(0)
    
    return input_tensor, image

def predict_emotion(image_bytes):
    """Predict emotion from image using trained PyTorch model"""
    try:
        if model is None:
            return {
                'success': False,
                'error': 'Model not loaded. Please ensure best-weights.pt exists.'
            }
        
        # Preprocess image
        input_tensor, original_image = preprocess_image(image_bytes)
        input_tensor = input_tensor.to(device)
        
        # Detect faces
        img_array = np.array(original_image)
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        
        if len(faces) == 0:
            return {
                'success': False,
                'error': 'No face detected in the image. Please upload an image with a clear face.'
            }
        
        # Run inference
        with torch.no_grad():
            model.eval()
            output = model(input_tensor)
            
        # Get probabilities
        probs = torch.softmax(output, dim=1).cpu().numpy()[0]
        
        # Get predictions
        predictions = []
        for i, emotion in enumerate(emotions):
            predictions.append({
                'emotion': emotion,
                'confidence': float(probs[i])
            })
        
        # Sort by confidence
        predictions.sort(key=lambda x: x['confidence'], reverse=True)
        
        # Get first face bounding box
        x, y, w, h = faces[0]
        
        return {
            'success': True,
            'predictions': predictions,
            'dominant': predictions[0]['emotion'],
            'confidence': predictions[0]['confidence'],
            'face_detected': len(faces) > 0,
            'face_count': len(faces),
            'box': {'x': int(x), 'y': int(y), 'w': int(w), 'h': int(h)}
        }
        
    except Exception as e:
        return {
            'success': False,
            'error': str(e)
        }

@app.route('/')
def index():
    """Serve the main HTML page"""
    try:
        with open('index.html', 'r', encoding='utf-8') as f:
            html_content = f.read()
        return html_content
    except FileNotFoundError:
        return "index.html not found. Please ensure the file exists.", 404

@app.route('/predict', methods=['POST'])
def predict():
    """Endpoint for emotion prediction"""
    try:
        if 'file' not in request.files:
            return jsonify({
                'success': False,
                'error': 'No file provided'
            }), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({
                'success': False,
                'error': 'No file selected'
            }), 400
        
        # Read image bytes
        image_bytes = file.read()
        
        if len(image_bytes) == 0:
            return jsonify({
                'success': False,
                'error': 'Empty file'
            }), 400
        
        # Predict emotion
        result = predict_emotion(image_bytes)
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'device': device,
        'model_type': 'EfficientNet-B0 (PyTorch)',
        'model_loaded': model is not None,
        'emotions': emotions
    })

if __name__ == '__main__':
    print(f"Starting Facial Expression Recognition Server")
    print(f"Device: {device}")
    print(f"Model: EfficientNet-B0")
    print(f"Supported emotions: {emotions}")
    app.run(host='0.0.0.0', port=5000, debug=True)

