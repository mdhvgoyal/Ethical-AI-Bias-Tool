# --- Imports ---
from flask import Flask, render_template, request
from PIL import Image
import torch
import torchvision.models as models

# --- Model Loading and Prediction Functions ---

@torch.no_grad() # This is a decorator to disable gradient calculation
def load_model():
    """Loads and returns the pre-trained ResNet-18 model in evaluation mode."""
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.eval()
    return model

@torch.no_grad() # We don't need gradients for inference
def make_prediction(model, image):
    """Takes a model and a PIL image, and returns the top 5 predictions."""
    weights = models.ResNet18_Weights.DEFAULT
    preprocess = weights.transforms()
    categories = weights.meta["categories"]
    
    # Preprocess the image and add a batch dimension
    batch_t = preprocess(image).unsqueeze(0)

    # Perform inference
    output = model(batch_t)
    
    # Get probabilities and top 5 predictions
    probabilities = torch.nn.functional.softmax(output[0], dim=0)
    top5_prob, top5_indices = torch.topk(probabilities, 5)
    
    # Format the results
    results = []
    for i in range(top5_prob.size(0)):
        category_name = categories[top5_indices[i]]
        probability = top5_prob[i].item() * 100
        results.append(f"{category_name}: {probability:.2f}%")
    
    return results

# --- Flask App ---

# Create an instance of the Flask class
app = Flask(__name__)

# Load the model once when the app starts
model = load_model()

# Define the route for the main page
@app.route('/', methods=['GET', 'POST'])
def index():
    """Handles both displaying the page (GET) and processing the form (POST)."""
    if request.method == 'POST':
        # Check if a file was submitted
        if 'file' not in request.files:
            return "No file part"
        file = request.files['file']
        if file.filename == '':
            return "No selected file"
        
        if file:
            # Open the image, make a prediction, and pass the results to the template
            image = Image.open(file.stream).convert("RGB")
            predictions = make_prediction(model, image)
            return render_template('index.html', predictions=predictions)
    
    # For a GET request, just display the page
    return render_template('index.html')