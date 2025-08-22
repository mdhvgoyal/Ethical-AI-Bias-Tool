# --- Imports ---
from flask import Flask, render_template, request
from PIL import Image
import torch
import torchvision.models as models
import numpy as np
import os
from lime import lime_image
from skimage.segmentation import mark_boundaries

# --- Model Loading and Prediction Functions ---

@torch.no_grad() # This is a decorator to disable gradient calculation
def load_model():
    """Loads and returns the pre-trained ResNet-18 model in evaluation mode."""
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.eval()
    return model

@torch.no_grad()
def batch_predict(images):
    """ Accepts a batch of images from LIME and returns prediction probabilities """
    # lime gives us image as numpy arrays, so we convert them to pytorch tensors
    batch = torch.stack([preprocess(Image.fromarray(image)) for image in images], dim=0)

    # run the model
    with torch.no_grad():
        output = model(batch)

    # get the probabilities 
    probabilities = torch.nn.functional.softmax(output, dim=1)

    # return the probabilites as a numpy array, which is what LIME expects
    return probabilities.numpy()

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

# --- Define Global Variables ---
weights = models.ResNet18_Weights.DEFAULT
preprocess = weights.transforms()
categories = weights.meta["categories"]

# Define the route for the main page
@app.route('/', methods=['GET', 'POST'])
def index():
    # This is the default state (no predictions or images yet)
    context = {}

    if request.method == 'POST':
        file = request.files.get('file')

        # Check if a file was actually uploaded
        if not file or not file.filename:
            context['error'] = "No file selected. Please upload an image."
            return render_template('index.html', **context)
        
        try:
            # --- Image Processing and Prediction ---
            image = Image.open(file.stream).convert("RGB")
            
            # Get standard predictions
            batch_t = preprocess(image).unsqueeze(0)
            output = model(batch_t)
            probabilities = torch.nn.functional.softmax(output[0], dim=0)
            top5_prob, top5_indices = torch.topk(probabilities, 5)
            predictions = [f"{categories[idx]}: {prob.item()*100:.2f}%" for prob, idx in zip(top5_prob, top5_indices)]
            context['predictions'] = predictions

            # --- LIME Explanation ---
            explainer = lime_image.LimeImageExplainer()
            explanation = explainer.explain_instance(np.array(image), batch_predict, top_labels=5, hide_color=0, num_samples=150)
            
            temp, mask = explanation.get_image_and_mask(explanation.top_labels[0], positive_only=False, num_features=10, hide_rest=False)
            
            lime_img_path = os.path.join('static', 'lime_explanation.png')
            lime_img = mark_boundaries(temp / 2 + 0.5, mask)
            Image.fromarray((lime_img * 255).astype(np.uint8)).save(lime_img_path)
            context['lime_image'] = lime_img_path
        
        except Exception as e:
            context['error'] = f"An error occurred during processing: {e}"

    return render_template('index.html', **context)