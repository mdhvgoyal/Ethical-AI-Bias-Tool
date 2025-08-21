# Import PyTorch and torchvision first
import torch
import torchvision.models as models

# Then import everything else
import streamlit as st
from PIL import Image

# --- Function to load the model ---
# This decorator caches the model, so it's only loaded ONCE.
@st.cache_resource
def load_model():
    """Loads and returns the pre-trained ResNet-18 model."""
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.eval()  # Set model to evaluation mode
    return model

# --- Function for prediction ---
def make_prediction(model, image):
    """Takes a model and a PIL image, and returns the top 5 predictions."""
    weights = models.ResNet18_Weights.DEFAULT
    preprocess = weights.transforms()
    categories = weights.meta["categories"]

    # Preprocess the image and add a batch dimension
    batch_t = preprocess(image).unsqueeze(0)

    # Perform inference
    with torch.no_grad():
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

# --- Main App ---

# Load the model (this will be cached)
my_model = load_model()

# Set up the Streamlit UI
st.title("Image Classifier")
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display the uploaded image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption='Uploaded Image.', use_column_width=True)
    st.write("")
    st.write("Classifying...")
    
    # Get and display the prediction
    predictions = make_prediction(my_model, image)
    
    st.subheader("Top 5 Predictions:")
    for prediction in predictions:
        st.write(prediction)