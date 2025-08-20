import torchvision.models as models
from torchvision import transforms
from PIL import Image 
import torch

# -- Step 1: Load the Model (from before) --
weights = models.ResNet18_Weights.DEFAULT
model = models.resnet18(weights=weights)
model.eval()

# -- Step 2: Define the Image Transformations --
preprocess = weights.transforms()

# -- Step 3: Load and Preprocess the Image --
img = Image.open("image.jpg")
batch_t = preprocess(img).unsqueeze(0)
print(batch_t.shape)

# -- Step 4: Perform Inference --
# Use torch.no_grad() to disable gradient calculaiton for efficency 
with torch.no_grad():
    output = model(batch_t)

# -- Step 5: Decode the output --
# Get the 1000 class labels from ImageNet
categories = weights.meta["categories"]

# Apply softmax to the output logits to get probabilities 
probabilities = torch.nn.functional.softmax(output[0], dim=0)

# Get the top 5 predicted classes and their probabilites 
top5_prob, top5_dog_id = torch.topk(probabilities, 5)

print("\n--- Top 5 Predictions ---")
for i in range(top5_prob.size(0)):
    category_name = categories[top5_dog_id[i]]
    probability = top5_prob[i].item() * 100
    print(f"{i+1}. {category_name}: {probability: .2f}%")
