
import torch

from src.model import CNN
from src.preprocess import preprocess_image

classes = [
    "Airplane", "Automobile", "Bird", "Cat", "Deer",
    "Dog", "Frog", "Horse", "Ship", "Truck"
]

# Select device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Load trained model
model = CNN().to(device)

model.load_state_dict(
    torch.load(
        "models/image_classifier.pth",
        map_location=device
    )
)

model.eval()

# Get image path
image_path = input("Enter image path: ")

# Preprocess image
image = preprocess_image(image_path).to(device)

# Predict image class
with torch.no_grad():

    output = model(image)

    probabilities = torch.softmax(output, dim=1)

    confidence, prediction = torch.max(
        probabilities,
        dim=1
    )

print("\nImage Classification Result")

print(
    "Predicted Class:",
    classes[prediction.item()]
)

print(
    "Prediction Score:",
    round(confidence.item() * 100, 2),
    "%"
)
