
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt

from src.model import CNN

classes = [
    "Airplane", "Automobile", "Bird", "Cat", "Deer",
    "Dog", "Frog", "Horse", "Ship", "Truck"
]

# Image transformations
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.5)
    )
])

# Load test dataset
test_data = torchvision.datasets.CIFAR10(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

test_loader = DataLoader(
    test_data,
    batch_size=64,
    shuffle=False
)

# Load model
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = CNN().to(device)

model.load_state_dict(
    torch.load(
        "models/image_classifier.pth",
        map_location=device
    )
)

model.eval()

# Evaluate model
actual = []
predicted = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)
        predictions = torch.argmax(outputs, dim=1)

        actual.extend(labels.numpy())
        predicted.extend(predictions.cpu().numpy())

# Calculate accuracy
correct = sum(
    a == p for a, p in zip(actual, predicted)
)

accuracy = correct / len(actual)

print("Test Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:\n")

print(
    classification_report(
        actual,
        predicted,
        target_names=classes,
        zero_division=0
    )
)

# Plot classification performance
class_accuracy = []

for i in range(10):

    total = actual.count(i)

    correct_class = sum(
        1 for a, p in zip(actual, predicted)
        if a == i and p == i
    )

    class_accuracy.append(
        correct_class / total
    )

plt.figure(figsize=(10, 5))

plt.bar(classes, class_accuracy)

plt.xlabel("Image Classes")
plt.ylabel("Accuracy")

plt.title("Image Classification Performance")

plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("classification_performance.png")
plt.show()
