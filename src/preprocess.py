
import cv2
import numpy as np
import torch

def preprocess_image(image_path):

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Image could not be loaded")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (32, 32))

    image = image.astype(np.float32) / 255.0
    image = (image - 0.5) / 0.5

    image = np.transpose(image, (2, 0, 1))

    image = torch.tensor(image, dtype=torch.float32)
    image = image.unsqueeze(0)

    return image
