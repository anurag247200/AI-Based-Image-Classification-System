
# AI-Based Image Classification System

## Project Overview

An image classification system developed using deep learning and Convolutional Neural Networks (CNN). The system identifies and classifies images into different categories using a trained PyTorch model.

## Features

- Image preprocessing using OpenCV and NumPy.
- CNN-based image classification.
- Model training using PyTorch.
- Image prediction across 10 categories.
- Model evaluation using test data.
- Classification performance visualization using Matplotlib.

## Dataset

This project uses the CIFAR-10 dataset.

CIFAR-10 contains 60,000 colour images divided into 10 categories:

1. Airplane
2. Automobile
3. Bird
4. Cat
5. Deer
6. Dog
7. Frog
8. Horse
9. Ship
10. Truck

The dataset is automatically downloaded during training.

## Technologies Used

- Python
- PyTorch
- NumPy
- OpenCV
- Matplotlib
- Scikit-learn

## Project Structure

```text
AI-Based-Image-Classification-System/
│
├── data/
├── models/
├── src/
│   ├── __init__.py
│   ├── model.py
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/AI-Based-Image-Classification-System.git
```

Navigate to the project directory:

```bash
cd AI-Based-Image-Classification-System
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## How to Run

### 1. Train the model

```bash
python -m src.train
```

### 2. Evaluate the model

```bash
python -m src.evaluate
```

### 3. Predict an image

```bash
python -m src.predict
```

Enter the image file path when prompted.

## Model Architecture

The project uses a Convolutional Neural Network (CNN) consisting of:

- Convolutional layers
- ReLU activation
- Max pooling
- Fully connected layers
- Softmax-based prediction scores

## Future Improvements

- Develop a graphical user interface.
- Support custom image datasets.
- Implement advanced CNN architectures.
- Improve classification accuracy.
- Add real-time camera-based image classification.

## Author

Anurag Kumar Singh
