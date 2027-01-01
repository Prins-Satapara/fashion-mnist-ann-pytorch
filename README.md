
# Fashion MNIST Classification using PyTorch

A simple Artificial Neural Network (ANN) built using PyTorch to classify clothing images from the Fashion MNIST dataset into 10 different categories.

This project focuses on understanding the fundamentals of deep learning, building an ANN from scratch, implementing a training and validation pipeline, and evaluating model performance.

## Project Overview

Fashion MNIST is a dataset consisting of grayscale images of clothing items. Each image has a resolution of 28 × 28 pixels and belongs to one of 10 classes.

The objective of this project is to build and train a fully connected neural network that can correctly classify these images.

### Dataset Information

| Property | Description |
|---|---|
| Dataset | Fashion MNIST |
| Training Images | 60,000 |
| Test Images | 10,000 |
| Image Dimensions | 28 × 28 |
| Image Channels | 1 (Grayscale) |
| Number of Classes | 10 |
| Training Split | 80% |
| Validation Split | 20% |

### Fashion MNIST Classes

1. T-shirt/top
2. Trouser
3. Pullover
4. Dress
5. Coat
6. Sandal
7. Shirt
8. Sneaker
9. Bag
10. Ankle boot

## Model Architecture

A fully connected Artificial Neural Network is implemented using PyTorch.

### Architecture

```text
Input Layer (784 Features)
          |
          v
Fully Connected Layer (128 Neurons)
          |
          v
        ReLU
          |
          v
Fully Connected Layer (64 Neurons)
          |
          v
        ReLU
          |
          v
Output Layer (10 Neurons)
          |
          v
     Class Prediction
```

### Training Configuration

| Hyperparameter | Value |
|---|---|
| Optimizer | Adam |
| Loss Function | CrossEntropyLoss |
| Learning Rate | 0.001 |
| Batch Size | 64 |
| Epochs | 20 |
| Validation Split | 20% |

## Project Structure

```text
fashion-mnist-ann/
│
├── data/
│
├── models/
│
├── notebooks/
│   └── 01_eda.ipynb
│
├── results/
│   ├── loss_curve.png
│   ├── accuracy_curve.png
│   └── confusion_matrix.png
│
├── src/
│   ├── __init__.py
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── utils/
│   ├── __init__.py
│   └── config.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Prins-Satapara/fashion-mnist-ann-pytorch
cd fashion-mnist-ann
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

Windows:

```bash
venv\Scripts\activate
```

Linux / macOS:

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## Usage

### 1. Exploratory Data Analysis

Open the notebook:

```bash
jupyter notebook notebooks/01_eda.ipynb
```

### 2. Train the Model

Run the training pipeline:

```bash
python -m src.train
```

The training pipeline:
- Loads the Fashion MNIST dataset.
- Preprocesses and normalizes images.
- Creates training and validation datasets.
- Trains the ANN model.
- Calculates training and validation loss and accuracy.
- Saves training visualizations.
- Saves the trained model weights.

### 3. Evaluate the Model

Run:

```bash
python -m src.evaluate
```

The evaluation pipeline calculates:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

### 4. Make Predictions

Use the prediction function in `src/predict.py`:

```python
from src.predict import predict_image

prediction = predict_image("path/to/image.png")

print("Predicted Class:", prediction)
```

Input images should resemble the Fashion MNIST image format: grayscale, 28 × 28 pixels, with a similar visual presentation.

## Results and Visualizations

The following visualizations are generated during training and evaluation:

### Training and Validation Loss

Shows how the training and validation losses change across epochs.

![Loss Curve](results/loss_curve.png)

### Validation Accuracy

Shows the model's validation accuracy across epochs.

![Accuracy Curve](results/accuracy_curve.png)

### Confusion Matrix

Shows correct predictions and misclassifications across all 10 clothing categories.

![Confusion Matrix](results/confusion_matrix.png)

## Technologies Used

- Python
- PyTorch
- TorchVision
- TorchMetrics
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Jupyter Notebook

## Learning Outcomes

Through this project, I practised:

- Understanding ANN architecture and forward propagation.
- Implementing a neural network using `torch.nn.Module`.
- Working with PyTorch datasets and DataLoaders.
- Splitting data into training, validation and testing sets.
- Implementing training and validation loops.
- Using optimizers and loss functions.
- Saving and loading trained model weights.
- Evaluating multiclass classification models.
- Visualizing training performance.
- Building a modular and reusable PyTorch project.

## Future Improvements

- Experiment with different ANN architectures.
- Implement dropout and batch normalization.
- Compare ANN performance with CNN architectures.
- Improve prediction functionality.

## Acknowledgements

Dataset: [Fashion MNIST - Zalando Research](https://github.com/zalandoresearch/fashion-mnist)

Framework: [PyTorch](https://pytorch.org/)

---

**Built as a hands-on learning project to practise deep learning fundamentals using PyTorch.**
