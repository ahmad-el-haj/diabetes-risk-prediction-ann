# Diabetes Prediction Using Artificial Neural Networks (ANN)

## Project Overview

This project develops a Deep Learning model capable of predicting diabetes risk using patient medical measurements from the well-known Pima Indians Diabetes Dataset.

The objective is to demonstrate the complete machine learning workflow, including data preprocessing, feature scaling, neural network development, model training, performance evaluation, and prediction generation.

The project showcases how Artificial Neural Networks (ANNs) can identify complex nonlinear relationships within healthcare data to support early disease detection and decision-making.

---

## Business Problem

Diabetes is one of the most common chronic diseases worldwide.

Early detection can significantly improve treatment outcomes and reduce long-term health complications.

This project aims to answer the following question:

**Can patient medical measurements be used to accurately predict diabetes risk using a neural network model?**

---

## Dataset

**Dataset:** Pima Indians Diabetes Dataset

The dataset contains medical information collected from female patients, including:

- Pregnancies
- Glucose Level
- Blood Pressure
- Skin Thickness
- Insulin Level
- Body Mass Index (BMI)
- Diabetes Pedigree Function
- Age

### Dataset Statistics

- Total Records: 768
- Features: 8
- Target Variable: Outcome
  - 0 = No Diabetes
  - 1 = Diabetes

---

## Technology Stack

### Programming & Data Processing

- Python
- NumPy
- Pandas

### Machine Learning & Deep Learning

- TensorFlow
- Keras
- Scikit-Learn

### Data Visualization

- Matplotlib
- Seaborn

### Development Environment

- Spyder IDE
- Anaconda

---

## Data Preparation

Before model training, several preprocessing steps were performed:

### Data Cleaning

Certain medical measurements contained invalid zero values.

The following columns were cleaned:

- Glucose
- BloodPressure
- SkinThickness
- Insulin
- BMI

Invalid zeros were replaced using the median value of each feature.

### Feature Scaling

All numerical features were normalized using:

- MinMaxScaler

This ensured consistent feature ranges and improved ANN convergence during training.

### Train-Test Split

The dataset was divided into:

- Training Set: 80%
- Testing Set: 20%

---

## Artificial Neural Network Architecture

The neural network was implemented using TensorFlow/Keras.

### Model Structure

Input Layer

- 8 Input Features

Hidden Layer 1

- 64 Neurons
- ReLU Activation

Regularization

- Dropout (0.20)

Hidden Layer 2

- 32 Neurons
- ReLU Activation

Output Layer

- 1 Neuron
- Sigmoid Activation

### Loss Function

- Binary Crossentropy

### Optimizer

- Adam Optimizer

---

## Model Training

The network was trained using:

| Parameter | Value |
|------------|---------|
| Epochs | Up to 100 |
| Batch Size | 32 |
| Validation Split | 20% |
| Early Stopping | Enabled |
| Patience | 10 Epochs |

### Overfitting Prevention

EarlyStopping was implemented to:

- Monitor validation loss
- Restore the best weights automatically
- Prevent unnecessary training

---

## Model Evaluation

Several evaluation metrics were used to assess model performance.

### Metrics

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

### Final Performance

- Test Accuracy: Approximately 75%

### Key Findings

- The model successfully learned meaningful patterns from the medical features.
- Glucose was the strongest predictor of diabetes.
- EarlyStopping helped reduce overfitting.
- The ANN generalized reasonably well despite the limited dataset size.

---

## Visual Analytics

Several visualizations were generated during the project:

### Model Architecture

Visual representation of the ANN structure:

- Input Layer
- Hidden Layers
- Output Layer

### Confusion Matrix

Displays classification performance across both classes.

### Training History

Shows:

- Training Accuracy
- Validation Accuracy
- Training Loss
- Validation Loss

### Feature Correlation Analysis

A heatmap was generated to identify relationships among medical variables and diabetes outcomes.

---

## Prediction Engine

A custom prediction function was developed to classify new patient records.

### Example Input

```python
[2, 140, 70, 20, 80, 30, 0.5, 25]
```

### Output

```text
Probability of Diabetes = 0.82
Prediction: Diabetes
```

The model returns both:

- Probability Score
- Final Classification

---

## Project Outputs

Generated artifacts include:

- Processed Dataset
- ANN Architecture Diagram
- Confusion Matrix Visualization
- Training History Charts
- Feature Correlation Heatmap
- Trained Neural Network Model

---

## Project Structure

```text
Diabetes-Prediction-Using-ANN/
│
├── data/
│   └── processed_diabetes.csv
│
├── notebooks/
│   └── diabetes_ann_training.py
│
├── models/
│   └── trained_ann_model.keras
│
├── visualizations/
│   ├── model_architecture.png
│   ├── confusion_matrix.png
│   ├── training_history.png
│   └── feature_correlation.png
│
├── report/
│   └── diabetes_prediction_report.pdf
│
├── presentation/
│   └── diabetes_prediction_presentation.pptx
│
└── README.md
```

---

## Skills Demonstrated

### Machine Learning

- Binary Classification
- Neural Networks
- Model Evaluation
- Performance Analysis

### Deep Learning

- TensorFlow
- Keras
- ANN Architecture Design
- EarlyStopping

### Data Science

- Data Cleaning
- Feature Engineering
- Feature Scaling
- Exploratory Data Analysis

### Data Visualization

- Confusion Matrix Analysis
- Correlation Heatmaps
- Training Curve Visualization

### Python Development

- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-Learn

---

## Future Improvements

Potential enhancements include:

- Hyperparameter Optimization
- SMOTE for Class Balancing
- Deeper Neural Network Architectures
- L2 Regularization
- Cross-Validation
- Model Deployment using FastAPI
- Cloud-Based Inference APIs

---

## A

**Ahmad Al Haj**

Artificial Intelligence Project

