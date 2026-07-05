import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.utils import plot_model

# Set path to Desktop (change the username if needed)
desktop_path = "C:/Users/user/Desktop/"

# Load dataset
url = "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"
df = pd.read_csv(url)

# Replace zeros with median
zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
for col in zero_cols:
    df[col] = df[col].replace(0, df[col].median())

# Save processed dataset
df.to_csv(desktop_path + "processed_diabetes.csv", index=False)
print(f"Processed dataset saved as '{desktop_path}processed_diabetes.csv'")

# Features and target
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Build ANN model
model = Sequential([
    Dense(64, activation='relu', input_shape=(X_train_scaled.shape[1],)),
    Dropout(0.2),
    Dense(32, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Save model architecture diagram
plot_model(
    model,
    to_file=desktop_path + "model_architecture.png",
    show_shapes=True,
    show_layer_names=True
)
print(f"Model architecture diagram saved as '{desktop_path}model_architecture.png'")

# Early stopping
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

# Train model
history = model.fit(
    X_train_scaled, y_train,
    validation_split=0.2,
    epochs=100,
    batch_size=32,
    callbacks=[early_stop],
    verbose=1
)

# Evaluate on test set
test_loss, test_acc = model.evaluate(X_test_scaled, y_test, verbose=0)
print(f"\nTest accuracy: {test_acc:.4f}")

# Predictions
y_pred_prob = model.predict(X_test_scaled)
y_pred = (y_pred_prob > 0.5).astype("int32")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion matrix plot
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["No Diabetes", "Diabetes"],
            yticklabels=["No Diabetes", "Diabetes"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.savefig(desktop_path + "confusion_matrix.png")
plt.show()
print(f"Confusion matrix saved as '{desktop_path}confusion_matrix.png'")

# Training history plots
plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Accuracy over epochs')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Loss over epochs')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

plt.savefig(desktop_path + "training_history.png")
plt.show()
print(f"Training history saved as '{desktop_path}training_history.png'")

# Feature correlation heatmap
plt.figure(figsize=(10,8))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title('Feature Correlations')
plt.savefig(desktop_path + "feature_correlation.png")
plt.show()
print(f"Feature correlation saved as '{desktop_path}feature_correlation.png'")






def predict_diabetes(data_list):
    """
    INPUT format: [Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigree, Age]
    """

    # Convert to numpy
    data_array = np.array([data_list])

    # Scale using fitted scaler
    data_scaled = scaler.transform(data_array)

    # Predict
    prob = model.predict(data_scaled)[0][0]
    pred = 1 if prob > 0.5 else 0

    print("\n=== PREDICTION RESULT ===")
    print(f"Probability of Diabetes = {prob:.4f}")

    if pred == 1:
        print("MODEL PREDICTION: ❗ Diabetes")
    else:
        print("MODEL PREDICTION: ✅ No Diabetes")


# -------------------------------
# EXAMPLE USE
# -------------------------------
print("\n*** Example Test ***")
example = [2, 140, 70, 20, 80, 30, 0.5, 25]  # SAMPLE INPUT
predict_diabetes(example)





