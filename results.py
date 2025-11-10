import joblib
import pandas as pd
from scipy import sparse
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

# -----------------------------
# 🔹 Load saved model & data
# -----------------------------
model = joblib.load("stress_svm_model_linear.pkl")        # Trained SVM model
X = sparse.load_npz("TF-IDF_mat.npz")                     # TF-IDF feature matrix
df = pd.read_csv("stress_cleaned.csv")
y = df['label']                                           # True labels

# -----------------------------
# 🔹 Split data same as training
# -----------------------------
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# 🔹 Predict & compute metrics
# -----------------------------
y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, average='binary')
rec = recall_score(y_test, y_pred, average='binary')
f1 = f1_score(y_test, y_pred, average='binary')

print("✅ Model Evaluation Results")
print("-" * 40)
print(f"Accuracy  : {acc:.4f}")
print(f"Precision : {prec:.4f}")
print(f"Recall    : {rec:.4f}")
print(f"F1 Score  : {f1:.4f}")
print("\n📊 Detailed Classification Report:\n")
print(classification_report(y_test, y_pred, digits=4))
print("\n🔹 Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
