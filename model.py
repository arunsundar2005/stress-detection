from sklearn.model_selection import train_test_split
from sklearn.svm import SVC, LinearSVC
from sklearn.metrics import classification_report, accuracy_score
import joblib
from scipy import sparse
import pandas as pd

# Load your TF-IDF and labels
X = sparse.load_npz("TF-IDF_mat.npz")
df = pd.read_csv('stress_cleaned.csv')
y = df['label']   

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize the model
kernal = "Linear"
# svm_model = SVC(kernel='rbf', C=10, gamma=0.1, class_weight='balanced')

svm_model = LinearSVC()

# Train it 🚀
svm_model.fit(X_train, y_train)

# Predict
y_pred = svm_model.predict(X_test)

# Evaluate
print("✅ Accuracy:", accuracy_score(y_test, y_pred))
print(f"\n📊 Classification Report for kernal {kernal} :\n", classification_report(y_test, y_pred))

# Save the model for later
joblib.dump(svm_model, f"stress_svm_model_{kernal}.pkl")
