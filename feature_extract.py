from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd
import joblib
from scipy import sparse

# Load cleaned dataset
df = pd.read_csv('stress_cleaned.csv')

# Assuming your text column is named 'text'
texts = df['text']

# Create TF-IDF Vectorizer
vectorizer = TfidfVectorizer(
    max_features=5000,       # use top 5000 words (you can change this)
    stop_words='english',    # remove common stopwords
    ngram_range=(1,2)        # include unigrams + bigrams for better context
)

# Fit and transform text to TF-IDF vectors
X = vectorizer.fit_transform(texts)

print("✅ TF-IDF shape:", X.shape)
print("Example feature names:", vectorizer.get_feature_names_out()[:10])


sparse.save_npz("TF-IDF_mat.npz", X)

print("The TF-IDF matrix is saved")

joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

print("Vectorizer Saved.")
