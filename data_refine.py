import pandas as pd
import re

# Load your CSV file
df = pd.read_csv('stress.csv')

# Show all column names to see what’s inside
print("Columns before cleaning:\n", df.columns.tolist())

# Keep only text and label columns (adjust if your column names differ)
keep_cols = ['text', 'label']  # or ['posts', 'label'] depending on your file
df = df[keep_cols]

# Drop rows with missing text or labels
df = df.dropna(subset=['text', 'label']).reset_index(drop=True)

# 🧹 Text Cleaning Function
def clean_text(text):
    text = str(text).lower()                            # lowercase everything
    text = re.sub(r'http\S+', '', text)                 # remove URLs
    text = re.sub(r'@\w+', '', text)                    # remove @mentions
    text = re.sub(r'[^a-z\s]', '', text)                # keep only letters & spaces
    text = re.sub(r'\s+', ' ', text).strip()            # remove extra spaces
    return text

# Apply cleaning to the text column
df['text'] = df['text'].apply(clean_text)

# Save the cleaned CSV
df.to_csv('stress_cleaned.csv', index=False)

print("✅ Cleaning done. Saved as 'stress_cleaned.csv'")
print("Columns after cleaning:", df.columns.tolist())
print("Total rows:", len(df))
print("\nSample cleaned text:\n", df['text'].head(5))
