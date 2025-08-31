import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("data/data.csv")

# 🚀 FIX: remove any empty rows (NaN values)
df = df.dropna()

# Split into features (X) and labels (y)
X = df["text"]
y = df["label"]

# Convert text into vectors
vectorizer = TfidfVectorizer()
X_vectors = vectorizer.fit_transform(X)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X_vectors, y, test_size=0.2, random_state=42)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Test accuracy
y_pred = model.predict(X_test)
print("✅ Model trained with TF-IDF")
print("Accuracy:", accuracy_score(y_test, y_pred))
