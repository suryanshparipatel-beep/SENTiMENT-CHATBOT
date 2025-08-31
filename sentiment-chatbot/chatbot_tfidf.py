import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# 1. Load dataset
df = pd.read_csv("data/data.csv")

# 2. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['label'], test_size=0.2, random_state=42
)

# 3. Convert text to numbers using TF-IDF
vectorizer = TfidfVectorizer()
X_train_vectors = vectorizer.fit_transform(X_train)
X_test_vectors = vectorizer.transform(X_test)

# 4. Train model
model = MultinomialNB()
model.fit(X_train_vectors, y_train)

# 5. Check accuracy
y_pred = model.predict(X_test_vectors)
accuracy = accuracy_score(y_test, y_pred)
print("✅ Model trained with TF-IDF")
print("Accuracy:", accuracy)

# 6. Interactive chatbot
print("\n🤖 Chatbot is ready with TF-IDF! Type 'exit' to quit.\n")
while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        print("Chatbot: Goodbye 👋")
        break

    user_vec = vectorizer.transform([user_input])
    prediction = model.predict(user_vec)[0]

    if prediction == "positive":
        print("Chatbot: That's awesome! Keep smiling 😊")
    elif prediction == "negative":
        print("Chatbot: Oh no! Don’t worry, things will get better 🌈")
    else:
        print("Chatbot: Okay, got it 👍")
