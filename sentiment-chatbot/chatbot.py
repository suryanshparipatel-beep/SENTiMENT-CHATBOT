import joblib

# Load saved model and vectorizer
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

print("🤖 Sentiment Chatbot Ready! Type 'exit' to quit.")

while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        print("👋 Goodbye!")
        break
    
    # Convert input into vector
    user_vector = vectorizer.transform([user_input])
    prediction = model.predict(user_vector)[0]

    # Smarter responses
    if prediction == "positive":
        print("Bot: That’s awesome! Keep it up 😃")
    elif prediction == "negative":
        print("Bot: I’m sorry to hear that. Things will get better 💙")
    else:
        print("Bot: Okay, I understand 👍")
