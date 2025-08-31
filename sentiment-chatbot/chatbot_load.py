import pickle

# Load saved model & vectorizer
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

print("🤖 Chatbot loaded! Type 'exit' to quit.\n")

while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        print("Chatbot: Goodbye 👋")
        break

    user_vec = vectorizer.transform([user_input])
    prediction = model.predict(user_vec)[0]

    if prediction == "positive":
        print("Chatbot: That's great! Keep it up 🌟")
    elif prediction == "negative":
        print("Chatbot: I'm sorry to hear that. Stay strong 💪")
    else:
        print("Chatbot: Okay, noted 🙂")
