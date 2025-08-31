import streamlit as st
import pickle

# Load model & vectorizer
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

st.title("📱 Sentiment Chatbot")
st.write("Type your message and I'll predict the sentiment!")

user_input = st.text_input("Enter a message:")

if st.button("Predict"):
    if user_input.strip():
        vector = vectorizer.transform([user_input])
        prediction = model.predict(vector)[0]
        st.success(f"Prediction: **{prediction}**")
    else:
        st.warning("Please type something!")
