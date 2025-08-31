from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load model & vectorizer
with open("model.pkl", "rb") as f:
    model = pickle.load(f)
with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

@app.route("/", methods=["GET", "POST"])
def home():
    sentiment = None
    if request.method == "POST":
        message = request.form["message"]
        message_vec = vectorizer.transform([message])
        prediction = model.predict(message_vec)[0]
        sentiment = prediction
    return render_template("index.html", sentiment=sentiment)

if __name__ == "__main__":
    app.run(debug=True)
