import joblib

model = joblib.load("models/spam_detector.pkl")

while True:
    message = input("\nEnter message: ")

    if message.lower() == "quit":
        break

    prediction = model.predict([message])[0]

    print("Prediction:", prediction)