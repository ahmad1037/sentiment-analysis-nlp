from src.predict import load_model

model = load_model("classic")

texts = [
    "The company reported record profits and raised guidance.",
    "The firm missed earnings and slashed its dividend."
]

predictions = model.predict(texts)

for text, prediction in zip(texts, predictions):
    print(text)
    print(prediction)
    print(model.classes_)