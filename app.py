
import os
import numpy as np
from flask import Flask, render_template, request, jsonify, url_for
from werkzeug.utils import secure_filename
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

app = Flask(__name__)

UPLOAD_FOLDER = os.path.join("static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load model
model = load_model("brinjal_model.h5")

# Classes (your dataset)
classes = [
    "Healthy leaf",
    "Insect Pest Disease",
    "Leaf Spot Disease",
    "Mosaic Virus Disease",
    "Small Leaf Disease",
    "White Mold Disease",
    "Wilt Disease"
]

# Fertilizer suggestions
fertilizer_dict = {
    "Healthy leaf": "No fertilizer needed. Plant is healthy.",
    "Insect Pest Disease": "Use neem oil spray or organic pesticide.",
    "Leaf Spot Disease": "Use fungicide spray like Mancozeb.",
    "Mosaic Virus Disease": "Remove infected plants and control insects.",
    "Small Leaf Disease": "Apply Zinc Sulphate fertilizer.",
    "White Mold Disease": "Use proper fungicide and reduce moisture.",
    "Wilt Disease": "Use Trichoderma or soil treatment."
}

# Prediction function
def predict_image(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img = image.img_to_array(img)
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)
    index = np.argmax(prediction)

    disease = classes[index]
    confidence = float(np.max(prediction)) * 100

    return disease, confidence


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['file']
    filename = secure_filename(file.filename)

    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)

    disease, confidence = predict_image(filepath)
    fertilizer = fertilizer_dict[disease]
    image_url = url_for('static', filename=f'uploads/{filename}')

    return jsonify({
        "disease": disease,
        "confidence": round(confidence, 2),
        "fertilizer": fertilizer,
        "image_url": image_url
    })


if __name__ == "__main__":
    app.run(debug=True) 