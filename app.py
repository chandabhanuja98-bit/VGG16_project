from flask import Flask, request, jsonify
import tensorflow as tf
import numpy as np
from PIL import Image
import io
from flask import render_template

# Initialize Flask application
app = Flask(__name__)

# Load trained model
MODEL_PATH = "cat_dog_vgg16.keras"

print("Loading model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully!")

@app.route("/")
def index():
    return render_template("index.html")



# Prediction API
@app.route("/predict", methods=["POST"])
def predict():

    try:
        # Check whether image is uploaded
        if "image" not in request.files:
            return jsonify({
                "error": "No image uploaded. Please upload an image using the 'image' field."
            }), 400

        file = request.files["image"]

        if file.filename == "":
            return jsonify({
                "error": "No file selected."
            }), 400

        # Read uploaded image
        img = Image.open(file.stream).convert("RGB")

        # Resize image
        img = img.resize((224, 224))

        # Convert image to numpy array
        img_array = np.array(img)

        # Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)

        # Preprocess image for VGG16
        img_array = tf.keras.applications.vgg16.preprocess_input(
            img_array.astype(np.float32)
        )

        # Model prediction
        prediction = model.predict(img_array, verbose=0)[0][0]

        # Classify image
        if prediction > 0.5:
            predicted_class = "DOG"
        else:
            predicted_class = "CAT"

        # Calculate probabilities
        dog_probability = float(prediction) * 100
        cat_probability = (1 - float(prediction)) * 100

        # Return JSON response
        return jsonify({
            "success": True,
            "prediction": predicted_class,
            "dog_probability": round(dog_probability, 2),
            "cat_probability": round(cat_probability, 2)
        })

    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


# Run Flask server
if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
