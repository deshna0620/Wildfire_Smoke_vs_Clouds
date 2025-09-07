import os
import numpy as np
import cv2
from flask import Flask, render_template, request, redirect, url_for
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array, load_img
from werkzeug.utils import secure_filename
from gradcam import get_gradcam, overlay_gradcam

# Flask app setup
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['HEATMAP_FOLDER'] = 'static/heatmaps'

# Ensure folders exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['HEATMAP_FOLDER'], exist_ok=True)

# Load trained model
MODEL_PATH = "models/wildfire_cnn_best.h5"
model = load_model(MODEL_PATH)

# Class names (adjust if different)
CLASS_NAMES = ["fog_non_smoke", "fog_smoke", "non_smoke", "smoke"]


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        if "file" not in request.files:
            return redirect(request.url)

        file = request.files["file"]
        if file.filename == "":
            return redirect(request.url)

        if file:
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            # Preprocess image
            img = load_img(filepath, target_size=(128, 128))
            img_array = img_to_array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            # Prediction
            preds = model.predict(img_array)[0]
            predicted_class = CLASS_NAMES[np.argmax(preds)]

            # Grad-CAM
            original_img = cv2.imread(filepath)
            original_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
            original_img_resized = cv2.resize(original_img, (128, 128))

            heatmap = get_gradcam(model, img_array, layer_name="conv2d_2")
            gradcam_overlay = overlay_gradcam(heatmap, original_img_resized)

            heatmap_filename = f"heatmap_{filename}"
            heatmap_path = os.path.join(app.config['HEATMAP_FOLDER'], heatmap_filename)
            cv2.imwrite(heatmap_path, cv2.cvtColor(gradcam_overlay, cv2.COLOR_RGB2BGR))

            return render_template(
                "index.html",
                uploaded=url_for("static", filename=f"uploads/{filename}"),
                heatmap=url_for("static", filename=f"heatmaps/{heatmap_filename}"),
                predicted_class=predicted_class,
            )

    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True)