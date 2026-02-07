import os
import numpy as np
import cv2
from flask import Flask, render_template, request, redirect, url_for
from tensorflow.keras.models import load_model
from werkzeug.utils import secure_filename
from label_map import load_label_map


app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER


model = load_model('traffic_sign_model.h5')
label_map = load_label_map() 


def predict_sign(image_path):
    img = cv2.imread(image_path)

    # Check if image loaded correctly
    if img is None:
        return "No image found"

    try:
        img = cv2.resize(img, (32, 32))
        img = img / 255.0
        img = np.expand_dims(img, axis=0)

        pred = model.predict(img)
        class_idx = np.argmax(pred)
        detected_sign = label_map.get(class_idx, "Unknown")

        return detected_sign

    except Exception as e:
        print("Prediction error:", e)
        return "No image found"


@app.route('/', methods=['GET', 'POST'])
def index():
    detected_sign = None
    uploaded_file_url = None

    if request.method == 'POST':
        if 'file' not in request.files:
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            return redirect(request.url)

        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)
        uploaded_file_url = url_for('static', filename='uploads/' + filename)

        detected_sign = predict_sign(file_path)

    return render_template('index.html', detected_sign=detected_sign, uploaded_file_url=uploaded_file_url)


if __name__ == "__main__":
    app.run(debug=True)
