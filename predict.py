"""import tensorflow as tf
import numpy as np
import cv2

# Load trained model
model = tf.keras.models.load_model("D:/traffic_sign_model.keras")

IMG_SIZE = 224

# Class index → Traffic sign name
CLASS_NAMES = [
    "Speed Limit 20 km/h",
    "Speed Limit 30 km/h",
    "Speed Limit 50 km/h",
    "Speed Limit 60 km/h",
    "Speed Limit 70 km/h",
    "Speed Limit 80 km/h",
    "End of Speed Limit 80 km/h",
    "Speed Limit 100 km/h",
    "Speed Limit 120 km/h",
    "No Passing",
    "No Passing for Vehicles over 3.5 tons",
    "Right of Way at Intersection",
    "Priority Road",
    "Yield",
    "Stop",
    "No Vehicles",
    "Vehicles over 3.5 tons Prohibited",
    "No Entry",
    "General Caution",
    "Dangerous Curve Left",
    "Dangerous Curve Right",
    "Double Curve",
    "Bumpy Road",
    "Slippery Road",
    "Road Narrows on the Right",
    "Road Work",
    "Traffic Signals",
    "Pedestrians",
    "Children Crossing",
    "Bicycles Crossing",
    "Beware of Ice/Snow",
    "Wild Animals Crossing",
    "End of All Speed and Passing Limits",
    "Turn Right Ahead",
    "Turn Left Ahead",
    "Ahead Only",
    "Go Straight or Right",
    "Go Straight or Left",
    "Keep Right",
    "Keep Left",
    "Roundabout Mandatory",
    "End of No Passing",
    "End of No Passing for Vehicles over 3.5 tons"
]

# ---------- IMAGE PREDICTION ----------
def predict_image(image_path):
    img = cv2.imread(image_path)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)
    class_index = np.argmax(prediction)
    confidence = np.max(prediction)

    sign_name = CLASS_NAMES[class_index]

    print("Predicted Traffic Sign :", sign_name)
    print("Confidence             :", round(confidence, 2))

    return sign_name, confidence


# ---------- WEBCAM PREDICTION ----------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("❌ Camera not accessible")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)
    class_index = np.argmax(prediction)
    confidence = np.max(prediction)

    sign_name = CLASS_NAMES[class_index]

    cv2.putText(
        frame,
        f"{sign_name} ({confidence:.2f})",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.imshow("Traffic Sign Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()"""