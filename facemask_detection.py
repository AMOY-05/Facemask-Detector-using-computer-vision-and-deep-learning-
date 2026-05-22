import os
import numpy as np
import cv2

data = []
labels = []

path = "dataset"

for category in ["with_mask", "without_mask"]:
    folder = os.path.join(path, category)
    label = 0 if category == "with_mask" else 1
    
    for img in os.listdir(folder):
        img_path = os.path.join(folder, img)
        image = cv2.imread(img_path)
        image = cv2.resize(image, (100, 100))
        
        data.append(image)
        labels.append(label)

data = np.array(data) / 255.0
labels = np.array(labels)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense

model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(100,100,3)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(128, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

#Training Model
model.fit(X_train, y_train, epochs=5, validation_data=(X_test, y_test))

#Save Model
model.save("mask_model.h5")

import cv2
import numpy as np
from tensorflow.keras.models import load_model
from collections import deque

model = load_model("mask_model.h5")

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

cap = cv2.VideoCapture(0)

# Buffer for smoothing predictions
prediction_buffer = deque(maxlen=10)

# Default label
last_label = "No Mask"
last_color = (0, 0, 255)

def enhance_image(frame):
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    l = clahe.apply(l)

    enhanced = cv2.merge((l, a, b))
    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
    enhanced = cv2.GaussianBlur(enhanced, (3,3), 0)

    return enhanced

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = enhance_image(frame)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.2, 5)

    for (x, y, w, h) in faces:
        #face = frame[y:y+h, x:x+w]

        # Focus on LOWER HALF of face (mask area)
        lower_face = frame[y + h//2 : y + h, x : x + w]
        
        face_resized = cv2.resize(lower_face, (100, 100))
        face_normalized = face_resized / 255.0
        face_reshaped = np.reshape(face_normalized, (1, 100, 100, 3))

        face_resized = cv2.resize(face, (100, 100))
        face_normalized = face_resized / 255.0
        face_reshaped = np.reshape(face_normalized, (1, 100, 100, 3))

        prediction = model.predict(face_reshaped, verbose=0)[0][0]

        prediction_buffer.append(prediction)
        avg_pred = np.mean(prediction_buffer)

        # STRONG DECISION ONLY (NO YELLOW ZONE DISPLAY)
        if avg_pred < 0.4:
            last_label = "Mask Detected"
            last_color = (0, 255, 0)

        elif avg_pred > 0.6:
            last_label = "No Mask"
            last_color = (0, 0, 255)

        # If between 0.4–0.6 → DO NOTHING (keep last stable state)

        # Draw rectangle
        cv2.rectangle(frame, (x, y), (x+w, y+h), last_color, 2)

        # Put label
        cv2.putText(frame, last_label, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, last_color, 2)

    cv2.imshow("Stable Mask Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
