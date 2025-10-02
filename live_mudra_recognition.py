import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

# ------------------------------
# Define Mudra Names
# ------------------------------
mudra_names = ['Anjali', 'Pataka', 'Tripataka', 'Ardhapataka', 'Kartari']  # replace with your mudras
num_classes = len(mudra_names)

# ------------------------------
# Build simple MLP model
# ------------------------------
model = Sequential([
    Dense(128, activation='relu', input_shape=(63,)),
    Dropout(0.2),
    Dense(64, activation='relu'),
    Dense(num_classes, activation='softmax')
])

# Load pretrained weights if you have one
try:
    model.load_weights('mudra_mlp_model.h5')
    print("✅ Model loaded successfully!")
except:
    print("⚠️ No pre-trained weights found. You can train the model first.")

# ------------------------------
# Initialize Mediapipe Hands
# ------------------------------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ------------------------------
# Start Webcam
# ------------------------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Could not open webcam")
    exit()

print("✅ Webcam opened. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Flip and convert color
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Get hand landmarks
    result = hands.process(rgb_frame)
    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            # Draw landmarks on frame
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Flatten landmarks to (63,)
            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])
            landmarks = np.array(landmarks).reshape(1, 63)

            # Predict Mudra
            pred = model.predict(landmarks, verbose=0)
            class_id = np.argmax(pred)
            confidence = pred[0][class_id]

            # Show Mudra
            cv2.putText(frame, f"{mudra_names[class_id]} ({confidence*100:.1f}%)",
                        (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Mudra Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
