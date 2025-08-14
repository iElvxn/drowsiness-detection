import cv2
import numpy as np
import time
from tensorflow.keras.models import load_model

model = load_model('./models/95.h5')
#model = load_model('mobilenet_drowsiness_final.h5')

class_names = ['drowsy', 'alert']

EYE_CLOSED_THRESHOLD = 0.8  # Confidence threshold to consider eye as closed
DROWSY_TIME_THRESHOLD = 1.0  # Seconds of closed eyes to trigger drowsiness alert
alert_start_time = None
is_drowsy = False

# Initialize face and eye cascade classifiers
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open webcam")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break
        
    faces = face_cascade.detectMultiScale(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 1.3, 5)
    
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

        # Look for eyes within face region
        face_roi_gray = cv2.cvtColor(frame[y:y+h, x:x+w], cv2.COLOR_BGR2GRAY)
        face_roi_color = frame[y:y+h, x:x+w]
        
        eyes = eye_cascade.detectMultiScale(face_roi_gray, 1.1, 5)
        eyes = sorted(eyes, key=lambda e: e[0])
        eye_predictions = []
        
        for i, (ex, ey, ew, eh) in enumerate(eyes):
            cv2.rectangle(face_roi_color, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 2)
            eye_img = face_roi_color[ey:ey+eh, ex:ex+ew]
            
            if eye_img.size > 0:
                eye_img_rgb = cv2.cvtColor(eye_img, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB
                eye_resized = cv2.resize(eye_img_rgb, (224, 224))  # Resize to 224x224
                eye_normalized = eye_resized / 255.0  # Normalize
                eye_input = np.expand_dims(eye_normalized, axis=-1)  # Add channel dimension
                eye_input = np.expand_dims(eye_input, axis=0)  # Add batch dimension
                
                # Make prediction
                prediction = model.predict(eye_input, verbose=0)
                predicted_class = np.argmax(prediction[0])
                confidence = np.max(prediction[0])
                
                # Store prediction
                eye_predictions.append((predicted_class, confidence))
                
                # Display eye image in a separate window    
                eye_display = cv2.cvtColor(eye_resized, cv2.COLOR_BGR2RGB)
                cv2.imshow('Detected Eye', eye_display)
        
        # Check for drowsiness based on eye closure
        current_time = time.time()
        both_eyes_closed = (len(eye_predictions) >= 2 and 
                          eye_predictions[0][0] == 0 and  # Left eye closed
                          eye_predictions[1][0] == 0 and  # Right eye closed
                          eye_predictions[0][1] > EYE_CLOSED_THRESHOLD and 
                          eye_predictions[1][1] > EYE_CLOSED_THRESHOLD)
        
        if both_eyes_closed:
            if alert_start_time is None:
                alert_start_time = current_time
            else:
                closed_duration = current_time - alert_start_time
                if closed_duration >= DROWSY_TIME_THRESHOLD and not is_drowsy:
                    is_drowsy = True
        else:
            alert_start_time = None
            is_drowsy = False
        
        # Display predictions in the face box
        if len(eye_predictions) >= 2:  # If we have both eyes
            # Left eye (first in sorted list)
            left_label = f"L: {class_names[eye_predictions[0][0]]} {eye_predictions[0][1]:.2f}"
            left_color = (0, 0, 255) if eye_predictions[0][0] == 0 and eye_predictions[0][1] > EYE_CLOSED_THRESHOLD else (0, 255, 0)
            cv2.putText(frame, left_label, (x + 10, y - 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, left_color, 2)
            
            # Right eye (second in sorted list)
            right_label = f"R: {class_names[eye_predictions[1][0]]} {eye_predictions[1][1]:.2f}"
            right_color = (0, 0, 255) if eye_predictions[1][0] == 0 and eye_predictions[1][1] > EYE_CLOSED_THRESHOLD else (0, 255, 0)
            cv2.putText(frame, right_label, (x + 10, y - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, right_color, 2)
        elif len(eye_predictions) == 1:  # If only one eye is detected
            eye_closed = eye_predictions[0][0] == 0 and eye_predictions[0][1] > EYE_CLOSED_THRESHOLD
            single_label = f"Eye: {class_names[eye_predictions[0][0]]} {eye_predictions[0][1]:.2f}"
            single_color = (0, 0, 255) if eye_closed else (0, 255, 0)
            cv2.putText(frame, single_label, (x + 10, y - 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, single_color, 2)
        
        # Display drowsiness alert
        if is_drowsy:
            drowsy_text = "DROWSY"
            text_size = cv2.getTextSize(drowsy_text, cv2.FONT_HERSHEY_SIMPLEX, 1.5, 4)[0]
            text_x = int((frame.shape[1] - text_size[0]) / 2)
            cv2.putText(frame, drowsy_text, (text_x, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 4, cv2.LINE_AA)
    
    # Add instructions on frame
    cv2.putText(frame, "Press 'q' to quit", 
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Show the frame
    cv2.imshow('Drowsiness Detection', frame)
    
    # Handle key presses
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):  # 'q' to quit
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
