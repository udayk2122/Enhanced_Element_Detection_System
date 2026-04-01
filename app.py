

from flask import Flask, request, jsonify, session, Response
from flask_cors import CORS
from ultralytics import YOLO
import cv2
import numpy as np
import mysql.connector
from flask_bcrypt import Bcrypt
import os
import time
import winsound  # Windows Sound Library

app = Flask(__name__)
app.secret_key = 'super_secret_safety_key_2025' 
CORS(app, supports_credentials=True)
bcrypt = Bcrypt(app)

# --- DATABASE CONFIGURATION ---
DB_CONFIG = {
    'host': "localhost",
    'user': "root",       # Change if you created a new user
    'password': "Your_password",   # <--- PUT YOUR REAL MYSQL PASSWORD HERE
    'database': "Your_database"
}

def get_db_connection():
    try:
        return mysql.connector.connect(**DB_CONFIG)
    except mysql.connector.Error as err:
        print(f"❌ DB Error: {err}")
        return None

# --- LOAD YOLO MODEL ---
try:
    model_path = os.path.join(os.path.dirname(__file__), 'best.pt')
    model = YOLO(model_path)
    print("✅ Model Loaded!")
except Exception as e:
    print(f"❌ Model Error: {e}")

# --- LIVE VIDEO VARIABLES ---
camera = None
last_alert_time = 0

# --- REPLACEMENT FUNCTION FOR VIDEO STREAM ---
def generate_frames():
    global last_alert_time
   # cv2.CAP_DSHOW forces Windows to open the camera instantly
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    # DEBUG: Print class names to ensure 'head' exists
    print(f"🧐 Model Classes: {model.names}") 

    while True:
        success, frame = camera.read()
        if not success:
            break
        
        # 1. Run YOLO (lowered confidence to 0.3 to catch more)
        results = model(frame, stream=True, conf=0.3)
        unsafe_detected = False

        for result in results:
            for box in result.boxes:
                # Get Coordinates
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                label = model.names[cls]

                # DEBUG: Print what is detected to your terminal
                # If you see "person" here, you are using the wrong model!
                print(f"👀 Saw: {label} ({int(conf*100)}%)")

                # 2. Check for Violation
                # We check for 'head' OR 'no-helmet' just in case
                if label.lower() in ['head', 'no-helmet', 'face']: 
                    unsafe_detected = True
                    color = (0, 0, 255) # Red
                    label_text = "NO HELMET"
                else:
                    color = (0, 255, 0) # Green
                    label_text = "SAFE"

                # Draw Box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                cv2.putText(frame, f"{label_text} {int(conf*100)}%", (x1, y1 - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # 3. Handle Alarm
        if unsafe_detected:
            # Draw BIG Warning on screen
            cv2.putText(frame, "⚠️ VIOLATION DETECTED!", (50, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
            
            # Sound Alert (Every 2 seconds)
            current_time = time.time()
            if current_time - last_alert_time > 2:
                print("🚨 BEEP! Unsafe worker detected!") # Terminal Log
                try:
                    winsound.Beep(2500, 1000) # High pitch, 1 second
                except:
                    pass # Ignore if sound fails
                last_alert_time = current_time

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    camera.release()

# --- ROUTES ---

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/register', methods=['POST'])
def register():
    data = request.json
    hashed_pw = bcrypt.generate_password_hash(data.get('password')).decode('utf-8')
    conn = get_db_connection()
    if conn:
        cursor = conn.cursor()
        try:
            cursor.execute("INSERT INTO users (full_name, email, password) VALUES (%s, %s, %s)", 
                        (data.get('full_name'), data.get('email'), hashed_pw))
            conn.commit()
            return jsonify({'message': 'Registered!'}), 201
        except:
            return jsonify({'error': 'Email exists'}), 400
        finally:
            conn.close()
    return jsonify({'error': 'DB Error'}), 500

@app.route('/login', methods=['POST'])
def login():
    data = request.json
    conn = get_db_connection()
    if conn:
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM users WHERE email = %s", (data.get('email'),))
        user = cursor.fetchone()
        conn.close()
        if user and bcrypt.check_password_hash(user['password'], data.get('password')):
            session['user_id'] = user['id']
            session['user_name'] = user['full_name']
            return jsonify({'message': 'Login successful', 'user': user['full_name']})
    return jsonify({'error': 'Invalid credentials'}), 401

@app.route('/detect', methods=['POST'])
def detect():
    if 'image' not in request.files: return jsonify({'error': 'No image'}), 400
    file = request.files['image']
    img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
    results = model(img)
    detections = []
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append({
                'label': model.names[int(box.cls[0])],
                'confidence': float(box.conf[0]),
                'bbox': [x1, y1, x2, y2]
            })
    return jsonify({'detections': detections})

if __name__ == '__main__':
    app.run(debug=True, port=5000)













