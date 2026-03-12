from fastapi import FastAPI, UploadFile, File
import cv2
import numpy as np
import mediapipe as mp

# Create FastAPI app
app = FastAPI()

# Load MediaPipe model
mp_hands = mp.solutions.hands
hands = mp_hands.Hands()

@app.get("/")
def home():
    return {"message": "Server is running"}

@app.post("/detect")
async def detect(file: UploadFile = File(...)):

    contents = await file.read()

    # Convert bytes to numpy array
    npimg = np.frombuffer(contents, np.uint8)

    # Decode image
    frame = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

    # Convert BGR → RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Run MediaPipe detection
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        return {"prediction": "Hand Detected"}
    else:
        return {"prediction": "No Hand Detected"}