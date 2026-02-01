import streamlit as st
import cv2
import numpy as np
from PIL import Image
from transformers import pipeline
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
import av
import torch

torch.set_grad_enabled(False)

model_path = "trpakov/vit-face-expression"
# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_emotion_model():
    return pipeline(
        "image-classification",
        model=model_path,
        device=-1
    )

with st.spinner("Downloading emotion model... First run may take 1-3 minutes"):
    emotion_model = load_emotion_model()
    
# ---------------- FACE DETECTOR ----------------

face_cascade = cv2.CascadeClassifier(
    "haarcascade_frontalface_default.xml"
)

st.title("😊 Emotion Detection App (Hugging Face)")

mode = st.radio(
    "Choose Mode",
    ["Upload Image", "Live Camera"]
)

# ---------------- IMAGE UPLOAD MODE ----------------

if mode == "Upload Image":

    uploaded_file = st.file_uploader(
        "Upload Face Image",
        type=["jpg", "png", "jpeg"]
    )

    if uploaded_file:

        image = Image.open(uploaded_file).convert("RGB")
        img_array = np.array(image)

        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5
        )

        if len(faces) == 0:
            st.warning("No face detected")
        else:
            for (x, y, w, h) in faces:

                face_img = image.crop((x, y, x+w, y+h))

                results = emotion_model(face_img)
                emotion = results[0]["label"]
                confidence = results[0]["score"]

                cv2.rectangle(
                    img_array,
                    (x, y),
                    (x+w, y+h),
                    (0, 255, 0),
                    2
                )

                label_text = f"{emotion} ({confidence:.2f})"

                cv2.putText(
                    img_array,
                    label_text,
                    (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

            st.image(img_array, caption="Prediction Result")

# ---------------- LIVE CAMERA MODE ----------------

class VideoProcessor(VideoProcessorBase):

    def recv(self, frame):

        img = frame.to_ndarray(format="bgr24")

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5
        )

        for (x, y, w, h) in faces:

            face = img[y:y+h, x:x+w]
            face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            face_pil = Image.fromarray(face_rgb)
            face_pil = face_pil.resize((224, 224))
            results = emotion_model(face_pil)

            emotion = results[0]["label"]
            confidence = results[0]["score"]

            cv2.rectangle(
                img,
                (x, y),
                (x+w, y+h),
                (0, 255, 0),
                2
            )

            label = f"{emotion} ({confidence:.2f})"

            cv2.putText(
                img,
                label,
                (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

        return av.VideoFrame.from_ndarray(img, format="bgr24")


if mode == "Live Camera":

    st.info("Allow camera permission")

    webrtc_streamer(
        key="emotion-cam",
        video_processor_factory=VideoProcessor,
        media_stream_constraints={
            "video": True,
            "audio": False
        }
    )
