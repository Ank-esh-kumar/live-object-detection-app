import cv2
import numpy as np
import os
import streamlit as st
from PIL import Image

# Define the object detection function
def detect_object(frame):
    cfg_path = os.path.abspath('yolov4.cfg')
    weights_path = os.path.abspath('yolov4.weights')
    names_path = os.path.abspath('coco.names')

    # Load Yolo model
    net = cv2.dnn_DetectionModel(cfg_path, weights_path)
    net.setInputSize(704, 704)
    net.setInputScale(1.0 / 255)
    net.setInputSwapRB(True)

    # Resize the image
    frame = cv2.resize(frame, (704, 704), interpolation=cv2.INTER_AREA)

    # Load class names
    with open(names_path, 'rt') as f:
        names = f.read().rstrip('\n').split('\n')

    # Perform detection
    classes, confidences, boxes = net.detect(frame, confThreshold=0.1, nmsThreshold=0.4)

    # Draw bounding boxes and labels
    for classId, confidence, box in zip(classes.flatten(), confidences.flatten(), boxes):
        label = f'{names[classId]}: {confidence:.2f}'
        labelSize, baseLine = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        left, top, width, height = box
        top = max(top, labelSize[1])
        cv2.rectangle(frame, box, color=(0, 255, 0), thickness=3)
        cv2.rectangle(frame, (left, top - labelSize[1]), (left + labelSize[0], top + baseLine), (255, 255, 255), cv2.FILLED)
        cv2.putText(frame, label, (left, top), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0))

    return frame

# Define the Streamlit application
def main():
    st.title("Object Detection with YOLOv4")
    img_array = upload_image_ui()

    if isinstance(img_array, np.ndarray):
        image = detect_object(img_array)
        st.image(image, channels='BGR')

def upload_image_ui():
    uploaded_image = st.file_uploader("Please choose an image file", type=["png", "jpg", "jpeg"])
    if uploaded_image is not None:
        try:
            image = Image.open(uploaded_image)
            img_array = np.array(image)
            return img_array
        except Exception:
            st.error("Error: Invalid image")
    return None

if __name__ == '__main__':
    main()
