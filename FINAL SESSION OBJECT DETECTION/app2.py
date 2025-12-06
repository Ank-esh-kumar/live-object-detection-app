import cv2
import numpy as np
import os
import streamlit as st
from PIL import Image

# Define the object detection function
def detect_object(frame, net, names):
    frame_resized = cv2.resize(frame, (704, 704), interpolation=cv2.INTER_AREA)

    # Perform detection
    classes, confidences, boxes = net.detect(frame_resized, confThreshold=0.1, nmsThreshold=0.4)

    # Draw bounding boxes and labels
    for classId, confidence, box in zip(classes.flatten(), confidences.flatten(), boxes):
        label = f'{names[classId]}: {confidence:.2f}'
        labelSize, baseLine = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        left, top, width, height = box
        top = max(top, labelSize[1])
        cv2.rectangle(frame, (left, top), (left + width, top + height), color=(0, 255, 0), thickness=3)
        cv2.rectangle(frame, (left, top - labelSize[1]), (left + labelSize[0], top + baseLine), (255, 255, 255), cv2.FILLED)
        cv2.putText(frame, label, (left, top), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0))

    return frame

# Load the YOLO model
def load_yolo_model():
    cfg_path = os.path.abspath('yolov4.cfg')
    weights_path = os.path.abspath('yolov4.weights')
    names_path = os.path.abspath('coco.names')

    net = cv2.dnn_DetectionModel(cfg_path, weights_path)
    net.setInputSize(704, 704)
    net.setInputScale(1.0 / 255)
    net.setInputSwapRB(True)

    with open(names_path, 'rt') as f:
        names = f.read().rstrip('\n').split('\n')

    return net, names

# Define the Streamlit application
def main():
    st.title("Live Object Detection ")

    # Load the YOLO model
    net, names = load_yolo_model()

    # Option to select between image upload and live video feed
    option = st.sidebar.selectbox("Choose an option", ["Upload Image", "Live Webcam"])

    if option == "Upload Image":
        uploaded_image = st.file_uploader("Please choose an image file", type=["png", "jpg", "jpeg"])
        if uploaded_image is not None:
            try:
                image = Image.open(uploaded_image).convert('RGB')
                img_array = np.array(image)
                result_image = detect_object(img_array, net, names)
                st.image(result_image, channels='BGR')
            except Exception as e:
                st.error(f"Error: {e}")

    elif option == "Live Webcam":
        st.write("Displaying live webcam feed. Use the checkbox below to stop the video.")

        # Checkbox to control video streaming
        stop_video = st.checkbox("Stop Video", value=False)

        # Start video capture
        camera = cv2.VideoCapture(0)  # Open the default webcam

        if not camera.isOpened():
            st.error("Error: Unable to access the camera.")
            return

        stframe = st.empty()

        while not stop_video:
            ret, frame = camera.read()
            if not ret:
                st.error("Error: Unable to read frame from webcam.")
                break

            # Perform detection
            frame = detect_object(frame, net, names)

            # Convert frame to RGB format for Streamlit
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Display the frame
            stframe.image(frame_rgb, channels='RGB')

        camera.release()

if __name__ == '__main__':
    main()
