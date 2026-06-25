from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt

# Load the model
model = YOLO("yolov8n.pt")



def detect_and_draw_boxes(img, model, class_names):
    results = model.predict(img)
    for result in results:
        boxes = result.boxes.xywh
        classes = result.boxes.cls
        for box, cls in zip(boxes, classes):
            x, y, w, h = map(int, box)
    return x,y

# Read the image
img = cv2.imread("./soccer.jpeg")

# Detect and draw bounding boxes
img_with_boxes = detect_and_draw_boxes(img, model, class_names)

# Convert the image from BGR to RGB (because OpenCV uses BGR and matplotlib uses RGB)
img_with_boxes_rgb = cv2.cvtColor(img_with_boxes, cv2.COLOR_BGR2RGB)

# Display the image with bounding boxes using matplotlib
plt.figure(figsize=(10, 10))
plt.imshow(img_with_boxes_rgb)
plt.axis('on')  # Hide the axes
plt.show()
