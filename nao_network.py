import zmq
import os
import moviepy.editor as mp 
import matplotlib.pyplot as plt
import numpy as np
import time
from scipy.spatial.transform import Rotation as R
import torch
from torchvision.models import vision_transformer
import torchvision.transforms as transforms
from PIL import Image
import torch.nn as nn
import cv2
import os
import copy
from utils import FCNet, resize_and_pad,recv_array,send_array
from ultralytics import YOLO
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
context = zmq.Context()
socket = context.socket(zmq.REP)
socket.bind("tcp://*:5555")
def detect_and_draw_boxes(img, model):
    results = model.predict(img)
    for result in results:
        boxes = result.boxes.xywh
        classes = result.boxes.cls
        for box, cls in zip(boxes, classes):
            x, y, w, h = map(int, box)
    return x,y
model = YOLO("yolov8n.pt")
while True:
    # Receive a frame from Python 2.7
    frame = recv_array(socket)
    print(frame.shape)
    x,y = detect_and_draw_boxes(frame, model)
    
    plt.imshow(frame)
    plt.show()
        
    result = np.array([0,0])
    send_array(socket,result)