import zmq
import os
#import moviepy.editor as mp 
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
from utils import send_array,recv_array,MLP,VAE,onclick,detect_and_draw_boxes
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
context = zmq.Context()
socket = context.socket(zmq.REQ)
socket.connect("tcp://localhost:5555")

def click_event(event, x, y, flags, params):
    global clicked, result
    if event == cv2.EVENT_LBUTTONDOWN:
        result = np.array([x, y])
        print(f'x = {x}, y = {y}')
        clicked = True

MLP_model = MLP()
MLP_model.load_state_dict(torch.load("/home/bosong/Imitation HRI/code/Look_at_object/1_sequence_modeling/net_new_60_cumsum.pth", map_location=device))
MLP_model.eval().to(device)
model = VAE()
model.load_state_dict(torch.load('/home/bosong/Imitation HRI/code/Look_at_object/1_sequence_modeling/model_new_60_cumsum.pth', map_location=device))
model.eval()
model = model.to(device)
cid = plt.gcf().canvas.mpl_connect('button_press_event', onclick)
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)
clicked = False
while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame") 
        break

    frame = cv2.resize(frame, (1280, 720), interpolation = cv2.INTER_LINEAR)

    cv2.imshow('Video Feed', frame)
    cv2.setMouseCallback('Video Feed', click_event)

    if clicked:
        endy = (result[0] - 640) / 640
        endp = (360 - result[1]) / 360  #clip the suqre 1280x1280 instead of scaling
        scaley = 1
        scalep = 1
        # scaley = abs(-0.05*abs(endy) +1.0)
        # if endp <0:
        #     scalep = abs(0.1*abs(endp )+2.0)
        # else:
        #     scalep = 1
        #   
        mu = MLP_model(torch.Tensor([[endy*scaley, endp*scalep]]).to(device))
        out_traj = model.decoder(mu).view(-1, 60, 2).detach().cpu().numpy()[0]
        print(out_traj.shape)
        
        send_array(socket, out_traj)
        clicked = False
        
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break