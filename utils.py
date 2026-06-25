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
import numpy
import zmq


def onclick(event):
    global result
    ix, iy = event.xdata, event.ydata
    result = np.array([ix,iy])
    print('x = %d, y = %d'%(ix, iy))
    
def detect_and_draw_boxes(img, model):
    results = model.predict(img)
    for result in results:
        boxes = result.boxes.xywh
        classes = result.boxes.cls
        for box, cls in zip(boxes, classes):
            x, y, w, h = map(int, box)
    return x,y

def send_array(socket, A, flags=0, copy=True, track=False):
    """send a numpy array with metadata"""
    md = dict(
        dtype = str(A.dtype),
        shape = A.shape,
    )
    socket.send_json(md, flags|zmq.SNDMORE)
    ret = socket.send(A, flags, copy=copy, track=track)
    socket.recv(0)
    return ret


def recv_array(socket, flags=0, copy=True, track=False):
    """recv a numpy array"""
    md = socket.recv_json(flags=flags)
    msg = socket.recv(flags=flags, copy=copy, track=track)
    # In Python 2, convert memoryview to bytes
    buf = memoryview(msg)
    if hasattr(buf, 'tobytes'):  # Python 2.7 compatibility
        buf = buf.tobytes()
    else:  # Fallback for older versions, though less likely needed
        buf = buf[:]
    A = np.frombuffer(buf, dtype=md['dtype'])
    socket.send("ack")
    return A.reshape(md['shape'])


def resize_and_pad(frame):
    original_ratio = frame.shape[1] / frame.shape[0]
    
    if original_ratio > 1:
        new_width = 224
        new_height = int(224 / original_ratio)
    else:
        new_height = 224
        new_width = int(224 * original_ratio)
    frame = cv2.resize(frame, (new_width, new_height))
    
    pad_height = 224 - new_height
    pad_width = 224 - new_width

    frame = np.pad(frame, ((0, pad_height), (0, pad_width), (0, 0)), mode='constant')
    return frame


class MLP(nn.Module):
    def __init__(self):
        super(MLP, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(2, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 10)  # Assuming `mus` has 10 features as in your VAE's latent dimension
        )

    def forward(self, x):
        return self.layers(x)

# Define the VAE model
class VAE(nn.Module):
    def __init__(self):
        super(VAE, self).__init__()
        self.traj_length = 60
        self.z_length = 10
        self.hidden_dim = 64
        self.hidden_dim1 = 128
        self.encoder = nn.Sequential(
            nn.Linear(self.traj_length*2, self.hidden_dim1),  
            nn.ReLU(),
            nn.Linear(self.hidden_dim1, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.z_length*2),  
        )
        self.decoder = nn.Sequential(
            nn.Linear(self.z_length, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim1),
            nn.ReLU(),
            nn.Linear(self.hidden_dim1, self.traj_length*2),
        )
        
    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5*log_var)
        eps = torch.randn_like(std)
        return mu + eps*std

    def forward(self, x):
        x = x.view(-1, self.traj_length*2)  # Flatten the input
        encoded = self.encoder(x)
        mu, log_var = encoded.split(self.z_length, dim=1)
        z = self.reparameterize(mu, log_var)
        return self.decoder(z), mu, log_var