import os
import glob
import cv2
import sklearn
import numpy as np
from matplotlib import pyplot as plt
import pickle
from matplotlib.widgets import Button

# Load the MLP Regressor model
with open('/home/bosong/Imitation HRI/code/nao_chest_to_eye_calib/data/mlp_regressor.pkl', 'rb') as f:
    mlp = pickle.load(f)

fig, ax = plt.subplots()
plt.subplots_adjust(bottom=0.2)

# Set up the display rectangle
width = 1
height = 0.7
# rectangle = plt.Rectangle((-width / 2, -height / 2), width, height, edgecolor='blue', facecolor='none')
rectangle = plt.Rectangle((0,0), width, height, edgecolor='blue', facecolor='none')
ax.add_patch(rectangle)

# This function will be triggered by mouse click
def click(event):
    if event.inaxes != ax:
        return
    x, y = event.xdata, event.ydata
    
    if x is None or y is None:
        return  # Ignore clicks outside the axes

    # Predict and display the point
    yaw = 5 * np.pi / 180.0  # rad
    pitch = 0 * np.pi / 180.0  # rad
    points = np.array([[x, y, yaw, pitch]])
    predictions = mlp.predict(points)
    
    # Assuming predictions returns coordinates
    predicted_x, predicted_y = predictions[0]
    plt.plot(predicted_x, predicted_y, 'go')  # mark the predicted point in green
    plt.draw()

# Connect the click function to the matplotlib event handler
fig.canvas.mpl_connect('button_press_event', click)



plt.axis('equal')
plt.gca().invert_yaxis()
plt.show()


