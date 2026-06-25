import sys
sys.path.append('pynaoqi-python2.7-2.8.6.23-linux64/lib/python2.7/site-packages')
from naoqi import ALProxy
import numpy as np
import cv2
import time
import matplotlib.pyplot as plt
import threading

# Load trajectory data
traj = np.load("/home/bosong/Imitation HRI/code/Look_at_object/1_sequence_modeling/traj0.80.8.npy")
# traj = np.load("/home/bosong/Imitation HRI/data/look_at_object/new_data/traj_GX010181/5_headpose_diff.npy")
print(traj.shape)
traj_yaw = traj[:,0]
print(traj_yaw)
traj_pitch = traj[:,1]
# Robot IP and port
# ip = '172.20.10.8'
ip = '192.168.0.37'
port = 9559
pitch_offset = -0.08
# Proxy setup
motion_proxy = ALProxy("ALMotion", ip, port)

cam_proxy = ALProxy("ALVideoDevice", ip, port)
head_joints = ["HeadYaw", "HeadPitch"]
motion_proxy.wakeUp()
motion_proxy.setStiffnesses("Head", 1)
motion_proxy.setAngles(head_joints, (0,pitch_offset), 0.2)
time.sleep(2)
current_yaw, current_pitch = motion_proxy.getAngles(head_joints, False)
print(current_yaw,current_pitch)
current_yaw, current_pitch = motion_proxy.getAngles(head_joints, True)
print(current_yaw,current_pitch)

yaw_sum =  np.sum(traj_yaw)
pitch_sum = np.sum(traj_pitch)
print(pitch_sum)
scale_pitch = np.abs(0.45/pitch_sum)*0.66
scale_yaw = np.abs(0.7/yaw_sum)

yaw_tgt_deg = yaw_sum*scale_yaw * 180.0 / np.pi
pitch_tgt_deg = (pitch_sum*scale_pitch+pitch_offset) * 180.0 / np.pi


print(scale_yaw,scale_pitch,"=====")

yaw = 0
pitch = 0
yaw_data = []
pitch_data = []
timestamps = []
print(pitch_sum*scale_pitch)
"""
motion_proxy.setAngles(head_joints, (yaw_tgt_deg*np.pi/180.0, pitch_tgt_deg*np.pi/180.0), 0.15)

time.sleep(1)
motion_proxy.setAngles(head_joints, (yaw_tgt_deg*np.pi/180.0, pitch_tgt_deg*np.pi/180.0), 0.15)


# Record the start time
start_time = time.time()

# Duration of the recording in seconds
duration = 1

# Loop to collect data in real time
while time.time() - start_time < duration:
    # Get current time
    current_time = time.time()
    timestamps.append(current_time - start_time)
    
    # Assuming you have a method to get current angles
    current_yaw, current_pitch = motion_proxy.getAngles(head_joints, True)
    yaw_data.append(current_yaw)
    pitch_data.append(current_pitch)
    
    # Sleep a little to not overload the robot with requests
    time.sleep(0.02)

# Plotting the angles over time
plt.figure(figsize=(10, 5))

yaw_degrees = [np.degrees(yaw) for yaw in yaw_data]
pitch_degrees = [np.degrees(pitch) for pitch in pitch_data]

print('Target fixation yaw/pitch: ', yaw_tgt_deg, pitch_tgt_deg)
plt.plot(timestamps, yaw_degrees, color='r', label='yaw (enc)')
plt.plot(timestamps, pitch_degrees, color='b', label='pitch (enc)')

plt.plot([timestamps[0], timestamps[-1]], [yaw_tgt_deg, yaw_tgt_deg], '--', color='r', label='yaw (cmd)')
plt.plot([timestamps[0], timestamps[-1]], [pitch_tgt_deg, pitch_tgt_deg], '--', color='b', label='pitch (cmd)')

plt.legend()
plt.xlabel('Time (s)')
plt.ylabel('Pitch angle (deg)')
plt.title('setAngle to target')
plt.tight_layout()

# Save the plot as an SVG file.

plt.savefig('./angles_over_time_default.svg', format='svg')
plt.show()
#"""


motion_proxy.setAngles(head_joints, (0,pitch_offset), 0.2)
time.sleep(2)
yaw_data = []
pitch_data = []
timestamps = []
counter = 0


# Global variables for threads
yaw = 0
pitch = 0
yaw_data = []
pitch_data = []
theoretical_yaw = []
theoretical_pitch = []
timestamps = []
timestamps_moverobot1 = []
lock = threading.Lock()

def move_robot():
    global yaw, pitch, timestamps_moverobot1
    pitch = pitch+pitch_offset
    counter = 0
    while counter < len(traj_yaw):
        diff_yaw = traj_yaw[counter] * scale_yaw
        diff_pitch = traj_pitch[counter] * scale_pitch
        
        with lock:
            yaw =  yaw + diff_yaw
            pitch =  pitch + diff_pitch
        theoretical_pitch.append(pitch)
        theoretical_yaw.append(yaw)
        
        if len(timestamps_moverobot1)>0:
            time_since_last_cmd = time.time() - timestamps_moverobot1[-1]
            if time_since_last_cmd < 0.3333:
                time.sleep(0.0333 - time_since_last_cmd)

        timestamps_moverobot1.append(time.time())
        motion_proxy.setAngles(head_joints, (yaw, pitch), 0.15)
        counter += 1

def move_robot2():
    global traj_yaw, traj_pitch, scale_yaw, scale_pitch,head_joints, motion_proxy, theoretical_yaw, theoretical_pitch
    """
    yaw_list = []
    pitch_list = []
    yaw = 0
    pitch = pitch_offset
    for diff_yaw in traj_yaw:
        yaw+=diff_yaw*scale_yaw
        yaw_list.append(yaw)
    for diff_pitch in traj_pitch:
        pitch+=diff_pitch*scale_pitch
        pitch_list.append(pitch)
    angleLists  = [yaw_list,pitch_list]
    print(len(traj_yaw),len(yaw_list))
    times =list( 0.03+ 0.03*np.arange(len(yaw_list)))
    print(len(times))
    #"""
    

    theoretical_yaw = (np.cumsum(traj_yaw) * scale_yaw).tolist()
    theoretical_pitch = (np.cumsum(traj_pitch) * scale_pitch + pitch_offset).tolist()

    angleLists = [theoretical_yaw, theoretical_pitch]


    times = list( 0.0333+ 0.0333*np.arange(len(theoretical_yaw)))
    timeLists   = [times, times]

    print('cmd angle interpolation start')
    motion_proxy.angleInterpolation(head_joints, angleLists, timeLists, True)
    print('cmd angle interpolation stop')

    motion_proxy.setStiffnesses("Head", 0.0)

def record_data(duration):
    global timestamps, yaw_data, pitch_data
    start_time = time.time()
    while time.time() - start_time < duration:
        with lock:
            current_yaw, current_pitch = motion_proxy.getAngles(head_joints, True)
            current_time = time.time()
            yaw_data.append(current_yaw)
            pitch_data.append(current_pitch)
            timestamps.append(current_time - start_time)
        time.sleep(0.02)

# Create threads
movement_thread = threading.Thread(target=move_robot2)
data_thread = threading.Thread(target=record_data, args=(2,))

# Start threads
movement_thread.start()
data_thread.start()

# Wait for threads to complete
movement_thread.join()
data_thread.join()




# Plotting the angles over time
plt.figure(figsize=(10, 5))

yaw_degrees = [np.degrees(yaw) for yaw in yaw_data]
pitch_degrees = [np.degrees(pitch) for pitch in pitch_data]

theoretical_yaw_degrees = np.array([np.degrees(yaw) for yaw in theoretical_yaw])
theoretical_pitch_degrees = np.array([np.degrees(pitch) for pitch in theoretical_pitch])

times =list( 0.0333+ 0.0333*np.arange(len(theoretical_yaw)))
#times = np.array(timestamps_moverobot1) - timestamps_moverobot1[0]
plt.plot(timestamps, yaw_degrees, color='r', label='yaw (enc)')
plt.plot(timestamps, pitch_degrees, color='b', label='pitch (enc)')

plt.plot(times, theoretical_yaw_degrees, '--', color='r', label='yaw (cmd)')
plt.plot(times, theoretical_pitch_degrees, '--', color='b', label='pitch (cmd)')

plt.legend()
plt.xlabel('Time (s)')
plt.ylabel('Pitch angle (deg)')
plt.title('dataset trajectory')
plt.tight_layout()
plt.show()




# Save the plot as an SVG file.

plt.savefig('./angles_over_time_real.svg', format='svg')


# while counter< len(traj_yaw):
#     diff_yaw = traj_yaw[counter]*scale_yaw
#     diff_pitch = traj_pitch[counter]*scale_pitch
#     yaw = max(min(0.5, yaw + diff_yaw), -0.5)
#     pitch = max(min(0.7, pitch + diff_pitch), -0.7)
#     motion_proxy.setAngles(head_joints, (yaw,pitch), 0.1)
#     current_yaw, current_pitch = motion_proxy.getAngles(head_joints, True)
#     yaw_data.append(current_yaw)
#     pitch_data.append(current_pitch)
#     counter+=1

# # Plotting the angles over time
# plt.figure(figsize=(10, 5))
# plt.subplot(1, 2, 1)
# plt.plot(np.arange(len(yaw_data)), yaw_data, label='Yaw')
# plt.xlabel('Time (s)')
# plt.ylabel('Yaw angle (rad)')
# plt.title('Yaw Angle over Time')
# plt.legend()

# plt.subplot(1, 2, 2)
# plt.plot(np.arange(len(pitch_data)), pitch_data, label='Pitch')
# plt.xlabel('Time (s)')
# plt.ylabel('Pitch angle (rad)')
# plt.title('Pitch Angle over Time')
# plt.legend()

# plt.tight_layout()
# plt.show()

