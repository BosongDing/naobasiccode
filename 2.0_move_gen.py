import sys
sys.path.append('pynaoqi-python2.7-2.8.6.23-linux64/lib/python2.7/site-packages')
from utils_nao import send_array, recv_array
from naoqi import ALProxy
import zmq
import numpy as np
import cv2
import time
import pickle
import threading
context = zmq.Context()
socket = context.socket(zmq.REP)
socket.bind("tcp://*:5555")
lock = threading.Lock()
def move_robot(current_yaw,current_pitch,traj_yaw,traj_pitch,scale_yaw, scale_pitch,head_joints, motion_proxy):
    

    theoretical_yaw = (current_yaw+np.cumsum(traj_yaw) * scale_yaw).tolist()
    theoretical_pitch = (current_pitch+np.cumsum(traj_pitch) * scale_pitch ).tolist()
    pickle.dump(theoretical_yaw,open("./demo_data/theoretical_yaw_demo9.pkl","wb+"))
    pickle.dump(theoretical_pitch,open("./demo_data/theoretical_pitch_demo9.pkl","wb+"))
    angleLists = [theoretical_yaw, theoretical_pitch]


    times = list( 0.025+ 0.025*np.arange(len(theoretical_yaw)))
    timeLists   = [times, times]

    print('cmd angle interpolation start')
    motion_proxy.angleInterpolation(head_joints, angleLists, timeLists, True)
    print('cmd angle interpolation stop')
    yaw, pitch = motion_proxy.getAngles(head_joints, True)
    pickle.dump(yaw,open("./demo_data/yaw_end_demo9.pkl","wb+"))
    pickle.dump(pitch,open("./demo_data/pitch_end_demo9.pkl","wb+"))
    return yaw,pitch

def record_data(duration):
    timestamps = []
    yaw_data = []
    pitch_data = []
    start_time = time.time()
    while time.time() - start_time < duration:
        with lock:
            current_yaw, current_pitch = motion_proxy.getAngles(head_joints, True)
            current_time = time.time()
            yaw_data.append(current_yaw)
            pitch_data.append(current_pitch)
            timestamps.append(current_time - start_time)

    pickle.dump(timestamps,open("./demo_data/timestamps_demo9.pkl","wb+"))
    pickle.dump(yaw_data,open("./demo_data/yaw_data_demo9.pkl","wb+"))
    pickle.dump(pitch_data,open("./demo_data/pitch_data_demo9.pkl","wb+"))

def record_data_setangle(duration):
    timestamps = []
    yaw_data = []
    pitch_data = []
    start_time = time.time()
    while time.time() - start_time < duration:
        with lock:
            current_yaw, current_pitch = motion_proxy.getAngles(head_joints, True)
            current_time = time.time()
            yaw_data.append(current_yaw)
            pitch_data.append(current_pitch)
            timestamps.append(current_time - start_time)
    pickle.dump(timestamps,open("./demo_data/timestamps_recorddata_demo9.pkl","wb+"))
    pickle.dump(yaw_data,open("./demo_data/yaw_data_recorddata_demo9.pkl","wb+"))
    pickle.dump(pitch_data,open("./demo_data/pitch_data_recorddata_demo9.pkl","wb+"))
    

yaw = 0
pitch = 0
diff_yaw = 0
diff_pitch =0
counter = 0
ip = '192.168.0.42'
port = 9559
pitch_offset = -0.08
motion_proxy = ALProxy("ALMotion", ip, port)
motion_proxy.wakeUp()
cam_proxy = ALProxy("ALVideoDevice", ip, port)
tts = ALProxy("ALTextToSpeech", ip, port)
tts.setParameter("speed",95)
postureProxy = ALProxy("ALRobotPosture", ip, port)
head_joints = ["HeadYaw", "HeadPitch"]
motion_proxy.setStiffnesses("Head", 1)
motion_proxy.setAngles(head_joints, (0,pitch_offset), 0.2)
motion_proxy.setStiffnesses("Head", 1.0)
scale_yaw = 0.014
scale_pitch = 0.012
current_yaw, current_pitch = motion_proxy.getAngles(head_joints, True)

while True:
    traj = recv_array(socket)
    print('RECEIVED')
    print(traj.shape)
    traj_yaw = -traj[:,0]
    traj_pitch = -traj[:,1]
    movement_thread = threading.Thread(target=move_robot,args=(current_yaw,current_pitch,traj_yaw,traj_pitch,scale_yaw, scale_pitch,head_joints, motion_proxy))
    data_thread = threading.Thread(target=record_data, args=(2,))
        # Start threads
    movement_thread.start()
    data_thread.start()

    # Wait for threads to complete
    movement_thread.join()
    data_thread.join()
    # yaw,pitch = move_robot(current_yaw,current_pitch,traj_yaw,traj_pitch,scale_yaw, scale_pitch,head_joints, motion_proxy)
    yaw = pickle.load(open("./demo_data/yaw_end_demo9.pkl","rb"))
    pitch = pickle.load(open("./demo_data/pitch_end_demo9.pkl","rb"))
    # raise ValueError
    tts.say("now set angles")
    motion_proxy.setAngles(head_joints, (current_yaw,current_pitch), 0.2)
    time.sleep(2)
    motion_proxy.setAngles(head_joints, (yaw,pitch), 0.1)
    record_data_setangle(2)
    
    current_yaw = yaw
    current_pitch = pitch
    