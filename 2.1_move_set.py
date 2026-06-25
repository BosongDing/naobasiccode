import sys
sys.path.append('pynaoqi-python2.7-2.8.6.23-linux64/lib/python2.7/site-packages')
from utils_nao import send_array, recv_array
from naoqi import ALProxy
import zmq
import numpy as np
import cv2
import time
context = zmq.Context()
socket = context.socket(zmq.REP)
socket.bind("tcp://*:5555")

def move_robot(current_yaw,current_pitch,traj_yaw,traj_pitch,scale_yaw, scale_pitch,head_joints, motion_proxy):
    

    theoretical_yaw = (current_yaw+np.cumsum(traj_yaw) * scale_yaw).tolist()
    theoretical_pitch = (current_pitch+np.cumsum(traj_pitch) * scale_pitch ).tolist()

    angleLists = [theoretical_yaw, theoretical_pitch]


    times = list( 0.0333+ 0.0333*np.arange(len(theoretical_yaw)))
    timeLists   = [times, times]

    print('cmd angle interpolation start')
    motion_proxy.angleInterpolation(head_joints, angleLists, timeLists, True)
    print('cmd angle interpolation stop')

    motion_proxy.setStiffnesses("Head", 1.0)
    yaw, pitch = motion_proxy.getAngles(head_joints, False)
    return yaw,pitch


def get_camera_frame(cam_proxy):
    # Subscribe to the camera feed
    resolution = 2 # 640x480
    colorSpace = 11
    fps = 5
    cam_name = "python_cam"
    cam_index = 0  # 0 for top camera, 1 for bottom camera

    try:
        # Subscribe to the camera
        cam_subscribe_id = cam_proxy.subscribeCamera(cam_name, cam_index, resolution, colorSpace, fps)

        # Capture a single frame
        frame_info = cam_proxy.getImageRemote(cam_subscribe_id)

        if frame_info is None:
            raise Exception("Failed to capture frame")

        # Extract image data
        width, height = frame_info[0], frame_info[1]
        image_data = frame_info[6]

        # Unsubscribe from the camera to free resources
        cam_proxy.unsubscribe(cam_subscribe_id)

        # Convert image data to NumPy array
        frame = np.frombuffer(image_data, dtype=np.uint8).reshape((height, width, 3))
        # cv2.imshow("pepper-top-camera-320*2x240*2", frame)
        # cv2.waitKey(1)
        
        return frame

    except Exception as e:
        print("Error capturing frame: ", e)
        return None


yaw = 0
pitch = 0
diff_yaw = 0
diff_pitch =0
counter = 0
ip = '192.168.0.37'
port = 9559
pitch_offset = -0.08
motion_proxy = ALProxy("ALMotion", ip, port)
motion_proxy.wakeUp()
cam_proxy = ALProxy("ALVideoDevice", ip, port)
postureProxy = ALProxy("ALRobotPosture", ip, port)
head_joints = ["HeadYaw", "HeadPitch"]
motion_proxy.setStiffnesses("Head", 1)
motion_proxy.setAngles(head_joints, (0,pitch_offset), 0.2)
motion_proxy.setStiffnesses("Head", 1.0)
scale_yaw = 0.012609476925444988
scale_pitch = 0.010563458684524801
current_yaw=0
current_pitch =pitch_offset

while True:
    traj = recv_array(socket)
    print('RECEIVED')
    print(traj.shape)
    traj_yaw = -traj[:,0]
    print(traj_yaw)
    traj_pitch = -traj[:,1]
    yaw,pitch = move_robot(current_yaw,current_pitch,traj_yaw,traj_pitch,scale_yaw, scale_pitch,head_joints, motion_proxy)
    current_yaw = yaw
    current_pitch = pitch
    # Show head camera image in a window
    cv2.namedWindow('Head Camera', cv2.WINDOW_AUTOSIZE)
    while True:
        frame = get_camera_frame(cam_proxy)
        if frame is not None:
            height,width,_=frame.shape
            center = (width//2,height//2)
            radius = 30
            # cv2.circle(frame,center,radius,(0,0,255),3)
            cv2.imshow('Head Camera', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            motion_proxy.setAngles(head_joints, (0,pitch_offset), 0.2)
            current_pitch = pitch_offset
            current_yaw = 0
            break
    cv2.destroyAllWindows()  # Optionally close only the head camera window if you want to keep the chest camera window open.
    # frame = get_camera_frame(cam_proxy)
    # cv2.imshow("video feed",frame)
    # cv2.waitKey(0)
    # frame_f = frame.flatten()
    # print("before:",frame_f[:15],frame_f[-15:])
    # frame_en = frame.tobytes()
    # message_de = np.frombuffer(frame_en, dtype=np.uint8)
    # print(message_de[:15],message_de[-15:])
    
    # # message = socket.recv()
    # # result = np.frombuffer(message, dtype=np.float64)  
    
    # print(result)