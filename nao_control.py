import sys
sys.path.append('pynaoqi-python2.7-2.8.6.23-linux64/lib/python2.7/site-packages')

from naoqi import ALProxy
import zmq
import numpy as np
import cv2

context = zmq.Context()
socket = context.socket(zmq.REQ)
socket.connect("tcp://localhost:5555")

def send_array(socket, A, flags=0, copy=True, track=False):
    """send a numpy array with metadata"""
    md = dict(
        dtype = str(A.dtype),
        shape = A.shape,
    )
    socket.send_json(md, flags|zmq.SNDMORE)
    return socket.send(A, flags, copy=copy, track=track)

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
    return A.reshape(md['shape'])

def get_camera_frame(cam_proxy):
    

    # Subscribe to the camera feed
    resolution = 1 # 640x480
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
ip = '172.20.10.2'
port = 9559
motion_proxy = ALProxy("ALMotion", ip, port)
cam_proxy = ALProxy("ALVideoDevice", ip, port)
postureProxy = ALProxy("ALRobotPosture", ip, port)

# motion_proxy.wakeUp()
# postureProxy.goToPosture("Crouch", 0.1)
motion_proxy.setStiffnesses("Head", 0.1)
# lifeProxy.setState("disabled")
# while True:
#     yaw = float(raw_input("yaw"))
#     pitch = float(raw_input('pitch'))
#     head_joints = ["HeadYaw", "HeadPitch"]
#     print(yaw,pitch)
#     try:
#         motion_proxy.setAngles(head_joints, [yaw, pitch], 0.2)
#     except Exception as e:
#         print(e)
while counter<100000:
    frame = get_camera_frame(cam_proxy)
    # frame_f = frame.flatten()
    # print("before:",frame_f[:15],frame_f[-15:])
    # frame_en = frame.tobytes()
    # message_de = np.frombuffer(frame_en, dtype=np.uint8)
    # print(message_de[:15],message_de[-15:])
    send_array(socket,frame)
    # message = socket.recv()
    # result = np.frombuffer(message, dtype=np.float64)  
    result = recv_array(socket)
    print(result)
    smooth_factor = 0.9
    diff_yaw = (float(result[0])*smooth_factor +(1-smooth_factor)*diff_yaw) 
    # if diff_yaw>=0:
    #     diff_yaw = diff_yaw*10
    # else:
    #     diff_yaw = diff_yaw/2
    diff_pitch = (float(result[1])*smooth_factor +(1-smooth_factor)*diff_pitch)
    if abs(diff_yaw )<0.02:
        diff_yaw = 0
    if abs(diff_pitch)<0.01:
        diff_pitch =0
    print(diff_yaw,diff_pitch)
    head_joints = ["HeadYaw", "HeadPitch"]
    counter+=1
    # if counter%10==0 or yaw==-1:
    #     i =-i
    # yaw += i
    yaw += diff_yaw
    pitch += diff_pitch
    yaw = max(min(0.3,yaw),-0.3)
    pitch = max(min(0.6,pitch),0.4)
    print(yaw,pitch)
    motion_proxy.setAngles(head_joints, (yaw,pitch), 0.1)