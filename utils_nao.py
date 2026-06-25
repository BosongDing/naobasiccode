
import numpy as np
import zmq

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
    """Receive a numpy array"""
    md = socket.recv_json(flags=flags)  # Blocks until a message is received
    msg = socket.recv(flags=flags, copy=copy, track=track)
    buf = memoryview(msg)
    if hasattr(buf, 'tobytes'):
        buf = buf.tobytes()
    A = np.frombuffer(buf, dtype=md['dtype'])
    socket.send("ack")
    return A.reshape(md['shape'])
