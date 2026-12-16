import cv2, numpy as np, mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions
M="/tmp/claude-0/s/293594638393/scratchpad/models/face_landmarker.task"
_fl=vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=M),num_faces=3,min_face_detection_confidence=0.2,min_face_presence_confidence=0.2))
def landmarks(img, box=None, scale=1.0):
    x0,y0=0,0
    if box: x0,y0,x1,y1=box; img=img[y0:y1,x0:x1]
    im=cv2.resize(img,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC) if scale!=1 else img
    r=_fl.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))))
    out=[]
    for f in r.face_landmarks:
        p=np.array([[l.x*im.shape[1],l.y*im.shape[0]] for l in f])/scale+[x0,y0]; out.append(p)
    return out
