import sys; sys.path.insert(0,"/tmp/claude-0/s/293594638393/scratchpad/work")
import cv2, numpy as np
from lm import landmarks
U="/root/.claude/uploads/8149470b-dae1-5b5a-add3-c6be6b02ac47/"
OUT=sys.argv[1]
base=cv2.imread(U+"eb71e458-image.png"); res=base.copy(); H,W=base.shape[:2]
pairs=[("b134cff8",(320,330,580,660)),("5001f9a5",(480,360,760,700)),("a5fc7963",(680,360,860,680)),("f58c6fd3",(850,360,1000,660)),("33528187",(990,360,1199,660))]
OVAL=[10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109]
# stable points: eye corners, brows, nose, mouth, chin, jaw
ALIGN=[33,133,362,263,70,105,336,300,1,4,6,168,195,61,291,0,17,152,234,454,93,323,58,288,199,175]
def pick(L):
    return max(L,key=lambda p:np.ptp(p[:,0]))
masks_dbg=[]
for name,box in pairs:
    src=cv2.imread(U+name+"-image.png")
    ps=pick(landmarks(src)); pt=pick(landmarks(base,box))
    A,_=cv2.estimateAffine2D(ps[ALIGN],pt[ALIGN],method=cv2.LMEDS)
    # warp source down to poster scale (area interpolation via pre-blur to avoid aliasing)
    sc=np.sqrt(abs(np.linalg.det(A[:,:2])))
    k=int(1/sc/2)*2+1
    srcb=cv2.GaussianBlur(src,(k,k),0.45/sc) if k>1 else src
    warped=cv2.warpAffine(srcb,A,(W,H),flags=cv2.INTER_AREA,borderMode=cv2.BORDER_REFLECT)
    psw=ps@A[:,:2].T+A[:,2]
    # mask: inner face region (inset oval, top capped just above brows), intersection of both faces
    def inner(p,inset):
        c=p[[1,6,168]].mean(0); o=p[OVAL]; o=c+(o-c)*(1-inset)
        browtop=p[[70,105,107,336,334,300]][:,1].min()
        o[:,1]=np.maximum(o[:,1],browtop-0.10*(p[152,1]-browtop))
        return o.astype(np.int32)
    m=np.zeros((H,W),np.uint8)
    cv2.fillConvexPoly(m,cv2.convexHull(inner(pt,0.06)),255)
    m2=np.zeros_like(m); cv2.fillConvexPoly(m2,cv2.convexHull(inner(psw,0.06)),255)
    m=cv2.bitwise_and(m,m2)
    # protect hair strands crossing face edges: exclude dark low-saturation-skin pixels in outer ring
    ring=cv2.subtract(m,cv2.erode(m,np.ones((15,15),np.uint8)))
    lab=cv2.cvtColor(base,cv2.COLOR_BGR2LAB).astype(np.float32)
    skinL=np.median(lab[...,0][cv2.erode(m,np.ones((15,15),np.uint8))>0])
    hair=((lab[...,0]<skinL-38)&(ring>0)).astype(np.uint8)*255
    hair=cv2.dilate(hair,np.ones((3,3),np.uint8))
    m=cv2.subtract(m,hair); m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    # color correction: LAB mean/std transfer within mask
    inm=cv2.erode(m,np.ones((5,5),np.uint8))>0
    ls=cv2.cvtColor(warped,cv2.COLOR_BGR2LAB).astype(np.float32)
    for c in range(3):
        a,b=ls[...,c][inm],lab[...,c][inm]
        s=np.clip(b.std()/(a.std()+1e-6),0.7,1.3)
        ls[...,c]=(ls[...,c]-a.mean())*s+b.mean()
    warped=cv2.cvtColor(np.clip(ls,0,255).astype(np.uint8),cv2.COLOR_LAB2BGR)
    # seamlessClone
    x,y,w,h=cv2.boundingRect(m); center=(x+w//2,y+h//2)
    cloned=cv2.seamlessClone(warped,res,m,center,cv2.NORMAL_CLONE)
    # feathered alpha strictly inside mask -> pixels outside mask stay identical
    alpha=cv2.GaussianBlur(cv2.erode(m,np.ones((5,5),np.uint8)),(0,0),2.0).astype(np.float32)/255
    alpha[m==0]=0; alpha=alpha[...,None]
    res=np.clip(cloned*alpha+res*(1-alpha)+0.5,0,255).astype(np.uint8)
    masks_dbg.append(m)
    print(name,"scale",round(sc,4))
cv2.imwrite(OUT,res,[cv2.IMWRITE_PNG_COMPRESSION,3])
allm=np.max(masks_dbg,0)
diff=np.any(res!=base,axis=2)
print("changed px",diff.sum(),"outside mask",(diff&(allm==0)).sum(),"size",res.shape)
crop=np.hstack([base[380:600,380:1160],res[380:600,380:1160]])
cv2.imwrite(OUT.replace(".png","_cmp.png"),cv2.resize(np.vstack([base[380:600,380:1160],res[380:600,380:1160]]),None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC))
