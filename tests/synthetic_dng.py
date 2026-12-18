import struct
import numpy as np
import cv2


def save_dng(path, pixels):
    """Uncompressed synthetic Bayer RGGB test frame, no EXIF thumbnails."""
    h,w = pixels.shape
    tags = {}
    def add(k, typ, vals):
        if typ==2:
            body=vals.encode()+b'\0'
            n=len(body)
        else:
            if isinstance(vals,int): vals=[vals]
            n=len(vals)//(2 if typ in (5,10) else 1)
            body=struct.pack('<'+str(len(vals))+{1:'B',3:'H',4:'I',5:'I',10:'i'}[typ],*vals)
        tags[k]=(typ,n,body)
    for k,v in [(256,w),(257,h),(273,0),(278,h),(279,pixels.nbytes),(50717,4095)]: add(k,4,v)
    for k,v in [(258,16),(259,1),(262,32803),(274,1),(277,1),(284,1),(33421,[2,2]),(50714,64),(50778,21)]: add(k,3,v)
    for k,v in [(271,'Synthetic'),(272,'Test CFA'),(50708,'Synthetic Test CFA')]: add(k,2,v)
    add(33422,1,[0,1,1,2])
    add(50706,1,[1,4,0,0])
    add(50707,1,[1,1,0,0])
    add(50721,10,[3240454,1000000,-1537139,1000000,-498531,1000000,-969266,1000000,1876011,1000000,41556,1000000,55643,1000000,-204026,1000000,1057225,1000000])
    add(50728,5,[1,1,1,1,1,1])
    extra=bytearray()
    head=bytearray(b'II*\0\x08\0\0\0'+struct.pack('<H',len(tags)))
    offset=8+2+12*len(tags)+4
    for k,(typ,n,body) in sorted(tags.items()):
        head.extend(struct.pack('<HHI',k,typ,n))
        if k==273: pos=len(head)
        if len(body)>4:
            head.extend(struct.pack('<I',offset+len(extra)))
            extra.extend(body)
            if len(extra)%2: extra.append(0)
        else: head.extend(body.ljust(4,b'\0'))
    struct.pack_into('<I',head,pos,offset+len(extra))
    path.write_bytes(head+b'\0'*4+extra+pixels.tobytes())


def generate(folder,n=12,pan=0):
    folder.mkdir(exist_ok=True)
    h,w=432,768
    rng=np.random.default_rng(193)
    base=cv2.GaussianBlur(rng.uniform(60,1750,(h,w)).astype('f'),(5,5),1.1)
    for j in range(160):
        cv2.circle(base,tuple(map(int,rng.integers([w,h]))),int(rng.integers(1,14)),int(rng.integers(75,1500)),-1)
    gain=np.tile([[1.50,1],[1,.47]],(h//2,w//2))
    for i in range(n):
        image=np.roll(base, i*pan + [0,2,-1,1][i%4], axis=1)
        image=image*gain*([.97,1.03][i%2])
        save_dng(folder/f'Frame{i+1}.DNG',np.uint16(image+64))
