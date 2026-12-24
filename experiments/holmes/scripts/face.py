exec(open('measure').read().split('def measure')[0])
import sys
k=sys.argv[1]
v=cv2.VideoCapture('wsj.mkv' if k=='w' else 'c.mkv')
opts=vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model)),running_mode=vision.RunningMode.VIDEO,num_faces=1,output_face_blendshapes=True)
rows=[]
fps=v.get(cv2.CAP_PROP_FPS)
with vision.FaceLandmarker.create_from_options(opts) as tracker:
 i=0
 while v.grab():
    i+=1
    if i%3: continue
    t=(i-1)/fps
    if k=='c' and t<75:continue
    fr=v.retrieve()[1]
    frame=cv2.cvtColor(fr,cv2.COLOR_BGR2RGB)
    det=tracker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=frame),round(t*1000))
    d=dict(t=t)
    if det.face_landmarks and det.face_blendshapes:
        p=np.array([[a.x,a.y] for a in det.face_landmarks[0]])
        d.update(x=p[:,0].mean(),y=p[:,1].mean(),width=np.ptp(p[:,0]),turn=(p[1,0]-p[[33,263],0].mean())/max(.001,abs(p[33,0]-p[263,0])))
        z={b.category_name:b.score for b in det.face_blendshapes[0]}
        for key in ['mouthSmile','mouthPress','eyeBlink','browDown','eyeLookDown','browOuterUp','mouthFrown']:
            d[key]=np.mean([z[key+j] for j in ('Left','Right')])
        d['jawOpen']=z['jawOpen']
    rows.append(d)
    if i%600==0:pd.DataFrame(rows).to_csv(k+'face.csv',index=False)
pd.DataFrame(rows).to_csv(k+'face.csv',index=False)
