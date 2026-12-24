import numpy as np
from scipy.signal import correlate
from scipy.io.wavfile import read
for k,name in zip('wc',['WSJ','CNBC']):
 x=read(k+'.wav')[1].astype(float); y=read('measurements/'+name+'.wav')[1].astype(float)
 print(k,len(x)/16000)
 for i in [0,1,2,3]:
    a=y[i*16000:i*16000+14000]
    c=correlate(x,a,'valid')
    j=np.argmax(abs(c))
    print(j/16000-i,round(c[j]/np.linalg.norm(a)/np.linalg.norm(x[j:j+len(a)]),3))
