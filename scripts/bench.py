import os as _os, sys as _sys
_ROOT=_os.path.abspath(_os.path.join(_os.path.dirname(__file__),'..'))
_sys.path.insert(0,_os.path.join(_ROOT,'src'))
DATA=_os.path.join(_ROOT,'data')+'/'
import os, sys, time, json, resource
os.environ['TF_CPP_MIN_LOG_LEVEL']='3'

import numpy as np, pandas as pd, psutil, tensorflow as tf
from sklearn.decomposition import PCA
M=DATA
dev=['charge4','charge6','sense','versa3','versalite']
proc=psutil.Process()
out={'cpu_count':os.cpu_count(),'tf':tf.__version__}
rss0=proc.memory_info().rss/2**20
res=[]
for d in dev:
    f=M+f'ble_lstm_model_{d}.keras'
    if os.path.exists(f): m=tf.keras.models.load_model(f,compile=False)
    else:  # untrained copy of the same architecture: timing does not depend on the weights
        from tensorflow.keras.models import Model
        from tensorflow.keras.layers import Input, LSTM, RepeatVector, TimeDistributed, Dense
        i=Input(shape=(20,6)); e=LSTM(64,activation='relu')(i); r=RepeatVector(20)(e)
        m=Model(i,TimeDistributed(Dense(6))(LSTM(64,activation='relu',return_sequences=True)(r)))
    X=np.random.rand(2000,20,6).astype('float32')
    m.predict(X[:1],verbose=0)  # warm-up
    # single-window latency via direct call (streaming use)
    f1=tf.function(lambda x:m(x,training=False)); f1(X[:1])
    t=[]
    for i in range(500):
        s=time.perf_counter(); f1(X[i:i+1]).numpy(); t.append((time.perf_counter()-s)*1000)
    # batch throughput (calibration-like batch of 123 windows, and 2000)
    s=time.perf_counter(); m.predict(X[:123],verbose=0,batch_size=123); b123=(time.perf_counter()-s)*1000
    s=time.perf_counter(); m.predict(X,verbose=0,batch_size=256); b2000=time.perf_counter()-s
    res.append(dict(device=d,params=int(m.count_params()),file_kb=round(os.path.getsize(f)/1024,1),
        lat_median_ms=round(float(np.median(t)),2),lat_p95_ms=round(float(np.percentile(t,95)),2),lat_max_ms=round(float(max(t)),2),
        calib_123_windows_ms=round(b123,1),windows_per_s_batch=round(2000/b2000)))
out['models']=res
out['rss_mb_after_loading_all']=round(proc.memory_info().rss/2**20,0); out['rss_mb_before']=round(rss0,0)
# packet rate in the real data
C=DATA
from load_ble_features import load_multiple_ble_csv
rate={}
for d,fs in {"charge6":["charge6.csv","charge6_a.csv"],"versalite":["versalite.csv"],"sense":["sense.csv","sense_a.csv"],"charge4":["charge4.csv","charge4_a.csv","charge4_b.csv"],"versa3":["versa3.csv"]}.items():
    s=load_multiple_ble_csv([C+f for f in fs]); iat=np.concatenate([x['iat'].values[1:] for x in s]); iat=iat[iat>0]
    rate[d]=dict(median_iat_ms=round(float(np.median(iat))*1000,2),p1_iat_ms=round(float(np.percentile(iat,1))*1000,3),min_iat_ms=round(float(iat.min())*1000,3))
out['packet_gaps']=rate
json.dump(out,open(_os.path.join(_ROOT,'results','revision','bench_results.json'),'w'),indent=1); print(json.dumps(out,indent=1))
