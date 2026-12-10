import os as _os, sys as _sys
_ROOT=_os.path.abspath(_os.path.join(_os.path.dirname(__file__),'..'))
_sys.path.insert(0,_os.path.join(_ROOT,'src'))
DATA=_os.path.join(_ROOT,'data')+'/'
import sys, os, json, time

os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
import numpy as np, pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, RepeatVector, TimeDistributed, Dense
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
from load_ble_features import load_multiple_ble_csv
from ble_realistic_injection import inject_attacks, sequence_labels
C=DATA
DEV={"charge6":["charge6.csv","charge6_a.csv"],"versalite":["versalite.csv"],"sense":["sense.csv","sense_a.csv"],
     "charge4":["charge4.csv","charge4_a.csv","charge4_b.csv"],"versa3":["versa3.csv"]}
FC=["length","direction","opcode","handle","handle_count","iat"]; SL=20
ATT=["replay","blesa_handle_spoof","notification_flood","att_fuzz"]
TSEEDS=[int(x) for x in sys.argv[1].split(',')]; ISEEDS=[42,7,123,1,2,3,4,5,6,8]
OUT=sys.argv[2]
def seqs(a): return np.array([a[i:i+SL] for i in range(len(a)-SL)])
def pf_err(X,R): return np.mean((X-R)**2,axis=1)
rows=[]; det=[]
def add(d,ts,s,m,sy,p):
    p=p.astype(int); tn,fp,fn,tp=confusion_matrix(sy,p,labels=[0,1]).ravel()
    rows.append(dict(device=d,train_seed=ts,inj_seed=s,method=m,P=precision_score(sy,p,zero_division=0),R=recall_score(sy,p,zero_division=0),
      F1=f1_score(sy,p,zero_division=0),FPR=fp/max(fp+tn,1),n_clean_win=int(tn+fp),n_att_win=int(tp+fn)))
for d,fs in DEV.items():
    sess=load_multiple_ble_csv([C+f for f in fs])
    tr=pd.concat([x.iloc[:int(.7*len(x))] for x in sess],ignore_index=True)
    va=pd.concat([x.iloc[int(.7*len(x)):int(.85*len(x))] for x in sess],ignore_index=True)
    te=pd.concat([x.iloc[int(.85*len(x)):] for x in sess],ignore_index=True)
    sc=MinMaxScaler().fit(tr[FC].values)
    Xtr=seqs(sc.transform(tr[FC].values)); Xva=seqs(sc.transform(va[FC].values))
    si=int(len(te)*0.3); base=te.iloc[:si].reset_index(drop=True); ev=te.iloc[si:].reset_index(drop=True)
    Xb=seqs(sc.transform(base[FC].values))
    pca=PCA(n_components=0.95).fit(Xb.reshape(len(Xb),-1))
    pe=lambda X:(lambda f:np.mean((f-pca.inverse_transform(pca.transform(f)))**2,axis=1))(X.reshape(len(X),-1))
    pth=np.percentile(pe(Xb),99.5)
    iso=IsolationForest(contamination=0.05,random_state=42).fit(Xb.reshape(len(Xb),-1))
    svm=OneClassSVM(nu=0.05,kernel='rbf',gamma='scale').fit(Xb.reshape(len(Xb),-1))
    ith=np.percentile(-iso.score_samples(Xb.reshape(len(Xb),-1)),99.5); sth=np.percentile(-svm.decision_function(Xb.reshape(len(Xb),-1)),99.5)
    injs=[inject_attacks(ev,attacks=ATT,seed=s) for s in ISEEDS]
    for ts in TSEEDS:
        t0=time.time(); tf.keras.utils.set_random_seed(ts)
        i=Input(shape=(SL,6)); e=LSTM(64,activation='relu')(i); r=RepeatVector(SL)(e)
        o=TimeDistributed(Dense(6))(LSTM(64,activation='relu',return_sequences=True)(r)); m=Model(i,o); m.compile(optimizer='adam',loss='mse')
        m.fit(Xtr,Xtr,epochs=40,batch_size=32,validation_data=(Xva,Xva),verbose=0)
        Rv=m.predict(Xva,verbose=0); gagg=np.percentile(np.mean((Xva-Rv)**2,axis=(1,2)),99.5); gft=np.percentile(pf_err(Xva,Rv),99.5,axis=0)
        Rb=m.predict(Xb,verbose=0); aagg=np.percentile(np.mean((Xb-Rb)**2,axis=(1,2)),99.5); aft=np.percentile(pf_err(Xb,Rb),99.5,axis=0)
        for (inj,y,log),s in zip(injs,ISEEDS):
            sy=sequence_labels(y,seq_len=SL,mode="any"); X=seqs(sc.transform(inj[FC].values)); R=m.predict(X,verbose=0)
            pf=pf_err(X,R); ag=np.mean((X-R)**2,axis=(1,2))
            exc_a=pf>aft
            add(d,ts,s,'LSTM_adaptive_anyfeature',sy,exc_a.any(axis=1))
            add(d,ts,s,'LSTM_adaptive_2features',sy,exc_a.sum(axis=1)>=2)
            a=exc_a.any(axis=1).astype(int); add(d,ts,s,'LSTM_adaptive_debounce2',sy,np.r_[0,a[1:]&a[:-1]])
            add(d,ts,s,'LSTM_global_anyfeature',sy,(pf>gft).any(axis=1))
            add(d,ts,s,'LSTM_adaptive_aggregate',sy,ag>aagg); add(d,ts,s,'LSTM_global_aggregate',sy,ag>gagg)
            if ts==TSEEDS[0]:
                Xf=X.reshape(len(X),-1)
                add(d,'-',s,'PCA_adaptive',sy,pe(X)>pth); add(d,'-',s,'IsolationForest_adaptive',sy,-iso.score_samples(Xf)>ith); add(d,'-',s,'OneClassSVM_adaptive',sy,-svm.decision_function(Xf)>sth)
            ru=[];st=None
            for k,v in enumerate(y):
                if v and st is None: st=k
                if (not v) and st is not None: ru.append((st,k)); st=None
            if st is not None: ru.append((st,len(y)))
            det.append(dict(device=d,train_seed=ts,inj_seed=s,n_blocks=len(ru),detected=sum(int(a[max(0,x-SL+1):min(len(a)-1,z-1)+1].any()) for x,z in ru),attacks=[e_.get('attack',e_.get('name','?')) for e_ in log]))
        print(d,'train_seed',ts,'done',round(time.time()-t0),'s',flush=True)
        pd.DataFrame(rows).to_csv(OUT+'_results.csv',index=False); json.dump(det,open(OUT+'_det.json','w'),default=str)
print('ALLDONE',flush=True)
