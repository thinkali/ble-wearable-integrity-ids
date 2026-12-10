import os as _os, sys as _sys
_ROOT=_os.path.abspath(_os.path.join(_os.path.dirname(__file__),'..'))
_sys.path.insert(0,_os.path.join(_ROOT,'src'))
DATA=_os.path.join(_ROOT,'data')+'/'
"""Prevalence-independent and overlap-aware analyses (window 20). Same models/seeds/pipeline as analyze.py.
Usage: python analyze2.py TRAIN_SEEDS OUTPREFIX"""
import sys, os, time

os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
import numpy as np, pandas as pd, tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, RepeatVector, TimeDistributed, Dense
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import roc_auc_score, average_precision_score
from load_ble_features import load_multiple_ble_csv
from ble_realistic_injection import inject_attacks
C=DATA
DEV={"charge4":["charge4.csv","charge4_a.csv","charge4_b.csv"],"charge6":["charge6.csv","charge6_a.csv"],
     "sense":["sense.csv","sense_a.csv"],"versa3":["versa3.csv"],"versalite":["versalite.csv"]}
FC=["length","direction","opcode","handle","handle_count","iat"]; SL=20
ATT=["replay","blesa_handle_spoof","notification_flood","att_fuzz"]
TSEEDS=[int(x) for x in sys.argv[1].split(',')]; OUT=sys.argv[2]; ISEEDS=[42,7,123,1,2,3,4,5,6,8]
def seqs(a): return np.array([a[i:i+SL] for i in range(len(a)-SL)])
def runs(y):
    r=[];i=0
    while i<len(y):
        if y[i]==1:
            j=i
            while j<len(y) and y[j]==1: j+=1
            r.append((i,j)); i=j
        else: i+=1
    return r
def auc(pos,neg,sp,sn):
    if len(sp)==0 or len(sn)==0: return np.nan
    y=np.r_[np.ones(len(sp)),np.zeros(len(sn))]; s=np.r_[sp,sn]; return roc_auc_score(y,s)
rows=[]
for d,fs in DEV.items():
    sess=load_multiple_ble_csv([C+f for f in fs])
    tr=pd.concat([x.iloc[:int(.7*len(x))] for x in sess],ignore_index=True)
    va=pd.concat([x.iloc[int(.7*len(x)):int(.85*len(x))] for x in sess],ignore_index=True)
    te=pd.concat([x.iloc[int(.85*len(x)):] for x in sess],ignore_index=True)
    sc=MinMaxScaler().fit(tr[FC].values)
    Xtr=seqs(sc.transform(tr[FC].values)); Xva=seqs(sc.transform(va[FC].values))
    si=int(len(te)*0.3); base=te.iloc[:si].reset_index(drop=True); ev=te.iloc[si:].reset_index(drop=True)
    Xb=seqs(sc.transform(base[FC].values))
    injs=[inject_attacks(ev,attacks=ATT,seed=s) for s in ISEEDS]
    for ts in TSEEDS:
        t0=time.time(); tf.keras.utils.set_random_seed(ts)
        i=Input(shape=(SL,6)); e=LSTM(64,activation='relu')(i); r=RepeatVector(SL)(e)
        o=TimeDistributed(Dense(6))(LSTM(64,activation='relu',return_sequences=True)(r)); m=Model(i,o); m.compile(optimizer='adam',loss='mse')
        m.fit(Xtr,Xtr,epochs=40,batch_size=32,validation_data=(Xva,Xva),verbose=0)
        pfe=lambda X:np.mean((X-m.predict(X,verbose=0))**2,axis=1)
        tg=np.percentile(pfe(Xva),99.5,axis=0); ta=np.percentile(pfe(Xb),99.5,axis=0)
        for (inj,y,lg),s in zip(injs,ISEEDS):
            X=seqs(sc.transform(inj[FC].values)); E=pfe(X); n=len(E)
            ov=np.array([y[k:k+SL].sum() for k in range(n)])      # injected packets per window
            cl=(ov==0); agg=E.mean(axis=1); mx=(E/ta).max(axis=1)
            # per-type windows
            rs=runs(y); wt=np.array(['']*n,dtype=object)
            for (a,b),l_ in zip(rs,lg):
                for k in range(max(0,a-SL+1),min(n,b)): wt[k]=l_['type']
            base_=dict(device=d,train_seed=ts,inj_seed=s)
            for nm,sc_ in (('aggregate',agg),('max_normalised',mx)):
                rows.append(dict(base_,kind='auc_all',item=nm,val=auc(None,None,sc_[~cl],sc_[cl])))
                rows.append(dict(base_,kind='auc_majority',item=nm,val=auc(None,None,sc_[ov>=11],sc_[cl])))
                rows.append(dict(base_,kind='auc_full',item=nm,val=auc(None,None,sc_[ov==SL],sc_[cl])))
                for t in ATT:
                    mk=(wt==t)
                    if mk.sum()>0: rows.append(dict(base_,kind='auc_type',item=nm+'|'+t,val=auc(None,None,sc_[mk],sc_[cl])))
                for f in (0.05,0.10):
                    thr=np.quantile(sc_[cl],1-f); rows.append(dict(base_,kind=f'tpr_at_fpr{int(f*100)}',item=nm,val=(sc_[~cl]>thr).mean()))
            for kind,thr in (('fixed',tg),('adaptive',ta)):
                al=(E>thr).any(axis=1)
                rows.append(dict(base_,kind='youden',item=kind,val=al[~cl].mean()-al[cl].mean()))
                for lo,hi,nm in ((1,5,'1-5'),(6,10,'6-10'),(11,19,'11-19'),(20,20,'20')):
                    mk=(ov>=lo)&(ov<=hi)
                    if mk.sum()>0: rows.append(dict(base_,kind='recall_by_overlap_'+kind,item=nm,val=al[mk].mean(),n=int(mk.sum())))
        print(d,'ts',ts,round(time.time()-t0),'s',flush=True)
        pd.DataFrame(rows).to_csv(OUT+'_rows.csv',index=False)
print('ALLDONE',flush=True)
