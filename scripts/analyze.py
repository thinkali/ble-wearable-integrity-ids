import os as _os, sys as _sys
_ROOT=_os.path.abspath(_os.path.join(_os.path.dirname(__file__),'..'))
_sys.path.insert(0,_os.path.join(_ROOT,'src'))
DATA=_os.path.join(_ROOT,'data')+'/'
"""Paper 1 extra analyses. Same pipeline as Paper 1 (per-device LSTM autoencoder, 40 epochs, batch 32, per-feature 99.5th-percentile thresholds,
fixed = validation windows, session-adaptive = first 30% of held-out clean test), but records WHICH attack and WHICH feature raised each alarm.
Usage: python analyze.py WINDOW TRAIN_SEEDS OUTPREFIX"""
import sys, os, time

os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
import numpy as np, pandas as pd, tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, RepeatVector, TimeDistributed, Dense
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import roc_auc_score, average_precision_score
from load_ble_features import load_multiple_ble_csv
from ble_realistic_injection import inject_attacks, sequence_labels
C=DATA
DEV={"charge4":["charge4.csv","charge4_a.csv","charge4_b.csv"],"charge6":["charge6.csv","charge6_a.csv"],
     "sense":["sense.csv","sense_a.csv"],"versa3":["versa3.csv"],"versalite":["versalite.csv"]}
FC=["length","direction","opcode","handle","handle_count","iat"]
ATT=["replay","blesa_handle_spoof","notification_flood","att_fuzz"]
SL=int(sys.argv[1]); TSEEDS=[int(x) for x in sys.argv[2].split(',')]; OUT=sys.argv[3]
ISEEDS=[42,7,123,1,2,3,4,5,6,8]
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
def window_types(y,log,n):
    rs=runs(y); wt=np.array(['']*n,dtype=object)
    for (a,b),lg in zip(rs,log):
        for i in range(max(0,a-SL+1),min(n,b)): wt[i]=lg['type']
    return wt,rs
rows=[]; ex={}
for d,fs in DEV.items():
    sess=load_multiple_ble_csv([C+f for f in fs])
    tr=pd.concat([x.iloc[:int(.7*len(x))] for x in sess],ignore_index=True)
    va=pd.concat([x.iloc[int(.7*len(x)):int(.85*len(x))] for x in sess],ignore_index=True)
    te=pd.concat([x.iloc[int(.85*len(x)):] for x in sess],ignore_index=True)
    sc=MinMaxScaler().fit(tr[FC].values)
    Xtr=seqs(sc.transform(tr[FC].values)); Xva=seqs(sc.transform(va[FC].values))
    si=int(len(te)*0.3); base=te.iloc[:si].reset_index(drop=True); ev=te.iloc[si:].reset_index(drop=True)
    Xb=seqs(sc.transform(base[FC].values))
    if len(Xb)<3 or len(Xtr)<10: print(d,'too short for window',SL,len(Xb),len(Xtr),flush=True); continue
    injs=[inject_attacks(ev,attacks=ATT,seed=s) for s in ISEEDS]
    EX=[seqs(sc.transform(inj[FC].values)) for inj,y,l in injs]
    EY=[sequence_labels(y,seq_len=SL,mode='any') for inj,y,l in injs]
    WT=[window_types(y,l,len(ey)) for (inj,y,l),ey in zip(injs,EY)]
    for ts in TSEEDS:
        t0=time.time(); tf.keras.utils.set_random_seed(ts)
        i=Input(shape=(SL,6)); e=LSTM(64,activation='relu')(i); r=RepeatVector(SL)(e)
        o=TimeDistributed(Dense(6))(LSTM(64,activation='relu',return_sequences=True)(r)); m=Model(i,o); m.compile(optimizer='adam',loss='mse')
        m.fit(Xtr,Xtr,epochs=40,batch_size=32,validation_data=(Xva,Xva),verbose=0)
        pfe=lambda X:np.mean((X-m.predict(X,verbose=0))**2,axis=1)
        tg=np.percentile(pfe(Xva),99.5,axis=0); ta=np.percentile(pfe(Xb),99.5,axis=0)
        for k,(X,y,s,(wt,rs),(inj,yy,lg)) in enumerate(zip(EX,EY,ISEEDS,WT,injs)):
            E=pfe(X); agg=E.mean(axis=1)
            for kind,thr in (('fixed',tg),('adaptive',ta)):
                ex_=E>thr; al=ex_.any(axis=1)
                tp=(al&(y==1)).sum(); fp=(al&(y==0)).sum(); fn=((~al)&(y==1)).sum(); tn=((~al)&(y==0)).sum()
                P=tp/max(tp+fp,1); R=tp/max(tp+fn,1); F1=2*P*R/max(P+R,1e-12)
                rows.append(dict(win=SL,device=d,train_seed=ts,inj_seed=s,thr=kind,level='overall',item='all',P=P,R=R,F1=F1,FPR=fp/max(fp+tn,1),n_win=len(y),n_pos=int(y.sum())))
                for t in ATT:
                    mk=(wt==t)
                    if mk.sum()==0: continue
                    rows.append(dict(win=SL,device=d,train_seed=ts,inj_seed=s,thr=kind,level='attack',item=t,R=al[mk].mean(),n_pos=int(mk.sum()),
                        **{('f_'+f):ex_[mk][:,j].mean() for j,f in enumerate(FC)},
                        **{('only_'+f):((ex_[mk].sum(axis=1)==1)&ex_[mk][:,j]).mean() for j,f in enumerate(FC)}))
                    # block-level detection
                for (a,b),l_ in zip(rs,lg):
                    lo=max(0,a-SL+1); hi=min(len(al),b)
                    rows.append(dict(win=SL,device=d,train_seed=ts,inj_seed=s,thr=kind,level='block',item=l_['type'],R=float(al[lo:hi].any())))
                cl=(y==0)
                rows.append(dict(win=SL,device=d,train_seed=ts,inj_seed=s,thr=kind,level='clean_feature_FPR',item='all',**{('f_'+f):ex_[cl][:,j].mean() for j,f in enumerate(FC)}))
            # threshold-free scores
            nm=(E/ta)
            rows.append(dict(win=SL,device=d,train_seed=ts,inj_seed=s,thr='none',level='auc',item='aggregate',AUROC=roc_auc_score(y,agg),AUPRC=average_precision_score(y,agg)))
            rows.append(dict(win=SL,device=d,train_seed=ts,inj_seed=s,thr='none',level='auc',item='max_normalised',AUROC=roc_auc_score(y,nm.max(axis=1)),AUPRC=average_precision_score(y,nm.max(axis=1))))
            if SL==20 and ts==1 and s==42: ex[d]=dict(E=E,agg=agg,y=y,wt=wt.astype(str),ta=ta,tg=tg)
        print(d,'ts',ts,round(time.time()-t0),'s',flush=True)
        pd.DataFrame(rows).to_csv(OUT+'_rows.csv',index=False)
        if ex: np.savez(OUT+'_example.npz',**{f'{d}__{k}':v for d,dd in ex.items() for k,v in dd.items()})
print('ALLDONE',flush=True)
