import os as _os, sys as _sys
_ROOT=_os.path.abspath(_os.path.join(_os.path.dirname(__file__),'..'))
_sys.path.insert(0,_os.path.join(_ROOT,'src'))
DATA=_os.path.join(_ROOT,'data')+'/'
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#555','axes.labelcolor':'#222','xtick.color':'#333','ytick.color':'#333'})
B='#0072B2';O='#D55E00';G='#7a7a7a';Gr='#009E73';LB='#dbe9f4'
NAMES={'charge4':'Charge 4','charge6':'Charge 6','sense':'Sense','versa3':'Versa 3','versalite':'Versa Lite'}
DEV=list(NAMES)
# ---------- Fig 1 framework
def box(ax,x,y,w,h,t,fc=LB,ec=B,fs=8.5,bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.02,rounding_size=0.08',fc=fc,ec=ec,lw=1.2))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,fontweight='bold' if bold else 'normal',wrap=True)
def arr(ax,x1,y1,x2,y2,c='#333',ls='-'):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=11,color=c,lw=1.3,ls=ls))
fig,ax=plt.subplots(figsize=(7.2,5.6)); ax.set_xlim(0,12); ax.set_ylim(0,9.6); ax.axis('off')
ax.text(0.1,9.3,'a  Where the monitor sits',fontweight='bold',fontsize=10)
box(ax,0.2,7.3,2.4,1.3,'Wearable\n(e.g. Fitbit)',fc='#f3f3f3',ec=G)
box(ax,4.0,7.3,4.0,1.3,'Phone\nhealth app + Bluetooth\nmonitor (the proposed IDS)',fc=LB,ec=B,bold=True)
box(ax,9.4,7.3,2.4,1.3,'Cloud / clinician',fc='#f3f3f3',ec=G)
arr(ax,2.6,7.95,4.0,7.95); arr(ax,8.0,7.95,9.4,7.95)
ax.text(3.45,8.2,'BLE link\n(ATT/GATT)',ha='center',fontsize=7.5,color='#333')
ax.text(8.55,8.2,'internet',ha='center',fontsize=7.5,color='#333')
ax.text(2.9,6.75,'attacker can inject, replay,\nspoof or flood here',ha='right',va='center',fontsize=7.5,color=O)
arr(ax,3.45,6.6,3.45,7.55,c=O,ls='--')
ax.text(6,6.0,'The monitor reads packet size, direction, operation, attribute and timing. The load stays on the phone, none on the watch.',ha='center',fontsize=7.8,color='#333')
ax.text(0.1,5.2,'b  What the monitor does with each packet',fontweight='bold',fontsize=10)
xs=[0.2,2.5,4.8,7.1,9.4]; labs=['1  Describe\neach packet\n(6 numbers)','2  Group into\nwindows of\n20 packets','3  LSTM learns\nnormal traffic\nof this device','4  Error per\nfeature =\nhow unusual','5  Alarm if any\nfeature error\nexceeds its limit']
for x,l in zip(xs,labs): box(ax,x,2.8,2.2,1.9,l,fs=8)
for i in range(4): arr(ax,xs[i]+2.2,3.75,xs[i+1],3.75)
ax.text(1.3,2.5,'length, direction, opcode,\nhandle, handle count,\ntime since last packet',ha='center',va='top',fontsize=7.2,color='#333')
ax.text(5.9,2.5,'trained on normal traffic only;\nno attack examples needed',ha='center',va='top',fontsize=7.2,color='#333')
ax.text(10.5,2.5,'limits re-set from a short\nclean stretch at session start',ha='center',va='top',fontsize=7.2,color='#333')
ax.text(0.1,1.1,'"Data integrity" here means: is the traffic arriving at the phone still the normal conversation of this device?\nIt is not a cryptographic check, and the monitor never reads sensor values.',fontsize=8,color='#222',va='top')
fig.savefig(_os.path.join(_ROOT,'figures','Figure1.png'),dpi=300,bbox_inches='tight'); plt.close()
# ---------- Fig 2 development path
st=['Crude\nattacks','Aggregate\nlimit\n(valid attacks)','Per-feature\nlimits,\nfixed','Per-feature\nlimits,\nsession-adaptive']
F1=[0.87,0.42,0.57,0.67]; R=[1.00,0.40,0.53,0.72]; FP=[0.43,0.0,0.23,0.43]
fig,ax=plt.subplots(figsize=(7.2,3.6)); x=np.arange(4); w=.27
ax.bar(x-w,F1,w,color=B,label='F1'); ax.bar(x,R,w,color=Gr,label='Recall')
ax.bar(x+w,[0.43,np.nan,0.23,0.43],w,color=O,label='False-alarm rate')
ax.axhline(0.72,color='#333',ls='--',lw=1); ax.text(1.5,0.735,'F1 of flagging every window (0.72)',ha='center',fontsize=8)
for i,(f,r) in enumerate(zip(F1,R)): ax.text(i-w,f+.015,f'{f:.2f}',ha='center',fontsize=7.5); ax.text(i,r+.015,f'{r:.2f}',ha='center',fontsize=7.5)
ax.text(1+w,0.02,'not\nmeasured',ha='center',fontsize=6.5,color=G)
ax.text(3+w,.445,'0.43',ha='center',fontsize=7.5); ax.text(2+w,.245,'0.23',ha='center',fontsize=7.5); ax.text(0+w,.445,'0.43',ha='center',fontsize=7.5)
ax.set_xticks(x); ax.set_xticklabels(st); ax.set_ylim(0,1.12); ax.set_ylabel('Mean over five devices'); ax.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,1.12))
fig.savefig(_os.path.join(_ROOT,'figures','Figure2.png'),dpi=300,bbox_inches='tight'); plt.close()
# ---------- Fig 3 example traces
z=np.load(_os.path.join(_ROOT,'results','revision','main20_example.npz'),allow_pickle=True)
fig,axs=plt.subplots(2,1,figsize=(7.2,4.8),sharex=False)
for ax,d in zip(axs,['versa3','charge4']):
    E=z[d+'__E'];ta=z[d+'__ta'];y=z[d+'__y'];n=len(E)
    # window label: any injected packet
    yw=np.array([y[k:k+20].max() if len(y)>=k+20 else 0 for k in range(n)]) if len(y)>n else y[:n]
    s=(E/ta).max(axis=1); a=E.mean(axis=1)/ (E.mean(axis=1)[yw==0].max() if (yw==0).any() else 1)
    ax.fill_between(range(n),0,1,where=yw[:n]==1,color=O,alpha=.15,transform=ax.get_xaxis_transform(),lw=0,label='windows containing an injected packet')
    ax.plot(s,color=B,lw=1.1,label='largest feature error ÷ its limit'); ax.axhline(1,color='#222',ls='--',lw=1,label='alarm limit')
    ax.set_yscale('log'); ax.set_ylabel('Error ÷ limit (log)'); ax.set_title(NAMES[d],loc='left',fontsize=9,fontweight='bold')
axs[1].set_xlabel('Window number (each window = 20 packets, advancing one packet)'); axs[0].legend(frameon=False,fontsize=7.5,ncol=3,loc='upper center',bbox_to_anchor=(.5,1.5))
fig.tight_layout(); fig.savefig(_os.path.join(_ROOT,'figures','Figure3.png'),dpi=300,bbox_inches='tight'); plt.close()
# ---------- Fig 4 per device
Fa=[.725,.686,.264,.765,.887];Ff=[.305,.346,.562,.748,.889];FA=[.811,.672,.659,.642,.811]
Ra=[.706,.876,.167,.862,.997];Pa=[.518,.696,.045,.357,.540]
fig,axs=plt.subplots(1,2,figsize=(7.2,3.4)); x=np.arange(5);w=.36
ax=axs[0]; ax.bar(x-w/2,Ff,w,color=G,label='Fixed limits'); ax.bar(x+w/2,Fa,w,color=B,label='Session-adaptive')
ax.scatter(x,FA,marker='D',color='k',zorder=5,s=22,label='Flag every window')
ax.set_xticks(x);ax.set_xticklabels([NAMES[d] for d in DEV],rotation=25,ha='right');ax.set_ylabel('F1');ax.set_ylim(0,1.05);ax.legend(frameon=False,fontsize=7,loc='upper center',ncol=3,bbox_to_anchor=(.5,1.17),columnspacing=.8,handletextpad=.3)
ax=axs[1]; ax.bar(x-w/2,Ra,w,color=Gr,label='Recall'); ax.bar(x+w/2,Pa,w,color=O,label='False-alarm rate')
ax.set_xticks(x);ax.set_xticklabels([NAMES[d] for d in DEV],rotation=25,ha='right');ax.set_ylim(0,1.05);ax.legend(frameon=False,fontsize=7.5,loc='upper center',ncol=2,bbox_to_anchor=(.5,1.1));ax.set_ylabel('Rate (session-adaptive limits)')
fig.tight_layout(); fig.savefig(_os.path.join(_ROOT,'figures','Figure4.png'),dpi=300,bbox_inches='tight'); plt.close()
# ---------- Fig 5 AUROC by attack + window
fig,axs=plt.subplots(1,2,figsize=(7.2,3.3))
ax=axs[0]; at=['Replay','BLESA-style\nspoof','Notification\nflood','ATT fuzz']; ag=[.692,.692,.477,.709]; mx=[.711,.743,.630,.764]; x=np.arange(4)
ax.bar(x-.18,ag,.36,color=G,label='Averaged error'); ax.bar(x+.18,mx,.36,color=B,label='Per-feature (largest)')
ax.axhline(.5,color='#222',ls='--',lw=1,label='chance (0.5)'); ax.set_ylim(.4,.9); ax.set_xticks(x);ax.set_xticklabels(at,fontsize=7.5);ax.set_ylabel('AUROC vs clean windows');ax.legend(frameon=False,fontsize=7,loc='upper left',ncol=1)
ax=axs[1]; wl=[10,20,40]; ax.plot(wl,[.67,.615,.625],'o-',color=G,label='AUROC, averaged error'); ax.plot(wl,[.732,.697,.696],'o-',color=B,label='AUROC, per-feature')
ax.plot(wl,[.269,.411,.661],'s--',color=O,label='False-alarm rate (adaptive)'); ax.set_xticks(wl); ax.set_xlabel('Window length (packets)'); ax.set_ylim(.2,.85); ax.legend(frameon=False,fontsize=7,loc='upper center',bbox_to_anchor=(.5,-.22))
fig.tight_layout(); fig.savefig(_os.path.join(_ROOT,'figures','Figure5.png'),dpi=300,bbox_inches='tight'); plt.close()
