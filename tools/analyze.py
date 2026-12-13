import sys, numpy as np
sys.path.insert(0,'tools')
from replay_ctrl import replay
def summarize(r, label):
    w=np.array([x['w'] for x in r]); s=np.array([x['s'] for x in r]); t=np.array([x['t'] for x in r])
    st=[x['state'] for x in r]; src=[x['src'] for x in r]
    lost=np.array([a!='tracking' or b in('lost','memory') for a,b in zip(st,src)])
    d=np.abs(w-50)
    out={}
    out['frames']=len(r); out['dur_s']=round(t[-1]-t[0],1)
    out['lost_or_stopped_frames']=int(np.array([a!='tracking' for a in st]).sum())
    # lost episodes (state != tracking)
    ep=0; prev=False
    for a in st:
        cur=a!='tracking'
        if cur and not prev: ep+=1
        prev=cur
    out['lost_episodes']=ep
    for th in (25,35):
        m=d>=th
        out[f'frames |w-50|>={th}']=int(m.sum())
        out[f'max speed at |w-50|>={th}']=float(s[m].max()) if m.any() else None
        out[f'mean speed at |w-50|>={th}']=round(float(s[m].mean()),1) if m.any() else None
        out[f'frames speed>=55 at |w-50|>={th}']=int((s[m]>=55).sum())
    # speed rise events: speed grows >=10 within 0.5 s window while |w-50| at end >=25
    n=0; i=0; idx=[]
    for k in range(len(t)):
        j=k
        while j<len(t) and t[j]-t[k]<=0.5: j+=1
        j=min(j,len(t)-1)
        if s[j]-s[k]>=10 and d[j]>=25:
            idx.append(k)
    # cluster
    ev=[]
    for k in idx:
        if not ev or k-ev[-1]>15: ev.append(k)
    out['speed-rise(>=10 in .5s) while |w-50|>=25 events']=len(ev)
    out['rapid wheel reversals (w crosses 50 by >=60 in <0.6s)']=0
    cnt=0
    for k in range(len(t)):
        j=k
        while j<len(t) and t[j]-t[k]<=0.6: j+=1
        j=min(j,len(t)-1)
        if abs(w[j]-w[k])>=70: cnt+=1
    out['frames with |dwheel|>=70 within .6s']=cnt
    print('==',label); [print('  ',k,v) for k,v in out.items()]
    return ev
if __name__=='__main__':
    pkl,conf=sys.argv[1:3]; sets=sys.argv[3:]
    r=replay(pkl,conf,sets); ev=summarize(r,pkl+' '+' '.join(sets))
    print('events at t:',[round(r[k]['t'],1) for k in ev])
