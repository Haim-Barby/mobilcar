import csv, sys, numpy as np
def load(p):
    r = list(csv.DictReader(open(p)))
    return (np.array([float(x['time']) for x in r]), np.array([float(x['wheel']) for x in r]),
            np.array([float(x['speed']) for x in r]), [x['state'] for x in r], [x['src'] for x in r])
def stats(p):
    t,w,s,st,src=load(p); d=np.abs(w-50); n=len(t)
    lost=np.array([a!='tracking' for a in st]); nocue=np.array([b=='lost' for b in src])
    # episodes of loss (state != tracking) and long ones >=0.5 s
    ep=[];i=0
    while i<n:
        if lost[i]:
            j=i
            while j<n and lost[j]: j+=1
            ep.append(t[j-1]-t[i]+0.04); i=j
        else: i+=1
    ep=np.array(ep) if ep else np.array([0.0])
    hard=d>=30
    rise=0;k=0
    while k<n:
        j=k
        while j<n and t[j]-t[k]<=0.5: j+=1
        j=min(j,n-1)
        if s[j]-s[k]>=10 and d[j]>=25: rise+=1; k=j+10
        else: k+=1
    return {'frames':n,'lost/stopped frames':int(lost.sum()),'cue=lost frames':int(nocue.sum()),'loss episodes':len(ep) if lost.any() else 0,
            'loss episodes >=0.5s':int((ep>=0.5).sum()) if lost.any() else 0,'longest loss s':round(float(ep.max()),2) if lost.any() else 0,
            'hard-wheel frames |w-50|>=30':int(hard.sum()),
            'max speed @ hard wheel':round(float(s[hard].max()),1) if hard.any() else None,
            'mean speed @ hard wheel':round(float(s[hard].mean()),1) if hard.any() else None,
            'frames speed>=50 @ |w-50|>=25':int(((s>=50)&(d>=25)).sum()),
            'speed-rise>=10/0.5s ending |w-50|>=25':rise,
            'mean speed (all)':round(float(s.mean()),1)}
if __name__=='__main__':
    a,b=stats(sys.argv[1]),stats(sys.argv[2])
    for k in a: print('%-42s %8s -> %8s'%(k,a[k],b[k]))
