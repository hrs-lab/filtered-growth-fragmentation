'''Numerical cross-check of Table 1 using independent CDF implementations.
The adder is evaluated by enumerating all sums, the hazard by direct integration.
Inputs are the original CSV and the outputs of refit.py.
'''
from pathlib import Path
import csv
import numpy as np
from scipy.stats import ks_2samp
from scipy.special import betainc, ndtr
from refit import data, pairxy, here, write_csv

def read(name):
    with (here/name).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
score={(r['run'],r['model']):r for r in read('comparison.csv')}
shares={r['run']:r for r in read('sister_fits.csv')}
archived={r['run']:r for r in read('baseline_reference.csv')}
def agree(x,y,tol=2.e-10):
    assert abs(float(x)-float(y))<tol,(x,y)

def continuous_ks(y,cdf):
    x,count=np.unique(y,return_counts=True)
    p=cdf(x)
    n=np.cumsum(count)
    return max(abs(n/len(y)-p).max(),abs((n-count)/len(y)-p).max())

def hazard(z,y):
    cuts=np.r_[0.,np.arange(14,26)/10.,np.inf]
    rates=[]
    for lo,hi in zip(cuts[:-1],cuts[1:]):
        exposure=np.maximum(0,np.log(np.minimum(hi,y)/np.maximum(lo,z))).sum()
        rates.append(np.count_nonzero((y>=lo)&(y<hi))/exposure)
    def cum(x):
        return sum(r*np.maximum(0,np.log(np.minimum(hi,x)/max(lo,.01)))
                   for r,lo,hi in zip(rates,cuts[:-1],cuts[1:]))
    def check(testz,testy,a):
        if a is not None:
            return continuous_ks(testy[testy>=a],lambda t:1-np.exp(cum(a)-cum(t)))
        hz=cum(testz)
        return continuous_ks(testy,lambda t:np.mean(1-np.exp(np.minimum(0,hz-cum(t)[:,None])),axis=1))
    return check
def adder(w):
    def check(z,y,a):
        pred=(z[:,None]+w).ravel()
        if a is not None:
            y=y[y>=a]; pred=pred[pred>=a]
        # Compute the empirical KS directly on the merged jump set.
        t=np.sort(y); pred.sort()
        A=np.searchsorted(pred,t,'right')/len(pred)
        B=np.searchsorted(pred,t,'left')/len(pred)
        return max((np.arange(1,len(t)+1)/len(t)-A).max(),(B-np.arange(len(t))/len(t)).max())
    return check

results=[]
for name in 'abc':
    z,y,_,mu=data[name]
    j,k=[data[t] for t in 'abc' if t!=name]
    nu1,nu2=j[1].mean()*j[3],k[1].mean()*k[3]
    r=(nu1+(nu2-nu1)*(mu-j[3])/(k[3]-j[3]))/mu
    tz=np.r_[j[0],k[0]]; ty=np.r_[j[1],k[1]]
    adjusted=np.concatenate([t[1]-t[1].mean()+r for t in [j,k]])
    w=np.concatenate([(t[1]-t[0])/(t[1].mean()-t[0].mean()) for t in [j,k]])
    qs=[z<=np.percentile(z,25),z>=np.percentile(z,75)]
    for a in [1.45,1.5,1.6,1.7]:
        low,high=[y[g&(y>=a)] for g in qs]
        gap=ks_2samp(low,high,method='asymp').statistic
        results.append(dict(run=name,threshold=a,n_low=len(low),n_high=len(high),gap=gap,floor=gap/2))
        if a==1.5: agree(gap/2,archived[name]['min_common_ks'])
        else: assert gap>.47
    for m,func in [('size',hazard(tz,ty)),('size_affine',hazard(tz,adjusted)),('adder_affine',adder(w*(r-1)))]:
        row=score[name,m]
        overall=func(z,y,None)
        agree(overall,row['ks'])
        if m=='size': agree(overall,archived[name]['ks_division'])
        lo,hi=[func(z[g],y[g],1.5) for g in qs]
        agree(lo,row['ks_low']);agree(hi,row['ks_high']);agree(max(lo,hi),row['ks_worst'])
        if m=='adder_affine': assert max(lo,hi)<float(archived[name]['min_common_ks'])
        print(name,m,'%.8f %.8f'%(overall,max(lo,hi)))
    # Directly integrate the folded normal in raw units, with fitted parameters fixed.
    par=shares[name]
    agree(par['base_ks'],archived[name]['ks_folded_share'])
    h,sig,shape=[float(par[c]) for c in ('pitch_um','noise_um','alpha')]
    scales=np.concatenate([pairxy[t].sum(1)/data[t][3] for t in 'abc' if t!=name])
    sums=np.percentile(scales,(np.arange(160)+.5)*100/160)*mu
    obs=abs(np.diff(pairxy[name],axis=1)[:,0])/pairxy[name].sum(1)
    def folded(x):
        F=np.zeros_like(x)
        for s in sums:
            m=np.arange(0,np.ceil(s/h)+1)
            q=np.maximum(0,.5-(m+.5)*h/(2*s))
            prob=np.diff(1-2*betainc(shape,shape,q),prepend=0.)
            p=x[:,None]*s
            F+=np.sum(prob*(ndtr((p-h*m)/sig)-ndtr((-p-h*m)/sig)),axis=1)
        return F/len(sums)
    agree(continuous_ks(obs,folded),par['grid_ks'])
    print(name,'pair model checked')
write_csv('thresholds.csv',results)
print('All checks passed.')
