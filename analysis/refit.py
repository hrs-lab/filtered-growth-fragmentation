"""Cross-experiment refit. Run python refit.py with numpy, scipy and matplotlib.
The input is Colin et al., eLife 10:e67495 (2021), Supplementary file 2.
This code reads scalar records only and does not download or run any external code.
"""
from pathlib import Path
import csv, hashlib, urllib.request
from collections import defaultdict
import numpy as np
from scipy.special import betainc, digamma
from scipy.optimize import brentq
from scipy.special import ndtr
from scipy.optimize import minimize_scalar
here=Path(__file__).resolve().parent.parent / 'data'
url="https://cdn.elifesciences.org/articles/67495/elife-67495-supp2-v2.csv"
source=here/'elife-67495-supp2-v2.csv'
if not source.exists():
    data=urllib.request.urlopen(url,timeout=80).read()
    assert hashlib.sha256(data).hexdigest()=='178ed47194978d99d6a007f21fb4b68657046a3db0f0fb031d38a3c010c84aa8'
    source.write_bytes(data)
assert hashlib.sha256(source.read_bytes()).hexdigest()=='178ed47194978d99d6a007f21fb4b68657046a3db0f0fb031d38a3c010c84aa8'
with source.open(encoding='utf-8-sig',newline='') as f: raw=list(csv.DictReader(f))
assert len(raw)==15678
family='grandmother mother Tbirth_grandmother Tbirth_mother Tdivision_mother growthrate_mother growthrate_grandmother Linit_mother Lterm_mother Tinit_mother Tterm_mother'.split()
data={}; mothers={}; pairxy={}
for name in 'abc':
    rows=[r for r in raw if r['ExperimentName']=='untreated-'+name]
    B=np.array([float(r['Lbirth_cell']) for r in rows])
    D=np.array([float(r['Ldivision_cell']) for r in rows])
    assert (D>B).all() and (B>0).all() and np.isfinite(D).all()
    groups=defaultdict(list)
    for r in rows:groups[tuple(r[k] for k in family)].append(r)
    pairs=[]; xy=[]
    # No focal division outcomes (not even their timing) are used for linkage exclusion.
    ids={(r['cell'],r['Tbirth_cell']) for r in rows}
    independent_mothers=[v[0] for v in groups.values() if (v[0]['mother'],v[0]['Tbirth_mother']) not in ids]
    mothers[name]=np.array([(float(r['Tdivision_mother'])-float(r['Tbirth_mother']))*float(r['growthrate_mother']) for r in independent_mothers])
    assert np.isfinite(mothers[name]).all()
    for v in groups.values():
        if len(v)!=2:continue
        r,t=v
        if r['cell']==t['cell'] or r['Tbirth_cell']!=t['Tbirth_cell']:continue
        if float(r['Tbirth_cell'])-float(r['Tdivision_mother'])!=6:continue
        x,y=float(r['Lbirth_cell']),float(t['Lbirth_cell'])
        pairs.append(x/(x+y));xy.append((x,y))
    pairxy[name]=np.array(xy)
    ratio=np.array(pairs)
    data[name]=(B/B.mean(),D/B.mean(),ratio,float(B.mean()))
assert [(len(b),len(u)) for b,d,u,c in data.values()]==[(1441,399),(2224,683),(1380,360)]
# The hazard is per unit of log length, not per minute.
def segments(z,edges):
    val=np.log(np.asarray(z))[:,None]
    return np.maximum(0,np.minimum(val,np.r_[np.log(edges),np.inf])-np.r_[np.log(.1),np.log(edges)])
def fit(b,d,edges):
    assert min(b)>.1
    E=(segments(d,edges)-segments(b,edges)).sum(axis=0)
    N=np.bincount(np.searchsorted(edges,d,side='right'),minlength=len(edges)+1)
    assert min(E)>0 and N[-1]>0
    return N/E
def predicted_cdf(x,b,rate,edges):
    H=lambda x:segments(x,edges)@rate
    t=np.sort(b)
    nb=np.searchsorted(t,x,side='right')
    return (nb-np.exp(-H(x))*np.r_[0.,np.cumsum(np.exp(H(t)))][nb])/len(t)
def ks(x,F):
    v=np.sort(x)
    p=F(v)
    assert np.min(np.diff(p))>=-1e-12 and min(p)>=-1e-12 and max(p)<=1+1e-12
    return max(np.max(np.arange(1,len(v)+1)/len(v)-p),np.max(p-np.arange(len(v))/len(v)))
def beta_shape(v):
    # Paired shares are symmetric; each division has one likelihood contribution.
    return brentq(lambda a:2*(digamma(2*a)-digamma(a))+np.log(v*(1-v)).mean(),.01,1e5)
def write_csv(n,rs):
    with (here/n).open('w',newline='',encoding='utf-8') as f:
        o=csv.DictWriter(f,fieldnames=list(rs[0]));o.writeheader();o.writerows(rs)

edges=np.round(np.arange(1.4,2.51,.1),3)
def ecdf(values,x,side='right'):
    return np.searchsorted(values,x,side=side)/len(values)
def exact_ks(y,F):
    # The observed cdf is constant between its jumps. Check both sides at every distinct jump.
    t=np.sort(y); x=np.unique(t)
    return float(max(np.max(abs(ecdf(t,x,k)-F(x,k))) for k in ('left','right')))
class SizeOnly:
    def __init__(self,b,d):
        self.edges=edges[edges<d.max()]
        self.rate=fit(b,d,self.edges)
    def cdf(self,x,z,side='right'):
        return predicted_cdf(np.asarray(x),z,self.rate,self.edges)
    def median(self,z):
        left=z.copy();right=z+8.
        h=segments(z,self.edges)@self.rate
        for _ in range(50):
            y=(left+right)/2
            small=(segments(y,self.edges)@self.rate-h)<np.log(2)
            left=np.where(small,y,left);right=np.where(small,right,y)
        return (left+right)/2
class Add:
    def __init__(self,added):
        assert np.all(added>0)
        self.added=np.sort(added)
    def cdf(self,x,z,side='right'):
        # Mixture over observed birth sizes. No division lengths used as inputs.
        x=np.asarray(x)
        return np.concatenate([ecdf(self.added,p[:,None]-z[None,:],side).mean(axis=1) for p in np.array_split(x,max(1,len(x)//120))])
    def median(self,z):
        return z+np.median(self.added)
def fit_models(train):
    b,d=[np.concatenate([data[k][i] for k in train]) for i in [0,1]]
    added=np.concatenate([(data[k][1]-data[k][0])/(data[k][1]-data[k][0]).mean() for k in train])
    assert (d>b).all() and b.min()>0
    # Absolute scale is calibrated by the birth distribution for all normalized fits.
    # Adjust the location only, leaving each training run's centered fluctuations intact.
    asize=np.concatenate([2+data[k][1]-data[k][1].mean() for k in train])
    x=np.array([data[k][3] for k in train])
    y=np.array([data[k][1].mean()*data[k][3] for k in train])
    assert np.ptp(x)>1e-8
    slope,intercept=np.polyfit(x,y,1)
    out={'size':SizeOnly(b,d),'size_center':SizeOnly(b,asize),
         'adder_pooled':Add(d-b),'adder':Add(added)}
    return out,slope,intercept,asize,added
def add_models(train,test_mean,mean_maternal=None):
    models,slope,intercept,asize,added=fit_models(train)
    b=np.concatenate([data[k][0] for k in train])
    r=slope+intercept/test_mean
    assert r>1
    models['adder_affine']=Add(added*(r-1))
    # Same calibration, retaining a hazard that depends only on current size.
    if (asize+r-2>b).all():
        models['size_affine']=SizeOnly(b,asize+r-2)
    if mean_maternal is None:return models,slope,intercept,r,None,None
    offset=np.mean([np.log(data[k][1].mean())-mothers[k].mean() for k in train])
    rm=np.exp(offset+mean_maternal)
    assert rm>1 and (asize+rm-2>b).all()
    models['size_maternal']=SizeOnly(b,asize+rm-2)
    models['adder_maternal']=Add(added*(rm-1))
    return models,slope,intercept,r,rm,offset
def evaluate(f,z,y,a=1.5):
    q1,q3=np.quantile(z,[.25,.75])
    assert z.max()<a
    k=exact_ks(y,lambda x,s:f.cdf(x,z,s))
    errors=[]
    for group in [z<=q1,z>=q3]:
        gb=z[group]
        h0=f.cdf([a],gb,'left')[0]
        err=exact_ks(y[group&(y>=a)],lambda x,s:(f.cdf(x,gb,s)-h0)/(1-h0))
        errors.append(err)
    return dict(ks=k,ks_low=errors[0],ks_high=errors[1],ks_worst=max(errors),
                mae=float(np.mean(abs(y-f.median(z)))))
def fit_share(train):
    # Fit the spacing by training-set concentration on a grid in raw length units.
    xy=np.vstack([pairxy[k] for k in train])
    S=xy.sum(axis=1); gap=abs(xy[:,0]-xy[:,1])
    F=np.linspace(5.,30.,1001)
    spec=np.cos((2*np.pi*F[:,None])*gap).mean(axis=1)
    f=F[np.argmax(spec)]
    assert 5<f<30
    h=1/minimize_scalar(lambda f:-np.cos(2*np.pi*f*gap).mean(),bounds=(f-.025,f+.025),method='bounded').x
    m=np.rint(gap/h).astype(int)
    noise=np.sqrt(np.mean((gap-m*h)**2))
    def cdf(x,a):
        return 2*betainc(a,a,(1+np.clip(x,0,1))/2)-1
    def nll(a):
        val=cdf((m+.5)*h/S,a)-cdf((m-.5)*h/S,a)
        return -np.log(np.maximum(val,1e-250)).mean()
    opt=minimize_scalar(nll,bounds=(5.,2000.),method='bounded')
    assert opt.success
    scale=np.concatenate([pairxy[k].sum(axis=1)/data[k][3] for k in train])
    return h,noise,opt.x,scale
class Share:
    def __init__(self,pars,mean,nq=160):
        h,noise,a,scale=pars
        S=mean*np.quantile(scale,(np.arange(nq)+.5)/nq)
        centers=h*np.arange(int(np.ceil(S.max()/h))+2)
        xgrid=np.minimum(1,(centers[None,:]+h/2)/S[:,None])
        W=2*betainc(a,a,(1+xgrid)/2)-1
        p=np.diff(W,axis=1,prepend=0.)
        assert np.min(p)>-1e-10 and np.max(abs(p.sum(axis=1)-1))<1e-10
        j,k=np.where(p>1e-15)
        self.loc=centers[k]/S[j];self.sd=noise/S[j];self.p=p[j,k]/len(S)
        assert abs(self.p.sum()-1)<1e-10
    def predict(self,x):
        pred=[]
        for p in np.array_split(x,max(1,len(x)//40)):
            t=p[:,None]
            pred.append((ndtr((t-self.loc)/self.sd)-ndtr((-t-self.loc)/self.sd))@self.p)
        return np.where(np.asarray(x)>=1.,1.,np.where(np.asarray(x)<0.,0.,np.concatenate(pred)))

def primary():
    scores=[];shares=[];par=[];ablate=[];asens=[]; plots={};points=[]
    for name in 'abc':
        b,d,u,c=data[name]
        train=[v for v in 'abc' if v!=name]
        models,slope,intercept,r,rm,offset=add_models(train,c,mothers[name].mean())
        assert set(train).isdisjoint([name])
        for label,model in models.items():
            scores.append(dict(run=name,model=label,**evaluate(model,b,d)))
            if label in ('size','size_affine','adder_affine','adder'):
                for a in [1.45,1.5,1.6,1.7]:
                    assert b.max()<a
                    groups=[]
                    for select in [b<=np.quantile(b,.25),b>=np.quantile(b,.75)]:
                        x=b[select]
                        p0=model.cdf([a],x,'left')[0]
                        groups.append(exact_ks(d[select&(d>=a)],lambda t,s:(model.cdf(t,x,s)-p0)/(1-p0)))
                    asens.append(dict(run=name,model=label,threshold=a,ks_low=groups[0],ks_high=groups[1],ks_worst=max(groups)))
        # Training-only global unit. The test births are covariates in physical units,
        # but their mean does not calibrate these predictors.
        bt=np.concatenate([data[k][0]*data[k][3] for k in train])
        dt=np.concatenate([data[k][1]*data[k][3] for k in train])
        common=bt.mean()
        for label,mod in [('size',SizeOnly(bt/common,dt/common)),('adder',Add((dt-bt)/common))]:
            ablate.append(dict(run=name,model=label,common_um=common,ks=exact_ks(d*c/common,lambda x,s:mod.cdf(x,b*c/common,s)),
                               mae_um=float(np.mean(abs(d*c-common*mod.median(b*c/common))))))
        a=beta_shape(np.concatenate([data[k][2] for k in train]))
        A=abs(2*u-1)
        pred=fit_share(train)
        sh=Share(pred,c)
        ks0=ks(A,lambda t:2*betainc(a,a,(1+t)/2)-1)
        ks1=ks(A,sh.predict)
        ks2=ks(A,Share(pred,c,320).predict)
        ks3=ks(A,Share(pred,common).predict)
        assert abs(ks1-ks2)<0.002
        par.append(dict(run=name,cycles=len(d),mean_birth_um=c,train_slope=slope,train_intercept_um=intercept,
                        predicted_normalized_mean=r,observed_normalized_mean=d.mean(),
                        maternal_records=len(mothers[name]),maternal_summary=mothers[name].mean(),
                        maternal_offset=offset,maternal_prediction=rm))
        shares.append(dict(run=name,pairs=len(A),base_alpha=a,base_ks=ks0,pitch_um=pred[0],
                           noise_um=pred[1],alpha=pred[2],grid_ks=ks1,ks_320=ks2,ks_train_mean=ks3))
        plots[name]=(models,sh,a)
        for j in np.arange(len(b)):
            points.append(dict(run=name,row=int(j+1),birth=b[j],division=d[j]))
        for label in ('size','size_affine','adder_affine'):
            for row,med in zip(points[-len(b):],models[label].median(b)):row[label]=float(med)
    for fn,values in [('comparison',scores),('sister_fits',shares),('coefficients',par),('no_calibration',ablate),('landmark',asens),('predictions',points)]:
        write_csv(fn+'.csv',values)
    return plots
def other_runs():
    scores=[]
    for prefix in ['A22-025','A22-050','A22-1','M9proline-']:
        keys=sorted(set(r['ExperimentName'] for r in raw if r['ExperimentName'].startswith(prefix)))
        assert len(keys) in (3,4)
        for k in keys:
            rows=[r for r in raw if r['ExperimentName']==k]
            b,d=[np.array([float(r[col]) for r in rows]) for col in ['Lbirth_cell','Ldivision_cell']]
            data[k]=(b/b.mean(),d/b.mean(),None,b.mean())
        for k in keys:
            b,d,_,c=data[k]
            train=[i for i in keys if i!=k]
            models,sl,inter,r,_,_=add_models(train,c)
            for label in ['size','adder','adder_affine']:
                f=models[label]
                scores.append(dict(condition=prefix,run=k,model=label,n=len(b),pred_r=r,obs_r=d.mean(),**evaluate(f,b,d)))
    assert len(scores)==42 and sum(r['n'] for r in scores if r['model']=='adder')==10633
    write_csv('other_runs.csv',scores)
    return scores
if __name__=='__main__':
    plots=primary()
    other_runs()
    print('Complete')
