'''Draw Figures 1 and 2 directly from the held-out predictive distributions.'''
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, FormatStrFormatter
import numpy as np
from scipy.special import betainc
from refit import data, add_models, beta_shape, fit_share, Share, here

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11.5,'axes.spines.top':False,
          'axes.spines.right':False,'axes.linewidth':.8,'axes.edgecolor':'#697481',
          'text.color':'#161f30','axes.labelcolor':'#161f30','xtick.color':'#374856',
          'ytick.color':'#374856','xtick.major.size':3,'ytick.major.size':3,
          'legend.frameon':False,'axes.axisbelow':True,'lines.dash_capstyle':'butt'})
ink='#16222f'; blue='#006aa0'; red='#b34014'; gray='#525763'
def panel(ax,k,lim,dx,xlabel):
    ax.set(xlim=lim,ylim=(-.018,1.018),xlabel=xlabel)
    ax.xaxis.set_major_locator(MultipleLocator(dx))
    ax.set_yticks(np.arange(0,1.01,.25))
    ax.set_yticklabels(['0','.25','.50','.75','1'])
    if k==0: ax.set_ylabel('Cumulative probability',fontsize=11)
    ax.grid(axis='y',lw=.6,color='#d8dfe4')
def obs(ax,x,color=ink):
    t=np.sort(x)
    a,b=ax.get_xlim()
    ax.step(np.r_[min(a,t.min()),t,max(b,t.max())],np.r_[0.,np.arange(1,len(x)+1)/len(x),1.],
            where='post',color=color,lw=1.65)
def line(ax,x,y,col,ls,lw=1.9):
    return ax.plot(x,y,color=col,lw=lw,ls=ls)[0]
def legend(fig,labels):
    fig.legend([Line2D([],[],color=c,lw=2,ls=ls) for c,ls,t in labels],
         [t for c,ls,t in labels],ncol=len(labels),handlelength=2.6,columnspacing=1.7,
         handletextpad=.55,loc='lower center',borderaxespad=.07,fontsize=11.5)
dash=(0,(4.2,2.4)); dot=(0,(1.2,1.8))
fig,axes=plt.subplots(2,3,figsize=(9.9,6.20),sharey=True)
fig.subplots_adjust(left=.086,right=.985,top=.92,bottom=.172,wspace=.13,hspace=.43)
fig2,ax2=plt.subplots(1,3,figsize=(9.9,3.42),sharey=True)
fig2.subplots_adjust(left=.086,right=.985,top=.865,bottom=.305,wspace=.13)
for i,k in enumerate('abc'):
    z,y,u,c=data[k]
    train=[j for j in 'abc' if j!=k]
    models,*_=add_models(train,c)
    ax=axes[0,i]
    ax.set_title('Run '+k.upper(),fontsize=13,weight='bold')
    panel(ax,i,(1.32,2.70),.3,'Division length')
    x=np.linspace(*ax.get_xlim(),1100)
    obs(ax,y)
    line(ax,x,models['size'].cdf(x,z),red,dot,2.15)
    line(ax,x,models['adder_affine'].cdf(x,z),blue,dash)
    ax=axes[1,i]
    panel(ax,i,(-.002,.158),.05,'Pair asymmetry')
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    x=np.linspace(0,.16,1000)
    a=beta_shape(np.concatenate([data[j][2] for j in train]))
    obs(ax,abs(2*u-1))
    line(ax,x,2*betainc(a,a,(1+x)/2)-1,red,dot,2.15)
    line(ax,x,Share(fit_share(train),c).predict(x),blue,dash)
    ax=ax2[i]
    ax.set_title('Run '+k.upper(),fontsize=13,weight='bold')
    panel(ax,i,(1.5,2.7),.3,'Division length')
    x=np.linspace(1.5,2.7,1100)
    def truncated(m,b):
        q=m.cdf([1.5],b,'left')[0]
        return (m.cdf(x,b)-q)/(1-q)
    line(ax,x,truncated(models['size_affine'],z),gray,dot,2.15)
    for mask,col in [(z<=np.quantile(z,.25),blue),(z>=np.quantile(z,.75),red)]:
        obs(ax,y[mask&(y>=1.5)],col)
        line(ax,x,truncated(models['adder_affine'],z[mask]),col,dash,2.)
legend(fig,[(ink,'-','Observed'),(red,dot,'Size only / beta'),(blue,dash,'Calibrated adder / rounded beta')])
legend(fig2,[(blue,'-','Bottom quartile'),(red,'-','Top quartile'),(ink,dash,'Calibrated adder'),(gray,dot,'Calibrated size only')])
fig.savefig(here/'calibration.png',dpi=310)
fig2.savefig(here/'quartiles.png',dpi=310)
plt.close('all')
