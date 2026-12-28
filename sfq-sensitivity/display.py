"""Build vector figures and numerical table rows from the released CSV files."""
import csv
import math
from fractions import Fraction as Q
from pathlib import Path
import sys
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from model import REF, score, path, save

ROOT = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent/'results'
INK, MID, CLOUD = '#163147','#496171','#DAE3E7'
TEAL, RED, NAVY, GOLD, BLUE = '#007267','#B34529','#173F5E','#956416','#49749C'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9.4,'axes.edgecolor':CLOUD,
                     'axes.labelcolor':INK,'axes.labelsize':9.5,'xtick.color':MID,'ytick.color':MID,
                     'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,
                     'text.color':INK,'pdf.fonttype':42,'axes.unicode_minus':True})
points=[]


def rows(name):
    with (ROOT/(name+'.csv')).open(encoding="ascii") as f:
        return list(csv.DictReader(f))


def finish(fig, name):
    fig.savefig(ROOT/(name+'.pdf'), metadata={'CreationDate':None,'ModDate':None,
                                              'Title':'SFQ sensitivity | '+name})
    plt.close(fig)


def base(ax):
    ax.set_axisbelow(True)
    ax.tick_params(axis='both',which='both',length=0,pad=5)
    ax.grid(axis='y',color=CLOUD,lw=.65)


def crossings():
    x=[Q(1),Q(45,2),Q(60),Q(100)]
    cut=[Q(r['x']) for r in rows('crossings') if r['pair']=='CD' and r['path']=='units']
    x=sorted(x+cut)
    y=[score('C',t)-score('D',t) for t in x]
    points.extend(['cap','CD',a,b] for a,b in zip(x,y))
    fig,ax=plt.subplots(figsize=(7.12,2.64))
    fig.subplots_adjust(left=.124,right=.97,top=.93,bottom=.205)
    base(ax)
    x,y=list(map(float,x)), list(map(float,y))
    ax.set(xlim=(0,100),ylim=(-.063,.094),yticks=[-.04,0,.04,.08],xticks=[1,22.5,40,60,80,100])
    ax.set_xticklabels(['1','22.5','40','60','80','100'])
    ax.set_ylabel('Cost difference   C − D')
    ax.set_xlabel('Failure increment multiplier  u',labelpad=6)
    ax.axhline(0,color=INK,lw=.9)
    for a in (22.5,60):
        ax.axvline(a,color='#98A8B3',lw=.8,ls=(0,(3,3)))
    for ids,col in (([0,1],TEAL),([1,2,3],RED),([3,4,5],TEAL)):
        ax.plot([x[j] for j in ids],[y[j] for j in ids],lw=2.3,c=col)
        ax.fill_between([x[j] for j in ids],0,[y[j] for j in ids],color=col,alpha=.09)
    for j in [1,3]:
        ax.plot(x[j],0,'o',mec=INK,mfc='white',mew=1.25,ms=5)
        ax.annotate(f'{x[j]:.3f}',(x[j],0),xytext=((3,-14) if j==1 else (-36,-15)),textcoords='offset points',weight='bold',fontsize=9)
    ax.text(25,.075,'C reaches the cap',color=MID,fontsize=8.6)
    ax.text(62,.075,'D reaches the cap',color=MID,fontsize=8.6)
    ax.text(30,.018,'D costs less',ha='center',color=RED,weight='bold',fontsize=8.8)
    ax.text(79,-.03,'C costs less',ha='center',color=TEAL,weight='bold',fontsize=8.8)
    finish(fig,'cap')


def risk():
    fig, ax=plt.subplots(figsize=(7.12,2.92))
    fig.subplots_adjust(left=.095,right=.955,top=.805,bottom=.215)
    base(ax)
    colors=dict(zip('PKCDM',[NAVY,TEAL,RED,BLUE,GOLD]))
    labels=['P  Password','K  Resistant MFA','C  Combined','D  Device','M  Risk-based']
    cuts=[Q(row['x']) for row in rows('crossings') if row['path']=='risk' and row['pair'] in ('KP','KC')]
    x=[Q(0),*cuts,Q(7,20)]
    for label in labels:
        i=label[0]
        vals=[path(i,'risk',t) for t in x]
        points.extend(['risk',i,t,v] for t,v in zip(x,vals))
        ax.plot(list(map(float,x)),list(map(float,vals)),color=colors[i],lw=1.5,
                ls='--' if i in 'DM' else '-',label=label)
    for s,i in enumerate("PKC"):
        seg=x[s:s+2]
        ax.plot(list(map(float,seg)),[float(path(i,'risk',t)) for t in seg],color=colors[i],lw=3.5)
    for j,t in enumerate(cuts):
        u=float(t)
        ax.axvline(u,ls=':',lw=1,color=MID)
        y=float(path('K','risk',t))
        ax.plot(u,y,'o',mec=INK,mfc='white',mew=1.2,ms=5)
        ax.text(u+0.004,.243,f'{u:.4f}',fontsize=8.6,weight='bold')
    ax.set(xlim=(0,.35),ylim=(.21,.504),yticks=[.24,.30,.36,.42,.48])
    ax.set_xticks([0,.05,.10,.15,.20,.25,.30,.35])
    ax.set_xlabel('Weight on residual exposure',labelpad=6)
    ax.set_ylabel('SFQ cost',labelpad=6)
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.04),ncol=5,frameon=False,
              fontsize=8.3,handlelength=1.65,columnspacing=1.45,handletextpad=.5)
    finish(fig,'risk')


def outcomes():
    values=rows("summary")
    fig,ax=plt.subplots(figsize=(7.12,2.98))
    fig.subplots_adjust(left=.205,right=.96,top=.825,bottom=.18)
    base(ax)
    ax.grid(axis='y',visible=False)
    ax.grid(axis='x',color=CLOUD,lw=.65)
    yy=[6,5,3.5,2.5,1,0]
    ax.set(xlim=(-.015,1.015),ylim=(-.46,6.46),yticks=yy)
    ax.set_yticklabels(['Weights · grid','sample','Mix · grid','sample','Both · grid','sample'])
    ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    for j,r in enumerate([values[k] for k in (0,3,1,4,2,5)]):
        vals=[Q(int(r[k]),int(r['n'])*m) for k,m in [('exact',1),('first_K',1),('agreeing_pairs',10)]]
        ax.plot([float(min(vals)),float(max(vals))],[yy[j]]*2,color='#A5B6BD',lw=1.2,zorder=1)
        for i,(v,lab,c,m) in enumerate(zip(vals,['Full order','K first','Pairwise'],[NAVY,RED,TEAL],['s','D','o'])):
            points.append(['agreement',r['mode']+'_'+r['design'],lab,v])
            ax.plot(float(v),yy[j],m,ms=6.6,color=c,mec='white',mew=.6,zorder=3,
                    label=lab if j==0 else None)
    ax.legend(loc='lower center',bbox_to_anchor=(.485,1.015),ncol=3,frameon=False,fontsize=9.1,
              columnspacing=2,handletextpad=.2)
    finish(fig,'agreement')


def tables():
    out=[]
    def row(*xs):
        out.append(" & ".join(map(str,xs))+r" \\")
    def write(name):
        (ROOT/(name+'.tex')).write_text("\n".join(out)+"\n",encoding="ascii")
        out.clear()
    def fmt(x,n=6):
        return f'{float(Q(x)):.{n}f}'
    for r in rows("historical"):
        row(r['id'], '0'+r['printed'], '0'+r['printed_low']+'--0'+r['printed_high'],
            *(fmt(r[k]) for k in ['public','sign_fixed','noise_fixed','points']))
    write('prior')
    for r in rows("profiles"):
        row(r['id'],*(fmt(v) for v in list(r.values())[1:]))
    write('scores')
    arms=['weights','mix','joint']
    for m,label in zip(arms,['Weights','Mix','Both']):
        h=[r for r in rows('certificates') if r['mode']==m and r['status']=='possible']
        found=[len([r for r in rows('orders') if r['mode']==m and r['design']==s]) for s in ('grid','sample')]
        row(label,*(sum(r['order'][0]==i for r in h) for i in REF),len(h),120-len(h),*found)
    write('coverage')
    for r in rows("summary"):
        n=int(r['n'])
        def mean(k,d=1):
            return int(r[k])/(n*d)
        a=mean('agreeing_pairs',10)
        g=mean('exact')
        se=[math.sqrt((v-u*u)/(n-1))*100 for u,v in [(g,g),(a,mean('sum_agreement_squared',100))]]
        row(r['design'].title(),dict(weights='Weights',mix='Mix',joint='Both')[r['mode']],
            f'{n:,}',f'{int(r["exact"]):,}',*(f'{u*100:.2f}' for u in (g,mean('first_K'),a)),
            *(f'{x:.3f}' if r['design']=='sample' else '---' for x in se))
    write('agreement')
    data=rows("radii")
    for k in range(0,len(data),4):
        line=data[k:k+4]
        def radius(r):
            a,b=r["positive_endpoint"],r["nonpositive_endpoint"]
            if a=="none":
                return '---'
            assert fmt(100*Q(a),4)==fmt(100*Q(b),4)
            return fmt(100*Q(b),4)
        row(line[0]['pair'],fmt(line[0]['gap']),*map(radius,line))
    write('robust')


if __name__=='__main__':
    crossings()
    risk()
    outcomes()
    save(ROOT,"figure-data","figure series abscissa value",points)
    tables()
