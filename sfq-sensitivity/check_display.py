"""Validate the data behind every chart and every generated table cell."""
from collections import Counter
from decimal import Decimal as D, getcontext
from fractions import Fraction as F
from verify import read, cost, ROOT, NOM, ARMS, values
getcontext().prec=36


def as_decimal(a):
    a=F(a)
    return D(a.numerator)/a.denominator


def printed(a, places=6):
    return f'{as_decimal(a):.{places}f}'


def table(name, wanted):
    lines=(ROOT/(name+'.tex')).read_text(encoding="ascii").splitlines()
    got=[[part.strip() for part in line.removesuffix(r'\\').split("&")] for line in lines]
    assert got==wanted, (name,got,wanted)


def check():
    h=read("historical")
    table("prior",[[r["id"],"0"+r["printed"],"0"+r["printed_low"]+"--0"+r["printed_high"]]+
                   [printed(x) for x in list(r.values())[4:]] for r in h])
    table("scores",[[i,*[printed(z) for z in values(i)],printed(cost(i)),
                     printed(cost(i,x=100))] for i in NOM])
    mode_names=dict(zip(ARMS,["Weights","Mix","Both"]))
    cert=[]
    for m in ARMS:
        ok=Counter(r['order'][0] for r in read('certificates') if r['mode']==m and r['status']=='possible')
        observed=[len({r['order'] for r in read("orders") if r['mode']==m and r["design"]==s})
                  for s in ["grid","sample"]]
        cert.append([mode_names[m],*[str(ok[k]) for k in NOM],str(sum(ok.values())),str(120-sum(ok.values())),*map(str,observed)])
    table("coverage",cert)
    rad={}
    for r in read('radii'):
        v=r['positive_endpoint']
        rad.setdefault(r['pair'],{})[r['mode']]='---' if v=='none' else printed(100*F(v),4)
    table("robust",[[p,printed(cost(p[1])-cost(p[0])),*[z[t] for t in ARMS+['mitigation']]]
                    for p,z in rad.items()])
    want=[]
    data=[]
    for u in map(F,[1,'1748/245','22.5','7072/147',60,100]):
        data.append(('cap','CD',str(u),cost('C',x=u)-cost('D',x=u)))
    for i in NOM:
        for r in map(F,[0,'3789/25937','3589/15349','0.35']):
            data.append(('risk',i,str(r),cost(i,'risk',r)))
    for r in read("summary"):
        n=int(r['n'])
        hist=[(row["order"].replace("<",""),int(row["count"])) for row in read("orders")
              if all(row[t]==r[t] for t in ["design","mode"])]
        def stats(func):
            mean=sum(F(count)*func(s) for s,count in hist)/n
            variance=sum(count*(func(s)-mean)**2 for s,count in hist)/(n*(n-1))
            return mean,as_decimal(variance).sqrt()*100
        p,se1=stats(lambda s:int(s==NOM))
        k,_=stats(lambda s:int(s[0]=='K'))
        a,se2=stats(lambda s:F(sum(NOM.index(x)<NOM.index(y) for i,x in enumerate(s) for y in s[i+1:]),10))
        want.append([r["design"].title(),mode_names[r["mode"]],f'{n:,}',f'{int(n*p):,}',
                     *[printed(100*v,2) for v in (p,k,a)],
                     *([f'{se1:.3f}',f'{se2:.3f}'] if r['design']=='sample' else ['---','---'])])
        for name,y in [('Full order',p),('K first',k),('Pairwise',a)]:
            data.append(('agreement',r['mode']+'_'+r['design'],name,y))
    table("agreement",want)
    got=[(r["figure"],r["series"],r["abscissa"],F(r["value"])) for r in read("figure-data")]
    assert Counter(got)==Counter(data)
    print("PASS  5 table bodies including standard errors and all",len(data),"figure coordinates")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Use normal Python execution without -O")
    check()
