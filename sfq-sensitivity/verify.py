"""Check published outputs with other algorithms. Imports no study modules."""
from collections import Counter
import csv
from fractions import Fraction as F
from itertools import combinations, permutations, product
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results"
if not __debug__:
    raise SystemExit("Use normal Python execution without -O")
NAMES = "PMDKC"
NOM = "KCDPM"
ARMS = ["weights", "mix", "joint"]
# Direct unnormalized levels in seconds, percentage points, prompts and tickets.
DATA = dict(zip(NAMES, [
    ('.82','2','.3','12.8',[95,95,95,100,100]),
    ('1.32','2.5','.7','13.8',[60,70,80,90,90]),
    ('1.02','2.3','.5','13.6',[80,85,90,70,85]),
    ('1.62','2.6','.9','14.3',[30,40,60,50,30]),
    ('1.82','2.8','1.1','14.8',[20,30,50,40,20])]))
MIX = [F(x,20) for x in [6,5,3,3,3]]
EQUAL = [F(1,5)]*5


def read(name):
    with (ROOT/(name+".csv")).open(encoding="ascii", newline="") as f:
        return list(csv.DictReader(f))


def inner(x,y):
    return sum(a*b for a,b in zip(x,y,strict=True))


def physical(i,u=1):
    l,f,p,h,res = DATA[i]
    return [(F(l)-F('.2'))/F('9.8'), min(F(1),(2+u*(F(f)-2))/20),
            F(p)/3, F(h)/20] + [F(x,100) for x in res]


def values(i,mode='weights',u=1):
    y = physical(i,u)
    if mode == 'joint':
        return y
    if mode == 'mix':
        return [(sum(y[:4])+r)/5 for r in y[4:]]
    return y[:4]+[inner(y[4:],MIX)]


def cost(i,key='units',x=1):
    if key == "risk":
        return inner(values(i),[(1-F(x))/4]*4+[x])
    return sum(values(i,u=x))/5


def profiles():
    d=json.loads((HERE/'design.json').read_text())
    assert d["source_commit"] == "fe518e194e8d16ca532046b2e426edb77ca5fa07"
    assert d["bounds"] == [[200,10000],[0,2000],[0,300],[0,200]]
    assert d["criterion_percent"]==[20]*5 and d["scenario_percent"]==[30,25,15,15,15]
    assert d["scenario_order"]==['spray','theft','travel','legacy','aitm']
    assert d["criterion_order"]==['latency','failure','prompts','support','residual']
    assert [d[k] for k in ("grid_denominator","sample_denominator","sample_size",
                           "seed_criteria","seed_scenarios","bisection_steps")]==[20,1000,16384,250922663,20261228,48]
    assert d['failure_multiplier_range']==[1,100] and d['baseline']==[820,200,30,128]
    assert ''.join(p["id"] for p in d['policies'])==NAMES
    for p in d['policies']:
        a,b,c,h,r=DATA[p["id"]]
        assert [m+n for m,n in zip(d["baseline"],p["add"])]==[F(a)*1000,F(b)*100,F(c)*100,F(h)*10]
        assert p["mitigation_percent"]==[100-x for x in r]
    rows=read("profiles")
    assert ''.join(r["id"] for r in rows)==NOM==''.join(sorted(NAMES,key=cost))
    for r in rows:
        i=r["id"]
        assert list(map(F,list(r.values())[1:]))==values(i)+[cost(i),cost(i,x=100)]
    # Strict first-place witnesses independent of the failure multiplier.
    for k,w in zip("PKCD", [[1,0,0,0,0],[0,0,7,0,3],[0,0,0,0,1],[7,0,0,0,1]]):
        assert all(inner(values(k),w)<inner(values(j),w) for j in NAMES if j!=k)
    for j in range(9):
        assert 11*physical("K")[j]+9*physical("P")[j]<20*physical("M")[j]
    # Worst-case breakpoints for the clipped mixture across the stress path.
    for x in (1,F(45,2),30,36,60,100):
        assert all(11*a+9*b<20*c for a,b,c in zip(physical("K",x),physical("P",x),physical("M",x)))
    print("PASS  Input units, five levels, baseline, stress scores and policy witnesses")


def paths():
    cross=read("crossings")
    ranks=read("intervals")
    found, ordered = [], []
    for key,xs in [('risk',[0,1]),('units',[1,F('22.5'),30,36,60,100])]:
        breaks=set(map(F,[xs[0],xs[-1]]))
        for a,b in zip(xs,xs[1:]):
            for i,j in combinations(NOM,2):
                fa=cost(i,key,a)-cost(j,key,a)
                fb=cost(i,key,b)-cost(j,key,b)
                assert fa and fb
                if fa*fb<0:
                    t=(a*fb-b*fa)/(fb-fa)
                    y=cost(i,key,t)
                    assert y==cost(j,key,t)
                    found.append((key,i+j,t,y))
                    breaks.add(t)
        knots=sorted(breaks)
        for a,b in zip(knots,knots[1:]):
            r=None
            for t in [(2*a+b)/3,(a+2*b)/3]:
                q="".join(sorted(NAMES,key=lambda i:cost(i,key,t)))
                if r is not None: assert r==q
                r=q
            ordered.append((key,a,b,r))
    assert sorted(found)==sorted((r['path'],r['pair'],F(r['x']),F(r['score'])) for r in cross)
    assert ordered==[(r['path'],F(r['left']),F(r['right']),r['strict_order']) for r in ranks]
    print("PASS  All",len(found),"crossings and",len(ordered),"open intervals by knot interpolation")


def dual(c, v, t):
    # A TV shift reduces any capped expectation by at most t times its range.
    # Maximize these lower bounds over cap levels. At the donor cutoff it is tight.
    return max(sum(p*min(z,a) for z,p in zip(c,v))-t*(a-min(c)) for a in c)


def check_radii():
    counts=Counter()
    for row in read('radii'):
        i,j=row['pair']
        a,b=physical(i),physical(j)
        mode=row["mode"]
        counts[(i,j,mode)]+=1
        assert cost(j)-cost(i)==F(row['gap'])>0
        def objective(t):
            e = t if mode=="mitigation" else 0
            r=[max(0,v-e)-min(1,u+e) for u,v in zip(a[4:],b[4:])]
            mix=dual(r,MIX,t if mode in ["mix","joint"] else 0)
            return dual([v-u for u,v in zip(a[:4],b[:4])]+[mix],EQUAL,
                        t if mode in ["weights","joint"] else 0)
        l,h=row["positive_endpoint"],row["nonpositive_endpoint"]
        if l=="none":
            assert h=="none" and objective(F(1))>0
        else:
            l,h=F(l),F(h)
            assert 0<=l<h<=1 and h-l==F(1,2**48) and objective(l)>0>=objective(h)
    assert counts==Counter((i,j,m) for i,j in combinations(NOM,2) for m in ARMS+["mitigation"])
    print("PASS  40 robustness brackets or exclusions via TV dual bounds")


def certs():
    seen=set()
    possible={mode:set() for mode in ARMS}
    for r in read("certificates"):
        mode,order=r["mode"],r["order"]
        assert (mode,order) not in seen
        seen.add((mode,order))
        y=list(map(int,r["coefficients"].split()))
        assert min(y)>=0 and sum(y)>0
        z=[F(t,sum(y)) for t in y]
        cols=[values(i,mode) for i in order]
        if r["status"]=="possible":
            scores=[inner(c,z) for c in cols]
            assert min(b-a for a,b in zip(scores,scores[1:]))==F(r['margin'])>0
            possible[mode].add(order)
        else:
            assert r['status']=="excluded"
            # Expand a nonnegative combination of adjacent gaps in policy coordinates.
            k=[-z[0],z[0]-z[1],z[1]-z[2],z[2]-z[3],z[3]]
            assert len(z)==4
            assert -max(inner(k,c) for c in zip(*cols))==F(r['margin'])>=0
    assert seen==set(product(ARMS, map("".join,permutations(NAMES))))
    print("PASS  360 rational certificates. Possible counts",*[len(possible[m]) for m in ARMS])
    return possible


def recount(possible):
    def parts(r):
        c=[0]+sorted(r.sample(range(1,1000),4))+[1000]
        return [y-x for x,y in zip(c,c[1:])]
    a,b=random.Random(250922663),random.Random(20261228)
    data="".join(" ".join(map(str,parts(a)+parts(b)))+"\n" for _ in range(16384))
    with TemporaryDirectory() as td:
        exe=Path(td)/'count'
        subprocess.run([os.environ.get("CXX","c++"),"-std=c++17","-O2",str(HERE/"recount.cpp"),"-o",str(exe)],check=True)
        output=subprocess.run([str(exe)],input=data,text=True,capture_output=True,check=True).stdout.splitlines()
    g=output.index("end")
    assert output[g+16385].split()[0] in list("012") and output[-1]=="end"
    counts=Counter()
    for design,ls in [('grid',output[:g]),('sample',output[g+16385:-1])]:
        for line in ls:
            arm,order,cnt=line.split()
            mode=ARMS[int(arm)]
            assert order in possible[mode]
            counts[(design,mode,order)]+=int(cnt)
    def code(s):
        return sum(2*3**(9-k) for k,(x,y) in enumerate(combinations(NOM,2)) if s.index(x)>s.index(y))
    rows=read('draws')
    assert len(rows)==16384
    for r,line in zip(rows,output[g+1:g+16385],strict=True):
        assert [int(r[m]) for m in ARMS]==[code(o) for o in line.split()]
    hist=read("orders")
    assert len(hist)==len(counts)
    for r in hist:
        s=r["order"].replace("<","")
        assert int(r['code'])==code(s)
        assert counts[(r['design'],r['mode'],s)]==int(r['count'])>0
    summaries=read("summary")
    assert Counter((r["design"],r["mode"]) for r in summaries)==Counter(product(["grid","sample"],ARMS))
    for r in summaries:
        group={(s,c) for (d,m,s),c in counts.items() if (d,m)==(r['design'],r['mode'])}
        n=sum(c for s,c in group)
        assert int(r['n'])==n==(16384 if r["design"]=="sample" else 3876**(1+(r["mode"]=="joint")))
        assert int(r["exact"])==sum(c for s,c in group if s==NOM)
        assert all(int(r["first_"+i])==sum(c for s,c in group if s[0]==i) for i in NAMES)
        assert all(int(r[t])==0 for t in ("tied_first","any_tie","tied_pairs"))
        for k,field in [(1,"agreeing_pairs"),(2,"sum_agreement_squared")]:
            assert int(r[field])==sum(c*sum(NOM.index(i)<NOM.index(j) for i,j in combinations(s,2))**k for s,c in group)
    print("PASS  C++ recount of 15,031,128 grid evaluations and 49,152 sampled orders")
    print("PASS  Every sampled outcome, histogram bin and summary statistic")


def historical():
    # Midpoint-free Simpson integration in z space. Split at clipping knots.
    from math import exp,sqrt,pi
    def clipped(mean,sig,low,high):
        pts=sorted({-12,12,*[max(-12,min(12,(x-mean)/sig)) for x in (low,high)]})
        def f(x):
            v=min(1,max(0,(mean+sig*x-low)/(high-low)))
            return v*exp(-x*x/2)/sqrt(2*pi)
        n=8192
        ans=0
        for l,h in zip(pts,pts[1:]):
            dx=(h-l)/n
            ans+=dx*(f(l)+f(h)+sum((2+2*(j%2))*f(l+j*dx) for j in range(1,n)))/3
        return ans
    printed=[[326,324,329],[414,412,417],[408,406,411],[482,479,485],[538,535,540]]
    for row,original,i in zip(read('historical'),printed,NAMES,strict=True):
        assert row['id']==i and [F(x)*1000 for x in list(row.values())[1:4]]==original
        l,f,p,h,res=DATA[i]
        other=clipped(exp(-.2)+float(l)-.82,.05,.2,10)+clipped(float(p),.05,0,3)+clipped(float(h),.1,0,20)
        risk=sum(a*b for a,b in zip(res,[.3,.25,.15,.15,.15]))/100
        for case,noise,mult in [('public',10,100),('sign_fixed',10,100),('noise_fixed',.1,100),('points',.1,1)]:
            fail=clipped(2+mult*(float(f)-2),noise,0,20)
            result=(other+fail+(1-risk if case=='public' else risk))/5
            assert abs(result-float(row[case]))<6e-11
        assert not float(row['printed_low'])<=float(row['public'])<=float(row['printed_high'])
    print("PASS  20 historical and sensitivity expectations by numerical integration")


if __name__=="__main__":
    profiles()
    paths()
    check_radii()
    recount(certs())
    historical()
