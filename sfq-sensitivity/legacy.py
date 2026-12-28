"""Model expectations under a historical public snapshot and two unit conventions.

No empirical run is reconstructed. Frozen configuration and source locations
are in the README. Means here refer to the distribution in the public code.
"""
from math import erfc, exp, pi, sqrt
from model import BASE, BOUNDS, POL, PI, E, dot, save

TABLE = {"P":(".326",".324",".329"),"M":(".414",".412",".417"),
         "D":(".408",".406",".411"),"K":(".482",".479",".485"),
         "C":(".538",".535",".540")}


def expectation(mu, sd, lo, hi):
    def plus(t):
        z=(mu-t)/sd
        return (mu-t)*erfc(-z/sqrt(2))/2 + sd*exp(-z*z/2)/sqrt(2*pi)
    return (plus(lo)-plus(hi))/(hi-lo)


def model(i, reverse, fail_sd, multiplier):
    # Storage in ms, basis points, hundredths and tenths.
    base=[1000*exp(-0.2)]+BASE[1:]
    delta=POL[i]['add'].copy()
    delta[1]*=multiplier
    penalty=sum(expectation(m+x,s,*ab) for m,x,s,ab in
                zip(base,delta,[50,fail_sd,5,1],BOUNDS))
    residual=1-dot(PI,E[i])
    return (penalty+float(1-residual if reverse else residual))/5


def report(out):
    rows=[]
    for k,v in TABLE.items():
        cases=[model(k, *args) for args in [(True,1000,100),(False,1000,100),
                                           (False,10,100),(False,10,1)]]
        rows.append([k,*v,*[format(x,'.10f') for x in cases]])
    save(out,"historical","id printed printed_low printed_high public sign_fixed noise_fixed points",rows)
