"""Numerical model for synthetic SFQ sensitivity analysis. See README.md for the estimands."""
from __future__ import annotations

import csv
import json
import math
import random
from fractions import Fraction as Q
from itertools import combinations
from pathlib import Path

import numpy as np

HOME = Path(__file__).resolve().parent
D = json.loads((HOME / "design.json").read_text(encoding="utf8"))
POL = {p["id"]: p for p in D["policies"]}
W, PI = ([Q(a, 100) for a in D[k]] for k in ("criterion_percent", "scenario_percent"))
E = {i: [Q(a, 100) for a in p["mitigation_percent"]] for i, p in POL.items()}
BASE, BOUNDS = D["baseline"], D["bounds"]
LOW, HIGH = map(Q, D["failure_multiplier_range"])
SCALE = math.lcm(100, *(b - a for a, b in BOUNDS))


def validate():
    def require(predicate, msg):
        if not predicate:
            raise ValueError(msg)
    require(len(POL) == len(D["policies"]) == 5, "Expected five unique policies")
    require(len(BASE) == len(BOUNDS) == 4 and all(a < b for a, b in BOUNDS), "Bounds")
    for w in (W, PI):
        require(len(w) == 5 and min(w) >= 0 and sum(w) == 1, "Invalid simplex")
    require(W == [Q(1, 5)]*5, "Reference weights must coincide with risk path at 1/5")
    require(BOUNDS[1][0] == 0 and 0 <= BASE[1] < BOUNDS[1][1], "Failure baseline")
    for i, p in POL.items():
        require(len(E[i]) == 5 and 0 <= min(E[i]) <= max(E[i]) <= 1, "Mitigation")
        require(len(p["add"]) == 4 and p["add"][1] >= 0, "Policy increments")
    require(LOW == 1 and HIGH > LOW, "Multiplier domain")
    require(D["seed_criteria"] != D["seed_scenarios"], "Use distinct seeds")
    for n in (D["grid_denominator"], D["sample_denominator"]):
        require(n % 20 == 0 and n*n*SCALE < 2**62, "Check anchoring or integer scale")


def dot(x, y):
    return sum(a*b for a, b in zip(x, y, strict=True))


def norm(x, a, b):
    if b <= a:
        raise ValueError("Zero or negative span")
    return Q(min(b, max(a, x))-a, b-a)


def friction(i, u=Q(1)):
    # u is a stress test of the policy increment. The baseline stays fixed.
    return [norm(x+d*(u if j == 1 else 1), *ab)
            for j, (x, d, ab) in enumerate(zip(BASE, POL[i]["add"], BOUNDS))]


def score(i, u=Q(1), w=W, pi=PI):
    return dot(w[:4], friction(i, u)) + w[4]*(1-dot(pi, E[i]))


def path(i, key, x):
    if key == "risk":
        return score(i, w=[(1-x)/4]*4+[x])
    return score(i, x)


def validate_strict():
    validate()
    if len({score(i) for i in POL}) != len(POL):
        raise ValueError("The reference ranking must be strict for this analysis")


validate_strict()
REF = "".join(sorted(POL, key=score))
PAIRS = list(combinations(REF, 2))


def failure_roots(i, j):
    """All isolated pair ties on the specified multiplier path, including tangent ties."""
    if POL[i]["add"][1] < POL[j]["add"][1]:
        i, j = j, i
    upper = BOUNDS[1][1]
    a, b = (Q(POL[k]["add"][1], upper) for k in (i, j))
    h = 1-Q(BASE[1], upper)
    g = score(i, 0)-score(j, 0)
    if a == b or W[1] == 0:
        return []
    if g == 0:
        raise ValueError("Plateau tie requires interval reporting")
    z = -g/W[1]
    if not 0 < z <= h*(1-b/a):
        return []
    roots = {z/(a-b)}
    if b:
        roots.add((h-z)/b)
    return sorted(r for r in roots if LOW <= r <= HIGH)


def risk_root(i, j):
    g = sum(friction(i))-sum(friction(j))
    r = dot(PI, E[j])-dot(PI, E[i])
    if g == 4*r:
        return []
    x = g/(g-4*r)
    return [x] if 0 <= x <= 1 else []


def worst(c, v, t):
    """Minimum of c dot p over total variation <= t around v, using exact rationals."""
    order = sorted(range(len(v)), key=c.__getitem__)
    # A cheapest coordinate can take all mass from the remaining coordinates.
    low = order[0]
    out = dot(c, v)
    for j in reversed(order[1:]):
        take = min(v[j], t)
        out -= take*(c[j]-c[low])
        t -= take
        if t == 0:
            break
    return out


def margin(i, j, t, mode):
    # Nominally i precedes j. Minimize score(j)-score(i).
    z = t if mode == "mitigation" else Q(0)
    d = [max(Q(0), a-z)-min(Q(1), b+z) for a, b in zip(E[i], E[j])]
    r = worst(d, PI, t if mode in ("mix", "joint") else Q(0))
    c = [b-a for a, b in zip(friction(i), friction(j))]+[r]
    return worst(c, W, t if mode in ("weights", "joint") else Q(0))


def bracket(i, j, mode):
    """Last strictly positive / first nonpositive dyadic endpoints."""
    l, r = Q(0), Q(1)
    if margin(i, j, r, mode) > 0:
        return ["none", "none"]
    for _ in range(D["bisection_steps"]):
        x = (l+r)/2
        if margin(i, j, x, mode) > 0:
            l = x
        else:
            r = x
    return [l, r]


def save(out, name, header, rows):
    with (out / (name+".csv")).open("w", encoding="ascii", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(rows)


def deterministic(out):
    save(out, "profiles", "id latency failure prompts support residual score stress100",
         [[i, *friction(i), 1-dot(PI, E[i]), score(i), score(i, HIGH)] for i in REF])
    data, orders, robust = [], [], []
    for key, begin, end, ties in [("risk", Q(0), Q(1), risk_root),
                                   ("units", LOW, HIGH, failure_roots)]:
        events = sorted((r, i+j) for i, j in PAIRS for r in ties(i, j))
        cuts = sorted({begin, end, *(r for r, _ in events)})
        for r, pair in events:
            data.append([key, pair, r, path(pair[0], key, r)])
        for a, b in zip(cuts, cuts[1:]):
            order = "".join(sorted(POL, key=lambda i: path(i, key, (a+b)/2)))
            orders.append([key, a, b, order])
    save(out, "crossings", "path pair x score", data)
    save(out, "intervals", "path left right strict_order", orders)
    for i, j in PAIRS:
        for mode in ("weights", "mix", "joint", "mitigation"):
            robust.append([i+j, mode, score(j)-score(i), *bracket(i, j, mode)])
    save(out, "radii", "pair mode gap positive_endpoint nonpositive_endpoint", robust)


def spacings(cuts, n):
    return [b-a for a, b in zip([0]+cuts, cuts+[n])]


def lattice(n):
    return np.array([spacings(list(c), n) for c in combinations(range(1, n), 4)],
                    dtype=np.int64)


def sample(seed, n, size):
    rng = random.Random(seed)
    rows = []
    for _ in range(size):
        cuts = set()
        while len(cuts) < 4:
            cuts.add(rng.randrange(1, n))
        rows.append(spacings(sorted(cuts), n))
    return np.array(rows, dtype=np.int64)


def codes(w, pi, n):
    """Exact integer scores. A trit per nominal pair, 0 agree, 1 tie, 2 reverse."""
    f = np.array([[int(SCALE*x) for x in friction(i)] for i in REF], dtype=np.int64)
    residual = np.array([[int(SCALE*(1-e)) for e in E[i]] for i in REF], dtype=np.int64)
    total = (w[..., :4] @ f.T)*n + w[..., 4:5]*(pi @ residual.T)
    code = np.zeros(total.shape[:-1], dtype=np.int32)
    for i, j in combinations(range(5), 2):
        code *= 3
        code += 1 + np.sign(total[..., i]-total[..., j]).astype(np.int32)
    return code


def decode(code):
    losses = {i: 0 for i in REF}
    digits = []
    for i, j in reversed(PAIRS):
        code, t = divmod(code, 3)
        digits.append(t)
        if t != 1:
            losses[i if t == 2 else j] += 1
    order = "<".join("=".join(sorted(i for i in REF if losses[i] == k))
                     for k in sorted(set(losses.values())))
    return order, digits.count(0), digits.count(1)


def explore(out):
    hist, metrics, ranks = [], [], []
    for design in ("grid", "sample"):
        n = D[design+"_denominator"]
        w0, pi0 = (np.array([int(n*v) for v in vec], dtype=np.int64) for vec in (W, PI))
        if design == "grid":
            w = pi = lattice(n)
        else:
            w, pi = (sample(D["seed_"+v], n, D["sample_size"]) for v in ("criteria", "scenarios"))
        for mode in ("weights", "mix", "joint"):
            if design == "grid" and mode == "joint":
                counts = np.zeros(3**10, dtype=np.int64)
                for a in range(0, len(w), 64):
                    block = codes(w[a:a+64, None, :], pi[None, :, :], n)
                    counts += np.bincount(block.ravel(), minlength=len(counts))
            else:
                code = codes(w0 if mode == "mix" else w, pi0 if mode == "weights" else pi, n)
                counts = np.bincount(code, minlength=3**10)
                if design == "sample":
                    ranks.append(code)
            first = {k: 0 for k in REF}
            tied_first = any_tie = agreements = square = tied_pairs = 0
            for c in np.flatnonzero(counts):
                order, a, t = decode(int(c))
                count = int(counts[c])
                hist.append([design, mode, c, order, count])
                top = order.split("<")[0]
                if len(top) == 1:
                    first[top] += count
                else:
                    tied_first += count
                any_tie += (t > 0)*count
                agreements += a*count
                square += a*a*count
                tied_pairs += t*count
            metrics.append([design, mode, int(counts.sum()), *first.values(), tied_first,
                            int(counts[0]), any_tie, agreements, tied_pairs, square])
    save(out, "orders", "design mode code order count", hist)
    save(out, "summary", "design mode n "+" ".join("first_"+i for i in REF)+
         " tied_first exact any_tie agreeing_pairs tied_pairs sum_agreement_squared", metrics)
    save(out, "draws", "weights mix joint", zip(*ranks))


