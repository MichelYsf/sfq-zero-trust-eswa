"""Exact feasibility records for every strict ordering. No numerical solver required."""
from itertools import combinations, permutations
from math import gcd, lcm
from fractions import Fraction as Q
from model import E, REF, PI, dot, friction, score, save


def determinant(a):
    if not a:
        return 1
    if len(a) == 1:
        return a[0][0]
    return sum((-1)**j*z*determinant([row[:j]+row[j+1:] for row in a[1:]])
               for j, z in enumerate(a[0]))


def proof(d):
    """Search square submatrices for either a strict primal or a separating dual.

    With A a square submatrix, use signed cofactors to find nonnegative
    multiples of A^{-1} 1 and -(A^T)^{-1} 1. A failed search is an error,
    never a reason to classify an ordering as impossible.
    """
    scale = lcm(*(x.denominator for row in d for x in row))
    b = [[int(x*scale) for x in row] for row in d]
    m, n = len(b), len(b[0])
    for k in range(1, min(m, n)+1):
        for rows in combinations(range(m), k):
            for cols in combinations(range(n), k):
                a = [[b[i][j] for j in cols] for i in rows]
                det = determinant(a)
                if not det:
                    continue
                sign = 1 if det > 0 else -1
                cof = [[sign*(-1)**(i+j)*determinant(
                    [r[:j]+r[j+1:] for r in a[:i]+a[i+1:]])
                    for j in range(k)] for i in range(k)]
                x = [0]*n
                for j, h in enumerate(cols):
                    x[h] = sum(row[j] for row in cof)
                if min(x) >= 0:
                    gap = min(dot(x, row) for row in b)
                    if gap > 0:
                        return "possible", [v//gcd(*x) for v in x], Q(gap, scale*sum(x))
                y = [0]*m
                for i, h in enumerate(rows):
                    y[h] = -sum(cof[i])
                if min(y) >= 0:
                    gap = -max(dot(y, col) for col in zip(*b))
                    if gap >= 0:
                        return "excluded", [v//gcd(*y) for v in y], Q(gap, scale*sum(y))
    raise ArithmeticError("No checked certificate. Stop without classifying.")


def records(out):
    rows = []
    for mode in ("weights", "mix", "joint"):
        costs = {}
        for i in REF:
            if mode == "weights":
                costs[i] = friction(i)+[1-dot(E[i], PI)]
            elif mode == "mix":
                costs[i] = [score(i, pi=[int(s == j) for s in range(5)]) for j in range(5)]
            else:
                costs[i] = friction(i)+[1-x for x in E[i]]
        for perm in permutations(sorted(REF)):
            d = [[y-x for x, y in zip(costs[i], costs[j])] for i, j in zip(perm, perm[1:])]
            label, coeff, gap = proof(d)
            rows.append([mode, "".join(perm), label, " ".join(map(str, coeff)), gap])
    save(out, "certificates", "mode order status coefficients margin", rows)
