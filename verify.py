#!/usr/bin/env python3
"""Exact finite tests for the real-place criterion. Python 3.9+, standard library.

A successful run checks the stated small models, never the infinite or
geometric theorems. All failures raise even under 'python -O'.
"""

from collections import Counter, deque
from fractions import Fraction
from itertools import permutations, product
from math import comb, gcd, lcm

COUNTS = Counter()


def check(label, statement, *witness):
    if not statement:
        raise ArithmeticError((label, witness))
    COUNTS[label] += 1


def real_places():
    # Q(t), cut at -sqrt(2), 0, +sqrt(2). The four samples lie in the
    # four open cells. The first entry cuts at BOTH conjugates.
    samples = (-2, -1, 1, 2)
    a = [t*t - 2 for t in samples]
    b = [t for t in samples]
    cells = []
    for eps, eta in product((-1, 1), repeat=2):
        cells.append(sum((1 << j) for j in range(4)
                         if eps*a[j] < 0 and eta*b[j] < 0))
    check("real arc selectors", sorted(cells) == [1, 2, 4, 8], cells)
    check("real arc selectors",
          {sum(x*y for x, y in zip(bits, cells))
           for bits in product(range(2), repeat=4)} == set(range(16)))
    # The norm of a+b*sqrt(t) is the determinant of multiplication.
    # At positive t its sign is the parity of the two real signs. At
    # negative t there is no real sheet and every nonzero norm is positive.
    for t, u, v in product(samples, range(-12, 13), range(-12, 13)):
        norm = u*u-t*v*v
        if norm == 0:
            continue
        if t > 0:
            # Count negative u +/- v*sqrt(t) by exact comparison of squares.
            if u*u < t*v*v:
                negatives = 1
            else:
                negatives = 2*int(u < 0)
        else:
            negatives = 0
        check("quadratic norm signs", int(norm < 0) == negatives % 2, t, u, v)
    # Pullback to refined cuts, including two local orderings restricting
    # to the same global cut. Its image is constant on each fibre.
    for sizes in product((1, 2), repeat=4):
        projection = [j for j, size in enumerate(sizes) for _ in range(size)]
        image = {tuple(x[j] for j in projection) for x in product((0, 1), repeat=4)}
        possible = {y for y in product((0, 1), repeat=len(projection))
                    if all(y[i] == y[j] for i in range(len(y)) for j in range(i)
                           if projection[i] == projection[j])}
        check("archimedean image", image == possible and len(image) == 16, sizes)
    for t in [Fraction(n, d) for n in range(-10, 11) for d in range(1, 8)]:
        if t not in (0, 1):
            check("real Steinberg", not (t < 0 and 1-t < 0), t)
    # Trace of bit functions on finite sheets. The fibre multiplicities
    # include even positive counts where trace of the constant one fails.
    for counts in product(range(4), repeat=4):
        image = {0}
        for j, n in enumerate(counts):
            for _ in range(n):
                image |= {x ^ (1 << j) for x in image}
        bad = sum(1 << j for j, n in enumerate(counts) if not n)
        check("clopen sheet traces", image == {x for x in range(16) if not x & bad},
              counts, image)
        for x, c in product(range(16), range(-4, 5)):
            multiple = x if c % 2 else 0
            check("real Euler test", (multiple in image) == (not (multiple & bad)),
                  x, c, counts)


def generalized_binomial(n, j):
    if j < 0:
        return 0
    return comb(n, j) if n >= 0 else pow(-1, j) * comb(j-n-1, j)


def symmetric_coefficient(even, odd, n):
    # Superdimension from monomials in an even and an odd basis.
    result = 0
    for j in range(min(odd, n)+1):
        m = n-j
        bosons = comb(even+m-1, m) if even else int(m == 0)
        result += pow(-1, j) * comb(odd, j) * bosons
    return result


def euler():
    for even, odd in product(range(33), repeat=2):
        c = even-odd
        for n in range(18):
            check("graded symmetric powers",
                  symmetric_coefficient(even, odd, n) ==
                  pow(-1, n) * generalized_binomial(-c, n), even, odd, n)
        if not c:
            continue
        for ell in (2, 3, 5, 7, 11):
            s = 1
            while c % (s*ell) == 0:
                s *= ell
            check("Euler prime powers",
                  symmetric_coefficient(even, odd, s) % ell == (c//s) % ell != 0,
                  even, odd, s)
            for n in range(1, s):
                check("Euler prime powers", symmetric_coefficient(even, odd, n) % ell == 0,
                      even, odd, n, ell)
            if ell == 2 and c % 2 == 0:
                # Galois-invariant multiset of a conjugate pair.
                check("even symmetric powers",
                      [(a, s-a) for a in range(s+1) if a == s-a] == [(s//2, s//2)], s)
    for n in range(1, 65):
        for d in range(1, n+1):
            check("hypersurface Euler characteristic",
                  1-generalized_binomial(n-d, n) == 1, n, d)
    # The exponent bound for each source is |c| at even c and 2|c|
    # at odd c. Its gcd across the sources divides every even combination.
    for c1, c2 in product(range(-12, 13), repeat=2):
        bound = gcd(abs(c1)*(1 + c1 % 2), abs(c2)*(1 + c2 % 2))
        if not bound:
            continue
        for r, t in product(range(-3, 4), repeat=2):
            c = r*c1+t*c2
            check("final devissage", (c if c % 2 == 0 else 2*c) % bound == 0,
                  c1, c2, r, t)
    # Guard against the false inference that killing the sign kernel
    # necessarily kills the group at the same even exponent.
    check("non-split parity control", all(2*x % 4 == 0 for x in (0, 2))
          and 2*1 % 4 != 0)


def lattices():
    for ell, modulus in product((2, 3, 5), (2, 3, 4, 5)):
        vectors = list(product(range(modulus), repeat=ell))
        augmentation_kernel = {x for x in vectors if sum(x) % modulus == 0}
        differences = set()
        for x in vectors:
            dx = tuple((a-b) % modulus for a, b in zip(x, x[-1:]+x[:-1]))
            differences.add(dx)
            check("cyclic lattices", (not any(dx)) == (len(set(x)) == 1), x, modulus)
        check("cyclic lattices", differences == augmentation_kernel, ell, modulus)
    # A fixed class modulo the diagonal over F_ell may fail to lift to
    # an invariant in the integral lattice. Test reduction from a high
    # enough finite level. n! kills the obstructions, using order here.
    phantom = False
    for n in range(2, 5):
        for p in permutations(range(n)):
            order = 1
            for j in range(n):
                k, length = p[j], 1
                while k != j:
                    k, length = p[k], length+1
                order = lcm(order, length)
            for ell in (2, 3, 5):
                modulus = ell
                while order % modulus == 0:
                    modulus *= ell
                at_one = set()
                for v in product(range(ell), repeat=n-1):
                    w = (0,)+v
                    if all(w[j] == w[p[j]] for j in range(n)):
                        at_one.add(w)
                reduced = set()
                for v in product(range(modulus), repeat=n-1):
                    w = (0,)+v
                    if len({(w[p[j]]-w[j]) % modulus for j in range(n)}) == 1:
                        reduced.add(tuple(x % ell for x in w))
                check("puncture invariant lifts", reduced == at_one, n, ell, p)
                if n == ell == 2 and p == (1, 0):
                    phantom = (0, 1) not in reduced and (1-0) % 2 == (0-1) % 2
    check("puncture invariant lifts", phantom)


def finite_field_trace(p):
    # F_{p^p} via X^p-X-1, Artin-Schreier with no F_p root.
    q = pow(p, p)
    digits = [tuple((n // pow(p, j)) % p for j in range(p)) for n in range(q)]

    def encode(ds):
        return sum((a % p)*pow(p, j) for j, a in enumerate(ds))

    def multiply(a, b):
        c = [0]*(2*p-1)
        for j, u in enumerate(digits[a]):
            for k, v in enumerate(digits[b]):
                c[j+k] += u*v
        for j in range(2*p-2, p-1, -1):
            c[j-p+1] += c[j]
            c[j-p] += c[j]
        return encode(c[:p])

    add = [[encode([u+v for u, v in zip(digits[x], digits[y])])
            for y in range(q)] for x in range(q)]
    mul = [[multiply(x, y) for y in range(q)] for x in range(q)]
    frob = [mul[x][x] if p == 2 else mul[mul[x][x]][x] for x in range(q)]
    for x in range(1, q):
        check("wild residue fields", len(set(mul[x])) == q, p, x)
    for rest in product(range(1, q), repeat=p-1):
        # Even without requiring the cotangent cocycle, automorphism
        # independence forces a nonzero value for the weighted trace.
        coefficients = (1,)+rest
        values = set()
        for a in range(q):
            acc, b = 0, a
            for c in coefficients:
                acc, b = add[acc][mul[c][b]], frob[b]
            values.add(acc)
        check("wild trace parameters", len(values) > 1, p, coefficients)
        if len(set(coefficients)) == 1:
            check("wild trace parameters", values == set(range(p)), p, values)
    for x in range(q):
        # Check the residue Frobenius and its fixed field.
        orbit, c = [], x
        for _ in range(p):
            orbit.append(c)
            c = frob[c]
        check("wild residue fields", c == x and len(set(orbit)) == (1 if x < p else p), p, x)


def local_degrees():
    for e1, e2, f, shear in product(range(1, 6), range(1, 6), range(1, 6), range(-2, 3)):
        d = e1*e2*f
        for r, s, t, u in product(range(-2, 3), repeat=4):
            left = f*((e1*r)*(shear*t+e2*u)-(e1*t)*(shear*r+e2*s))
            check("flag degree determinants", left == d*(r*u-s*t), d, r, s, t, u)
        for prime, m in ((2, 2), (3, 3), (2, 4), (5, 5), (2, 8), (3, 9)):
            # The divisible group A is prime-primary. Dividing by d as
            # a rational number could give an inadmissible denominator.
            size = m
            remaining = d
            while remaining % prime == 0:
                remaining //= prime
                size *= prime
            preimages = Counter((d*j) % size for j in range(size))
            targets = {a*(size//m) for a in range(m)}
            check("trace on divisible coefficients", set(preimages) == targets and
                  set(preimages.values()) == {size//m}, d, m)
            check("finite-level division control",
                  len({(d*a) % m for a in range(m)}) == m//gcd(m, d), d, m)


def divergence(n, edges, weights, p):
    out = [0]*n
    for (i, j), a in zip(edges, weights):
        out[i] += a
        out[j] -= a
    return tuple(x % p for x in out)


def connected(n, edges):
    seen = {0}
    pending = [0]
    while pending:
        i = pending.pop()
        for a, b in edges:
            if i in (a, b):
                other = b if i == a else a
                if other not in seen:
                    seen.add(other)
                    pending.append(other)
    return len(seen) == n


def route(n, edges, demands, p):
    links = [[] for _ in range(n)]
    for k, (i, j) in enumerate(edges):
        links[i].append((j, k, 1))
        links[j].append((i, k, -1))
    tree = {0: None}
    pending = deque([0])
    while pending:
        i = pending.popleft()
        for j, k, sign in links[i]:
            if j not in tree:
                tree[j] = (i, k, -sign)
                pending.append(j)
    d = list(demands)
    result = [0]*len(edges)
    for j in reversed(list(tree)[1:]):
        i, k, sign = tree[j]
        result[k] = -sign*d[j] % p
        d[i] += d[j]
    return result


def graphs():
    # Route all zero-sum demands in all connected simple graphs to order 4.
    for n in range(1, 5):
        pairs = [(j, i) for i in range(n) for j in range(i+1, n)]
        for selection in product(range(2), repeat=len(pairs)):
            edges = [e for e, use in zip(pairs, selection) if use]
            if not connected(n, edges):
                continue
            for p in (2, 3, 5):
                for rest in product(range(p), repeat=n-1):
                    d = ((-sum(rest)) % p,)+rest
                    w = route(n, edges, d, p)
                    check("exceptional routing",
                          divergence(n, edges, w, p) == tuple(-x % p for x in d),
                          n, edges, d, p)
    # Two places 0,1 and three horizontal prime divisors 2,3,4.
    # Suppress the bivalent closed point in each connection. A local
    # balance alone would omit the last three vertex equations.
    edges = list(product(range(2), range(2, 5)))
    for p in (2, 3):
        with_missing_horizontal = False
        for selection in product(range(2), repeat=len(edges)):
            kept = [e for e, use in zip(edges, selection) if use]
            vectors = list(product(range(p), repeat=len(kept)))
            flows = []
            for w in vectors:
                d = divergence(5, kept, w, p)
                if not any(d):
                    flows.append(w)
                if not any(d[:2]) and any(d[2:]):
                    with_missing_horizontal = True
            gradients = {tuple((f[j]-f[i]) % p for i, j in kept)
                         for f in product(range(p), repeat=5)}
            for w in vectors:
                is_zero = all(sum(a*b for a, b in zip(w, z)) % p == 0 for z in flows)
                check("global flow duality", is_zero == (w in gradients), p, kept, w)
        check("horizontal equation control", with_missing_horizontal, p)
    # Two source paths, one contains a contracted edge. Check each edge
    # cochain against all flows, including both orientations.
    source = [(0, 1), (1, 2), (3, 2), (3, 4), (4, 0), (0, 2)]
    target = [(0, 1), (1, 2), (2, 0)]
    vertex_map = [0, 0, 1, 2, 0]
    converted = []
    for i, j in source:
        a, b = vertex_map[i], vertex_map[j]
        if a == b:
            converted.append((0, 0))
        elif (a, b) in target:
            converted.append((target.index((a, b)), 1))
        else:
            converted.append((target.index((b, a)), -1))
    for p in (2, 3, 5):
        for w in product(range(p), repeat=len(source)):
            if any(divergence(5, source, w, p)):
                continue
            traced = [0]*3
            for value, (index, sign) in zip(w, converted):
                traced[index] += sign*value
            check("trace preserves balance", not any(divergence(3, target, traced, p)), w, p)
            for omega in product(range(p), repeat=3):
                left = sum(z*x for z, x in zip(omega, traced))
                right = sum(value*sign*omega[index]
                            for value, (index, sign) in zip(w, converted))
                check("pullback and contraction", left == right, w, omega)


def diagrams():
    # Affine torsors A -> EA <- E, A -> E'A <- E'. Require the two
    # squares for E -> E' and EA -> E'A to commute, then transport
    # from A by inverse pullback, testing all shifts.
    for p in (2, 3, 5, 7):
        for ag, ah, eg, fh in product(range(p), repeat=4):
            gh = (ah-ag) % p
            ef = (eg+gh-fh) % p
            for base in range(p):
                e, f = (base+ag-eg) % p, (base+ah-fh) % p
                check("compatible constants", (e+ef) % p == f, p, base, ag, ah, eg, fh)
            check("parallel arrows",
                  [x for x in range(p) if (x+fh-eg-gh) % p == 0] == [ef], p, ef)
    # Separate conjugation in S3, S4 and A4. For each generated H and
    # every Sylow subgroup J of H, each prime-power component admits its
    # own conjugator. The two components need not have a joint one.
    separate_only = False
    for n, ell, even_only in ((3, 2, False), (4, 2, False), (4, 3, True)):
        unit = tuple(range(n))

        def multiply(g, h):
            return tuple(g[h[i]] for i in range(n))

        def inv(g):
            return tuple(g.index(i) for i in range(n))

        def closure(gens):
            group = {unit}
            stack = [unit]
            while stack:
                g = stack.pop()
                for h in gens:
                    a = multiply(g, h)
                    if a not in group:
                        group.add(a)
                        stack.append(a)
            return frozenset(group)

        def parity(g):
            return sum(g[i] > g[j] for i in range(n) for j in range(i+1, n)) % 2

        def prime_part(g):
            m = len(closure([g]))
            rest = m
            while rest % ell == 0:
                rest //= ell
            power = next(t for t in range(m+1) if t % rest == 0 and t % (m//rest) == 1 % (m//rest))
            v = unit
            for _ in range(power):
                v = multiply(v, g)
            return v

        group = [g for g in permutations(unit) if not even_only or parity(g) == 0]
        if even_only:
            # Label (123)^j V4 by j, distinguishing the two generators of C3.
            klein = closure([(1, 0, 3, 2), (2, 3, 0, 1)])
            cycle = (1, 2, 0, 3)
            reps = (unit, cycle, multiply(cycle, cycle))
            image = {multiply(rep, h): j for j, rep in enumerate(reps) for h in klein}
            check("cyclic quotient labels", set(image) == set(group)
                  and len(klein) == 4 and image[cycle] == 1 and image[inv(cycle)] == 2)
        else:
            image = {g: parity(g) for g in group}
        for g, h in product(group, repeat=2):
            check("cyclic quotient labels",
                  image[multiply(g, h)] == (image[g]+image[h]) % ell, g, h)

        pairs = successes = common = separate = 0
        for tau in range(1, ell):
            possible = [g for g in group if image[g] == tau]
            for g1, g2 in product(possible, repeat=2):
                pairs += 1
                H = closure([g1, g2])
                size = 1
                while len(H) % (ell*size) == 0:
                    size *= ell
                sylows = {J for x, y in product(H, repeat=2)
                          for J in [closure([x, y])] if len(J) == size}
                check("Sylow existence", bool(sylows), H, size)
                for J in sylows:
                    conjugators = []
                    for g in (g1, g2):
                        u = prime_part(g)
                        check("prescribed generator", u in closure([g]) and image[u] == tau,
                              g, u, tau)
                        choices = set()
                        for h in H:
                            conjugate = multiply(multiply(h, u), inv(h))
                            if conjugate in J:
                                successes += 1
                                check("prescribed generator", image[conjugate] == tau,
                                      g, h, conjugate, tau)
                                choices.add(h)
                        check("separate conjugation", choices, g1, g2, J)
                        conjugators.append(choices)
                    if conjugators[0] & conjugators[1]:
                        common += 1
                    else:
                        separate += 1
                        separate_only = True
        if even_only:
            counts = pairs, successes, common, separate
            check("A4 enumeration", counts == (32, 624, 8, 96), counts)
    check("separate conjugation control", separate_only)


def slope(v):
    return Fraction(v[1], sum(v))


def det(v, w):
    return v[0]*w[1]-w[0]*v[1]


def add(v, w, r=1, s=1):
    return (r*v[0]+s*w[0], r*v[1]+s*w[1])


def rays():
    [left, right] = [(1, 0), (0, 1)]
    adjacent = {(left, right)}
    for h, k in product(range(1, 35), repeat=2):
        if gcd(h, k) != 1:
            continue
        lo, hi = left, right
        r, s = h, k
        while r != s:
            if r > s:
                hi = add(lo, hi)
                r -= s
            else:
                lo = add(lo, hi)
                s -= r
            check("ray extraction", det(lo, hi) == 1 and add(lo, hi, r, s) == (h, k),
                  lo, hi, h, k)
            adjacent.add((lo, hi))
        check("primitive rays", r == 1 and add(lo, hi) == (h, k), h, k)
    for lo, hi in adjacent:
        for w, n in ((lo, hi), (hi, lo)):
            for a, b, d in product(range(1, 4), range(4), range(1, 4)):
                x, y = (w[0]*a, w[1]*a), add(w, n, b, d)
                check("one-sided crossings", det(x, y) == a*d*det(w, n)
                      and det(w, y)*det(w, n) > 0 and det(y, n)*det(w, n) >= 0,
                      w, n, x, y)
    for a, b, c, d in product(range(6), repeat=4):
        u, v = (a, c), (b, d)
        delta = det(u, v)
        if not delta:
            continue
        exponents = {(a*i+c*j, b*i+d*j) for i, j in product(range(5), repeat=2)}
        check("transpose on exponents", len(exponents) == 25, u, v)
        ts = [slope(add(u, v, 8-j, j)) for j in range(9)]
        for x, y in zip(ts, ts[1:]):
            check("slope orientation", (y-x)*delta > 0, u, v, x, y)
        for p in (2, 3, 5):
            for x, y in product(range(p), repeat=2):
                # Independent edge integrals in the chain projected to
                # A0 -> P -> A1, allowing the reverse walk and contractions.
                def vertex(t):
                    return 0 if t == 0 else 2 if t == 1 else 1
                jvals = [0, x, x+y]
                integral = 0
                for s, t in zip(ts, ts[1:]):
                    i, j = vertex(s), vertex(t)
                    if i != j:
                        integral += (1 if i < j else -1)*(x, y)[min(i, j)]
                    check("projected walk integrals",
                          (integral - jvals[j] + jvals[vertex(ts[0])]) % p == 0,
                          u, v, x, y, s, t)


def main():
    real_places()
    euler()
    lattices()
    finite_field_trace(2)
    finite_field_trace(3)
    local_degrees()
    graphs()
    diagrams()
    rays()
    for label, count in sorted(COUNTS.items()):
        print(f"PASS {label:<34} {count:>8,}")
    print(f"PASS {len(COUNTS)} finite test families, {sum(COUNTS.values()):,} checks.")
    print("Scope: exact finite models only. No formal proof or verification of cited theorems.")


if __name__ == "__main__":
    main()
