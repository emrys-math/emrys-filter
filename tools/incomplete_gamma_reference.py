"""References for the regularized incomplete gamma function P(a, x), for the test
ChiSquared.IncompleteGammaMatchesReferences in tests/Core/chi_squared.cpp.

Each is computed in 60-digit decimal arithmetic: by the power series of P, which is exact to that
precision, where a is small enough for its terms (up to 20000 here), and by Temme's expansion
(DLMF 8.12.3 and 8.12.7) with 14 orders of the exact coefficients of tools/temme_coefficients.py
for larger a. Where both apply (a = 200 and 5000, across |x - a| <= 0.4 a) they are checked to
agree, which they do to about 1e-34, so the expansion is exact to the digits printed. x is a
double, so each reference is for the argument the test passes.

    python tools/incomplete_gamma_reference.py
"""

import sys
from decimal import Decimal as D, getcontext
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import temme_coefficients as tc  # noqa: E402

getcontext().prec = 60
PI = D("3.14159265358979323846264338327950288419716939937510582097494459")


def lgamma_large(a):
    """log Gamma(a) for a >= 20 by Stirling's series."""
    b = tc.bernoulli(40)
    s = (a - D("0.5")) * a.ln() - a + (2 * PI).ln() / 2
    p = 1 / a
    for j in range(1, 18):
        s += D(b[2 * j].numerator) / D(b[2 * j].denominator) / (2 * j * (2 * j - 1)) * p
        p /= a * a
    return s


def lgamma(a):
    shift = D(0)
    while a < 20:
        shift -= a.ln()
        a += 1
    return lgamma_large(a) + shift


def p_series(a, x):
    term = 1 / a
    total = term
    n = 1
    while True:
        term *= x / (a + n)
        total += term
        if term < total * D(10) ** -55:
            break
        n += 1
    return total * (-x + a * x.ln() - lgamma(a)).exp()


def erfc(z):
    """erfc: Laplace's continued fraction for |z| > 5, the series of erf otherwise."""
    if abs(z) > 5:
        w = abs(z)
        tail = w
        for n in range(4000, 0, -1):
            tail = w + D(n) / 2 / tail
        value = (-w * w).exp() / PI.sqrt() / tail
        return value if z > 0 else 2 - value
    return erfc_series(z)


def erfc_series(z):
    """erfc for real z with |z| <= 5, by the series of erf in 120 digits."""
    with __import__("decimal").localcontext() as c:
        # The series cancels by exp(z^2); carry that many digits more.
        c.prec = 120 + int(float(z) ** 2 / 2.3)
        z = +z
        term = z
        total = z
        n = 0
        z2 = z * z
        while True:
            n += 1
            term *= -z2 / n
            add = term / (2 * n + 1)
            total += add
            if abs(add) < D(10) ** -(c.prec - 20):
                break
        result = 1 - 2 / PI.sqrt() * total
    return +result


C, _ = tc.coefficients(14, 40)
CD = [[D(v.numerator) / D(v.denominator) for v in ck] for ck in C]


def p_temme(a, x):
    t = (x - a) / a
    # phi / t^2 = sum_k (-1)^k t^k / (k + 2), |t| small here.
    psi = D(0)
    power = D(1)
    for k in range(200):
        psi += power / (k + 2)
        power *= -t
        if abs(power) < D(10) ** -70:
            break
    phi = t * t * psi
    eta = t * (2 * psi).sqrt()
    total = D(0)
    for k, ck in enumerate(CD):
        value = D(0)
        for v in reversed(ck):
            value = value * eta + v
        total += value / a**k
    s = (-a * phi).exp() / (2 * PI * a).sqrt() * total
    return erfc(-eta * (a / 2).sqrt()) / 2 - s


def emit(a, x, p):
    print(f"    Case{{{a:.17e}, {x:.17e}, {p:.25e}}},")


cases = []
# Moderate a: the series, which is exact, against which the expansion's own error shows, at the
# switch (a = 100) and beyond, across the range of |x - a| <= 0.4 a and past its edges.
for a in ("100", "20000"):
    a = D(a)
    for s in ("-0.45", "-0.4", "-0.2", "-0.05", "0", "0.01", "0.05", "0.2", "0.4", "0.45"):
        x = a * (1 + D(s))
        # Round x to a double, so the reference is for the argument the test passes.
        x = D(float(x))
        cases.append((a, x, p_series(a, x)))
# Huge a: the expansion in 60 digits, at x = a + k sqrt(a).
for a in ("1e12", "1e30", "1e300"):
    a = D(a)
    for k in ("-3", "-1", "0", "0.5", "2"):
        x = D(float(a + D(k) * a.sqrt()))
        a_d = D(float(a))
        cases.append((a_d, x, p_temme(a_d, x)))
# Check the expansion against the series where both apply.
worst = 0
for a in ("200", "5000"):
    a = D(a)
    for s in ("-0.4", "-0.1", "0", "0.1", "0.4"):
        x = a * (1 + D(s))
        ps, pt = p_series(a, x), p_temme(a, x)
        worst = max(worst, abs(ps - pt) / ps)
assert worst < D("1e-30"), worst
print(f"// series against expansion, worst relative difference: {worst:.1e}", file=sys.stderr)
# A reference below the least normal double, or a repeat where x rounds to a, adds nothing.
seen = set()
for a, x, p in cases:
    if p > D("1e-300") and (a, x) not in seen:
        seen.add((a, x))
        emit(a, x, p)
