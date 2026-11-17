"""The coefficients of Temme's uniform asymptotic expansion of the incomplete gamma function, for
Core/ChiSquared.h.

DLMF 8.12.3, 8.12.4, and 8.12.7 (https://dlmf.nist.gov/8.12) write

    P(a, x) = erfc(-eta sqrt(a / 2)) / 2 - S(a, eta),
    Q(a, x) = erfc(eta sqrt(a / 2)) / 2 + S(a, eta),
    S(a, eta) ~ exp(-a eta^2 / 2) / sqrt(2 pi a) * sum_k c_k(eta) a^-k,

with lambda = x / a, eta^2 / 2 = lambda - 1 - log(lambda), and eta ~ lambda - 1 near 1 (8.12.1).
By 8.12.9 and 8.12.10, with mu = lambda - 1,

    c_0(eta) = 1 / mu - 1 / eta,
    c_k(eta) = (1 / eta) d/deta c_{k-1}(eta) + (-1)^k g_k / mu,

with g_k the coefficients of Stirling's series for Gamma (DLMF 5.11.3). Each c_k is analytic at
eta = 0, as a power series (8.12.11). This script computes the Taylor coefficients of each c_k in
eta exactly, in rational arithmetic, checks the first of them against c_0(0) = -1/3 and
c_1(0) = -1/540 (8.12.17) and others, reports the bound on the truncation error over the range
ChiSquared.h uses, and prints the table as C++.

    python tools/temme_coefficients.py            # the table, and the error bounds on stderr
    python tools/temme_coefficients.py --check    # only the checks and the bounds
"""

import sys
from decimal import Decimal, localcontext
from fractions import Fraction
from math import comb

# The range of eta where ChiSquared.h uses the expansion, |x - a| <= 0.4 a, is |eta| <= ETA_MAX.
ETA_MAX = 0.4709
# The least a where it uses it.
A_MIN = 100
# The relative error the truncation is held to, below the epsilon of an 80-bit long double.
TARGET = 1e-21
# How many orders in 1 / a, and the degree of the series computed before truncation.
ORDERS = 10
DEGREE = 70


def mul(p, q, n):
    r = [Fraction(0)] * n
    for i, pi in enumerate(p[:n]):
        if pi:
            for j, qj in enumerate(q[: n - i]):
                r[i + j] += pi * qj
    return r


def inverse(p, n):
    """1 / p for a series with p[0] != 0."""
    r = [Fraction(0)] * n
    r[0] = 1 / p[0]
    for k in range(1, n):
        r[k] = -sum(p[j] * r[k - j] for j in range(1, min(k, len(p) - 1) + 1)) / p[0]
    return r


def power(p, e, n):
    """p^e for a rational e and a series with p[0] == 1, by the binomial series."""
    assert p[0] == 1
    d = p[:]
    d[0] = Fraction(0)
    result = [Fraction(0)] * n
    result[0] = Fraction(1)
    term = [Fraction(1)] + [Fraction(0)] * (n - 1)
    coefficient = Fraction(1)
    for k in range(1, n):
        coefficient = coefficient * (e - (k - 1)) / k
        term = mul(term, d, n)
        if not any(term):
            break
        result = [r + coefficient * t for r, t in zip(result, term)]
    return result


def bernoulli(m):
    b = [Fraction(1)]
    for k in range(1, m + 1):
        b.append(-sum(comb(k + 1, j) * b[j] for j in range(k)) / (k + 1))
    return b


def stirling(n):
    """g_0, ..., g_{n-1}: Gamma(a) ~ exp(-a) a^a sqrt(2 pi / a) sum_k g_k a^-k (DLMF 5.11.3)."""
    b = bernoulli(2 * n + 2)
    # log of the sum is sum_j B_2j / (2j (2j - 1)) a^(1 - 2j), a series in 1 / a.
    log_series = [Fraction(0)] * n
    for j in range(1, n):
        if 2 * j - 1 < n:
            log_series[2 * j - 1] = b[2 * j] / (2 * j * (2 * j - 1))
    # exp of a series with no constant term.
    result = [Fraction(0)] * n
    result[0] = Fraction(1)
    term = [Fraction(1)] + [Fraction(0)] * (n - 1)
    factorial = Fraction(1)
    for k in range(1, n):
        term = mul(term, log_series, n)
        factorial *= k
        result = [r + t / factorial for r, t in zip(result, term)]
    return result


def mu_of_eta(n):
    """mu = lambda - 1 as a series in eta, inverting eta = mu sqrt(2 (mu - log(1 + mu)) / mu^2)."""
    m = n + 2
    # 2 (mu - log(1 + mu)) / mu^2 = sum_{k>=0} 2 (-1)^k mu^k / (k + 2).
    f = [Fraction(2 * (-1) ** k, k + 2) for k in range(m)]
    g = power(f, Fraction(1, 2), m)  # eta = mu g(mu)
    ginv = inverse(g, m)
    # Lagrange inversion: [eta^j] mu = (1 / j) [mu^(j-1)] g(mu)^-j.
    mu = [Fraction(0)] * m
    gp = [Fraction(1)] + [Fraction(0)] * (m - 1)
    for j in range(1, m):
        gp = mul(gp, ginv, m)
        mu[j] = gp[j - 1] / j
    return mu[:n]


def coefficients(orders, degree):
    """c_k(eta) as Taylor coefficients, k < orders, each to the given degree."""
    n = degree + 2 * orders + 4
    mu = mu_of_eta(n + 2)
    # mu / eta, a series starting at 1, and its inverse: 1 / mu = (1 / eta) (eta / mu).
    over = inverse(mu[1:], n + 1)  # eta / mu
    g = stirling(orders + 1)
    # Each c_k is kept as a Laurent series times eta^-1: c = (1 / eta) * s, and s[0] must be 0.
    s = [over[i] - (1 if i == 0 else 0) for i in range(n)]  # c_0 = (eta / mu - 1) / eta
    assert s[0] == 0
    c = [s[1:]]
    for k in range(1, orders):
        previous = c[-1]
        # (1 / eta) d/deta c_{k-1}: c_{k-1} = sum p_i eta^i gives sum i p_i eta^(i - 2).
        derivative = [i * previous[i] for i in range(len(previous))]  # coefficients of eta^(i-2)
        # (-1)^k g_k / mu = (-1)^k g_k (1 / eta) over.
        sign = (-1) ** k * g[k]
        # Combine as a series in eta starting at eta^-2 and eta^-1, which must cancel.
        length = min(len(derivative), len(over) + 1)
        shifted = [Fraction(0)] * length  # coefficient of eta^(i - 2)
        for i in range(length):
            shifted[i] += derivative[i]
            if i >= 1 and i - 1 < len(over):
                shifted[i] += sign * over[i - 1]
        assert shifted[0] == 0 and shifted[1] == 0, (k, shifted[:2])
        c.append(shifted[2:])
    return [ck[: degree + 1] for ck in c], g


def check(c, g):
    expected = {
        (0, 0): Fraction(-1, 3),
        (0, 1): Fraction(1, 12),
        (0, 2): Fraction(-2, 135),
        (0, 3): Fraction(1, 864),
        (0, 4): Fraction(1, 2835),
        (1, 0): Fraction(-1, 540),
        (1, 1): Fraction(-1, 288),
        (2, 0): Fraction(25, 6048),
    }
    for (k, i), value in expected.items():
        assert c[k][i] == value, (k, i, c[k][i], value)
    assert g[:4] == [1, Fraction(1, 12), Fraction(1, 288), Fraction(-139, 51840)]


def bounds(c):
    """The degree each c_k needs over |eta| <= ETA_MAX, and the error of stopping at ORDERS."""
    degrees = []
    for k, ck in enumerate(c):
        scale = A_MIN**-k
        degree = len(ck) - 1
        while degree > 0 and sum(abs(float(v)) * ETA_MAX**i for i, v in enumerate(ck) if i >= degree) * scale < TARGET:
            degree -= 1
        degrees.append(degree + 1)
    return degrees


def literal(v):
    """v as a long double literal of 25 significant digits, rounded once from the exact value."""
    if v == 0:
        return "0.0L"
    with localcontext() as context:
        context.prec = 25
        return f"{Decimal(v.numerator) / Decimal(v.denominator):.24e}L"


def main():
    c, g = coefficients(ORDERS + 1, DEGREE)
    check(c, g)
    degrees = bounds(c[:ORDERS])
    # The first order left out, at its largest over the range, relative to c_0's smallest.
    left_out = max(abs(sum(float(v) * e**i for i, v in enumerate(c[ORDERS]))) for e in (-ETA_MAX, ETA_MAX, 0.0))
    smallest = min(abs(sum(float(v) * e**i for i, v in enumerate(c[0]))) for e in (-ETA_MAX, ETA_MAX, 0.0))
    print(f"degrees kept per order: {degrees}", file=sys.stderr)
    print(
        f"order {ORDERS} left out: |c_{ORDERS}| a^-{ORDERS} <= {left_out * A_MIN**-ORDERS:.2e} at a = {A_MIN}, "
        f"against |c_0| >= {smallest:.3f}",
        file=sys.stderr,
    )
    if "--check" in sys.argv:
        return
    width = max(degrees)
    print(f"// Generated by tools/temme_coefficients.py: c_k(eta) of DLMF 8.12.7, k < {ORDERS}, as Taylor")
    print(f"// coefficients in eta, padded with zeros to {width}; each row is exact to below {TARGET:g} relative")
    print(f"// over |eta| <= {ETA_MAX} at a >= {A_MIN}.")
    print(f"inline constexpr long double temmeCoefficients[{ORDERS}][{width}] = {{")
    for k, ck in enumerate(c[:ORDERS]):
        values = [literal(v) for v in ck[: degrees[k]]]
        values += ["0.0L"] * (width - len(values))
        print("    {" + ", ".join(values) + "},")
    print("};")


if __name__ == "__main__":
    main()
