"""References for tests/Core/chi_squared.cpp, computed with mpmath [reference-values].

Two tables, printed as the C++ initializers the tests hold:

- incomplete gamma: P(a, x) for ChiSquared.IncompleteGammaMatchesReferences, at the shapes on
  either side of where Core/ChiSquared.h switches to Temme's expansion and far past it;
- quantiles: the chi-squared quantiles for ChiSquared.QuantileHoldsAtLargeDegreesOfFreedom.

P(a, x) is mpmath's regularized gammainc where its series converges (a up to 1e5), and otherwise
tanh-sinh quadrature of the gamma density over the standardized variable (u - a) / sqrt(a),
evaluated with enough digits that a log a cancels without loss. Neither is the method of
ChiSquared.h, and where both run they are checked to agree to 1e-40. Each x is a double, so each
reference is for the argument the test passes.

    .venv/Scripts/python tools/chi_squared_reference.py     # Windows; .venv/bin/python elsewhere

with the packages of tools/requirements-references.txt installed in .venv.
"""

import sys

import mpmath as m

DIGITS = 60


def p_series(a, x):
    """P(a, x) by mpmath's gammainc, for a whose series it can sum."""
    with m.workdps(DIGITS + 20):
        return m.gammainc(m.mpf(a), 0, m.mpf(x), regularized=True)


def p_quadrature(a, x):
    """P(a, x) by quadrature of the density of u ~ Gamma(a) in s = (u - a) / sqrt(a)."""
    a = m.mpf(a)
    x = m.mpf(x)
    # log u^(a-1) e^-u / Gamma(a) cancels terms of size a log a, so carry their digits too.
    with m.workdps(DIGITS + int(m.log10(a * m.log(a) + 10)) + 20):
        root = m.sqrt(a)
        log_norm = -m.loggamma(a)

        def density(s):
            u = a + s * root
            if u <= 0:
                return m.mpf(0)
            return m.exp((a - 1) * m.log(u) - u + log_norm) * root

        # The density is below exp(-1000) past 60 standard deviations on either side.
        lo = max(-a / root, m.mpf(-60))
        sx = (x - a) / root
        if sx <= 0:
            return m.quad(density, [lo, sx]) if sx > lo else m.mpf(0)
        return 1 - m.quad(density, [sx, max(sx, m.mpf(0)) + 120])


def p(a, x):
    return p_series(a, x) if a <= 1e5 else p_quadrature(a, x)


def check():
    for a, x in [(20000, 19000), (20000, 20000), (20000, 20200), (100000, 99000)]:
        series, quadrature = p_series(a, x), p_quadrature(a, x)
        assert abs(series - quadrature) <= m.mpf("1e-40") * series, (a, x, series, quadrature)


def incomplete_gamma():
    print("// ChiSquared.IncompleteGammaMatchesReferences")
    cases = []
    # At a = 100, where Temme's expansion begins, and a = 20000, across |x - a| <= 0.4 a and past it.
    for a in (100, 20000):
        for s in ("-0.45", "-0.4", "-0.2", "-0.05", "0", "0.01", "0.05", "0.2", "0.4", "0.45"):
            cases.append((a, float(m.mpf(a) * (1 + m.mpf(s)))))
    # Far past it, at x = a + k sqrt(a); at a = 1e300 only x = a is a different double.
    for a, ks in ((1e12, (-3, -1, 0, 0.5, 2)), (1e30, (-3, -1, 0, 0.5, 2)), (1e300, (0,))):
        for k in ks:
            cases.append((a, float(m.mpf(a) + k * m.sqrt(m.mpf(a)))))
    for a, x in cases:
        value = p(a, x)
        # A reference below the least normal double would be a literal that underflows.
        if value > m.mpf("1e-300"):
            print(f"    Case{{{a:.17e}, {x:.17e}, {m.nstr(value, 26, min_fixed=1, max_fixed=0)}}},")


def quantiles():
    print("// ChiSquared.QuantileHoldsAtLargeDegreesOfFreedom")
    for dof in (1e4, 1e5, 1e6):
        for probability in ("5e-4", "0.5", "0.9995"):
            target = m.mpf(probability)
            with m.workdps(DIGITS):
                # The chi-squared quantile: P(dof / 2, x / 2) = probability, from the normal guess.
                guess = dof + m.sqrt(2 * dof) * m.sqrt(2) * m.erfinv(2 * target - 1)
                root = m.findroot(lambda x: p(dof / 2, x / 2) - target, guess)
            print(f"             Case{{1e{round(m.log10(dof))}, {probability}, {m.nstr(root, 20)}}},")


def main():
    m.mp.dps = DIGITS
    check()
    print("// series and quadrature agree to 1e-40 where both run", file=sys.stderr)
    incomplete_gamma()
    quantiles()


if __name__ == "__main__":
    main()
