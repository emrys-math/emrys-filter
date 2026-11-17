"""References for tests/Spaces/unit_quaternion.cpp, computed with mpmath [reference-values].

The right Jacobian of SO(3) at steps just above and below the angle where UnitQuaternion switches
to its series (|d|^2 = 1e-8), and at 1e-3, where 1 - cos cancelled; and the logarithm of
quaternions just above and below its switch (|v|^2 = 1e-12). Each is evaluated at the double
inputs the test passes, in 60 digits, from the closed forms
J_r = I - (1 - cos t) / t^2 [d]x + (t - sin t) / t^3 [d]x^2 and Log q = 2 atan2(|v|, w) v / |v|,
and printed as C++ initializers.

    .venv/Scripts/python tools/unit_quaternion_reference.py     # Windows; .venv/bin/python elsewhere
"""

import mpmath as m

m.mp.dps = 60

STEPS = {
    "aboveSeries": ("6e-5", "-7e-5", "4e-5"),
    "belowSeries": ("6e-5", "-7e-5", "3.8e-5"),
    "milliradian": ("6e-4", "-7e-4", "4e-4"),
}
VECTORS = {
    "aboveLogSeries": ("6e-7", "-7e-7", "4e-7"),
    "belowLogSeries": ("6e-7", "-7e-7", "3.8e-7"),
}


def exact(literal):
    """The double a C++ literal denotes, exactly."""
    return m.mpf(float(literal))


def right_jacobian(d):
    t2 = sum(c * c for c in d)
    t = m.sqrt(t2)
    skew = m.matrix([[0, -d[2], d[1]], [d[2], 0, -d[0]], [-d[1], d[0], 0]])
    return m.eye(3) - (1 - m.cos(t)) / t2 * skew + (t - m.sin(t)) / (t2 * t) * skew * skew


def literal(x):
    return m.nstr(x, 25, min_fixed=1, max_fixed=0)


for name, step in STEPS.items():
    d = [exact(c) for c in step]
    j = right_jacobian(d)
    rows = ", ".join("{" + ", ".join(literal(j[r, c]) for c in range(3)) + "}" for r in range(3))
    print(f"// rightJacobian {name}: d = ({', '.join(step)})")
    print(f"Eigen::Matrix3d{{{rows}}}")

for name, vector in VECTORS.items():
    v = [exact(c) for c in vector]
    s2_double = sum(float(c) ** 2 for c in vector)
    # w as the test computes it, std::sqrt(1 - s^2) in double, and then taken exactly.
    w = m.mpf(float(m.sqrt(1 - m.mpf(s2_double))))
    s = m.sqrt(sum(c * c for c in v))
    scale = 2 * m.atan2(s, w) / s
    print(f"// logarithm {name}: v = ({', '.join(vector)}), w = sqrt(1 - |v|^2) in double = {float(w)!r}")
    print("Eigen::Vector3d{" + ", ".join(literal(scale * c) for c in v) + "}")
