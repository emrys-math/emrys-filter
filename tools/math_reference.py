"""References for tests/Core/math.cpp, computed with mpmath [reference-values]: log 2 pi to the
40 digits Math.Log2PiOfAFloatingPointScalarIsCorrectlyRounded holds, which the compiler rounds
once to each type.

    .venv/Scripts/python tools/math_reference.py     # Windows; .venv/bin/python elsewhere
"""

import mpmath as m

m.mp.dps = 60
print(m.nstr(m.log(2 * m.pi), 40))
