"""Runs the Cortex-M cycles programs on the boards, one at a time, and prints each board's cycles
per step as a Markdown table: each filter's least, median, and most cycles of a step, its median in
microseconds, and EmrysFilter's median over its median: EmrysFilter's EKF over hand-coded Eigen's and
TinyEKF's, and EmrysFilter's U-D EKF over KFCore's.

usage: cycles.py <ctest> <build dir> <core>...

Each filter is a program of its own, the test cortex_m.cycles.<filter>.<core>, which prints its
board and a row per case.
"""

import re
import subprocess
import sys

# The programs in the order of the table's rows within a case.
PROGRAMS = ["emrysfilter", "eigen", "tinyekf", "emrysfilter_ud", "kfcore"]

# The EmrysFilter program whose median is over each other program's.
COMPARED_WITH = {"eigen": "emrysfilter", "tinyekf": "emrysfilter", "kfcore": "emrysfilter_ud"}


def run(ctest, build_dir, name, core):
    """The board's description and the rows of the program name on core, as lists of cells."""
    test = f"cortex_m.cycles.{name}.{core}"
    result = subprocess.run(
        [ctest, "--test-dir", build_dir, "-R", f"^{re.escape(test)}$", "--verbose"],
        capture_output=True,
        text=True,
    )
    # ctest --verbose puts "<test number>: " before each line of the test's output
    lines = [re.sub(r"^\d+: ", "", line) for line in result.stdout.splitlines()]
    if result.returncode != 0 or not any(line.startswith("PASS") for line in lines):
        sys.stdout.write(result.stdout + result.stderr)
        raise SystemExit(f"{test} failed")
    board = next(line for line in lines if line.startswith("NUCLEO"))
    rows = [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in lines
        if line.startswith("| ") and not line.startswith("| Case")
    ]
    return board, rows


def main(arguments):
    ctest, build_dir, cores = arguments[0], arguments[1], arguments[2:]
    for core in cores:
        measured = {name: run(ctest, build_dir, name, core) for name in PROGRAMS}
        print(measured["emrysfilter"][0])
        print()
        print("| Case | Implementation | Least cycles | Median | Most | Median us | EmrysFilter over this |")
        print("|---|---|---:|---:|---:|---:|---:|")
        cases = [row[0] for row in measured["emrysfilter"][1]]
        for case in cases:
            by_name = {name: next(row for row in measured[name][1] if row[0] == case) for name in PROGRAMS}
            for name in PROGRAMS:
                row = by_name[name]
                emrys = COMPARED_WITH.get(name)
                ratio = f"{int(by_name[emrys][3]) / int(row[3]):.2f}" if emrys else ""
                print("| " + " | ".join(row) + f" | {ratio} |")
        print()


if __name__ == "__main__":
    main(sys.argv[1:])
