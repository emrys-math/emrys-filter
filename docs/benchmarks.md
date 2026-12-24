# Benchmarks

EmrysFilter is written for users who care about speed, as anyone who chooses C++ does. It does not aim to be the best choice for every project whose first requirement is speed: a filter written for one problem, or a library built around a few filters, can be tuned further than a library this broad, though on some problems EmrysFilter is the fastest of those measured.

What a filter step costs with EmrysFilter: against other libraries, against the same filter written by hand in Eigen, and on Cortex-M boards. Unless a table says otherwise, a ratio is EmrysFilter's cost divided by the other implementation's: below 1 EmrysFilter costs less, above 1 it costs more.

Two implementations are timed only after tests show that they compute the same estimate. [design/benchmarks.md](design/benchmarks.md) gives the method, the claim each benchmark backs, and why the reference is hand-written code.

## Summary

| EmrysFilter against | Problem | Time per step |
|---|---|---|
| mherb/kalman | Ranging EKF | 0.15–0.90 |
| mherb/kalman | Ranging square-root EKF | 0.24–0.40 |
| TinyEKF | Ranging EKF | 0.34–0.86 |
| TinyEKF, on Cortex-M at `-O3` | Ranging EKF | 0.47–1.41 |
| TinyEKF, on Cortex-M at `-Os` | Ranging EKF | 1.37–1.78 |
| KFCore, in `float` | Ranging U-D EKF | 0.53–0.85 |
| sfwa/ukf \* | Attitude UKF | 1.09 |
| kalmanif | Right-invariant EKF on SE(3) | 1.05 |
| Eigen as a careful user writes it, with `Eigen::LLT` | Ranging EKF | 0.35–0.81 |
| Eigen as a careful user writes it, with `Eigen::LLT` | Attitude EKF | 1.19–1.32 |
| Eigen as a careful user writes it, with `Eigen::LLT` | Right-invariant EKF on SE(3) | 1.38 |
| Overhead: the fastest hand code we know how to write | Ranging EKF | 1.09–1.68 |
| Overhead: the fastest hand code we know how to write | Attitude EKF | 1.62–1.71 |
| Overhead: the fastest hand code we know how to write | Right-invariant EKF on SE(3) | 1.92 |
| Overhead: the fastest hand code we know how to write | Particle filter | 1.02–1.10 (1.30–1.43 on Windows) |

A range covers every case of its row. The rows against a library on the desktop are with Clang on Linux, in `double` over the six sizes of the problem but for KFCore, which runs in `float` alone. The Cortex-M rows are cycles per step in `float`, on two boards at two sizes. The rows against Eigen and hand code are with Clang on Linux, over the cases that the table under [Against hand-written Eigen](#against-hand-written-eigen) covers. A row marked \* compares filters that do not compute the same estimate ([The marked pairs](#the-marked-pairs)).

- **Other libraries.** On the ranging problem EmrysFilter's EKF takes 0.15 to 0.90 of mherb/kalman's time, 0.34 to 0.86 of TinyEKF's, and 2 to 5% of OpenCV's, and its U-D EKF 0.53 to 0.85 of KFCore's. In `float`, the default of TinyEKF and OpenCV, EmrysFilter's ratios are lower, and those libraries' estimates stray from the `double` estimate. On the attitude UKF and the right-invariant EKF on SE(3), EmrysFilter takes about as long as sfwa/ukf and kalmanif, whose UKF does less work.
- **Hand-written Eigen.** The library's EKF takes less time than the EKF a careful user of Eigen writes, with `Eigen::LLT`, on the ranging problem, and 1.19 to 1.38 times as much on the attitude problem and on SE(3). Against the fastest hand code we know how to write, the ratio is the library's overhead.
- **Microcontrollers.** The optimization level decides. At `-O3` EmrysFilter's step takes fewer cycles than TinyEKF's but at 2D with 4 anchors on the Cortex-M4F, and at `-Os` 1.4 to 1.8 times as many. EmrysFilter's code is 1.8 times the hand code's and 5.5 to 6.0 times TinyEKF's.
- **Compile time.** A benchmark's program compiles in 1.6 to 2.2 times the time of the same program written by hand.

## Against other libraries

The libraries compared are popular, established, and well engineered, and their users find them fast enough for their work. The comparison shows whether EmrysFilter's steps take time in the same range as theirs. A library with fewer filters to serve can be tuned further for them than EmrysFilter can, so a ratio here is of the commit of each library that `benchmarks/CMakeLists.txt` fetches, and changes as the library does.

The ranging problem run by the Kalman filters of other libraries, each written as its users write it, with the analytic Jacobian, the only one they have. A receiver moving at nearly constant velocity measures its range to fixed anchors; a column such as "2D, 4" is a case in the plane with 4 anchors.

Each pair is checked before it is timed, and most agree to 1e-9 in `double` and 1e-4 in `float`. A pair marked \* does not agree, and a test shows the difference to be the other library's: either EmrysFilter's estimate stays with the `double` estimate, on which every implementation agrees, or the other library's filter fails a check that involves no EmrysFilter code. A marked ratio compares steps that do not compute the same estimate; [the marked pairs](#the-marked-pairs) gives how far apart they are and why. TinyEKF and OpenCV run in `float` unless told otherwise, so their marked rows are what their users get by default.

| EKF | 2D, 4 | 2D, 8 | 2D, 16 | 3D, 6 | 3D, 12 | 3D, 24 |
|---|---|---|---|---|---|---|
| mherb/kalman, `double`, instructions | 0.51 | 0.11 | 0.12 | 0.23 | 0.17 | 0.13 |
| mherb/kalman, `double`, time | 0.90 | 0.18 | 0.15 | 0.34 | 0.21 | 0.16 |
| mherb/kalman, `float` \*, instructions | 0.60 | 0.08 | 0.12 | 0.20 | 0.12 | 0.10 |
| mherb/kalman, `float` \*, time | 0.84 | 0.13 | 0.14 | 0.37 | 0.17 | 0.14 |
| TinyEKF, `double`, instructions | 0.39 | 0.65 | 0.32 | 0.40 | 0.45 | 0.33 |
| TinyEKF, `double`, time | 0.68 | 0.86 | 0.35 | 0.54 | 0.54 | 0.34 |
| TinyEKF, `float` \*, instructions | 0.41 | 0.51 | 0.29 | 0.32 | 0.33 | 0.26 |
| TinyEKF, `float` \*, time | 0.66 | 0.59 | 0.35 | 0.58 | 0.43 | 0.29 |

| Against mherb/kalman | 2D, 4 | 2D, 8 | 2D, 16 | 3D, 6 | 3D, 12 | 3D, 24 |
|---|---|---|---|---|---|---|
| Square-root EKF, `double`, instructions | 0.05 | 0.08 | 0.15 | 0.10 | 0.13 | 0.20 |
| Square-root EKF, `double`, time | 0.24 | 0.24 | 0.31 | 0.29 | 0.32 | 0.40 |
| Square-root EKF, `float`, instructions | 0.03 | 0.04 | 0.08 | 0.06 | 0.09 | 0.13 |
| Square-root EKF, `float`, time | 0.22 | 0.20 | 0.23 | 0.30 | 0.29 | 0.29 |
| UKF, `double` \*, instructions | 0.73 | 0.27 | 0.26 | 0.43 | 0.36 | 0.28 |
| UKF, `double` \*, time | 0.81 | 0.37 | 0.32 | 0.62 | 0.48 | 0.40 |
| UKF, `float` \*, instructions | 0.75 | 0.24 | 0.22 | 0.34 | 0.31 | 0.24 |
| UKF, `float` \*, time | 1.04 | 0.34 | 0.27 | 0.69 | 0.37 | 0.31 |
| Square-root UKF, `double` \*, instructions | 0.28 | 0.33 | 0.42 | 0.44 | 0.43 | 0.52 |
| Square-root UKF, `double` \*, time | 0.40 | 0.40 | 0.44 | 0.64 | 0.56 | 0.68 |
| Square-root UKF, `float` \*, instructions | 0.23 | 0.24 | 0.32 | 0.33 | 0.38 | 0.37 |
| Square-root UKF, `float` \*, time | 0.42 | 0.36 | 0.36 | 0.58 | 0.42 | 0.41 |

| EKF, time per step | 2D, 4 | 2D, 8 | 2D, 16 | 3D, 6 | 3D, 12 | 3D, 24 |
|---|---|---|---|---|---|---|
| EmrysFilter, `double` | 68 ns | 141 ns | 365 ns | 169 ns | 355 ns | 953 ns |
| mherb/kalman, `double` | 76 ns | 765 ns | 2,506 ns | 494 ns | 1,674 ns | 5,917 ns |
| TinyEKF, `double` | 96 ns | 164 ns | 1,030 ns | 313 ns | 641 ns | 2,784 ns |
| EmrysFilter, `float` | 56 ns | 97 ns | 323 ns | 177 ns | 272 ns | 735 ns |
| mherb/kalman, `float` \* | 67 ns | 734 ns | 2,253 ns | 484 ns | 1,644 ns | 5,358 ns |
| TinyEKF, `float` \* | 86 ns | 161 ns | 953 ns | 304 ns | 636 ns | 2,518 ns |

EmrysFilter's times are those of its runs against mherb/kalman; they differ by up to 5% between runners, so times from different runners compare only to about that.

| U-D EKF in `float`, against KFCore | 2D, 4 | 2D, 8 | 2D, 16 | 3D, 6 | 3D, 12 | 3D, 24 |
|---|---|---|---|---|---|---|
| Instructions | 0.21 | 0.23 | 0.36 | 0.32 | 0.36 | 0.47 |
| Time, Linux | 0.54 | 0.53 | 0.74 | 0.74 | 0.77 | 0.85 |
| Time, Windows | 0.33 | 0.37 | 0.45 | 0.51 | 0.60 | 0.66 |

KFCore's U-D filter is built as C and runs in `float` alone, so its pair is EmrysFilter's `UdKalmanFilter` in `float`, with the ranges' noise given by its variances.

| Other problems | Instructions | Time, Linux | Time, Windows |
|---|---|---|---|
| Attitude UKF, against sfwa/ukf \* | 0.74 | 1.09 | 1.01 |
| Right-invariant EKF on SE(3), against kalmanif | 0.59 | 1.05 | 0.87 |

The attitude UKF is EmrysFilter's `KalmanFilter` with `Unscented` over a `UnitQuaternion` in the Gibbs vector's chart, with sfwa/ukf's parameters, propagated by a gyroscope and updated by two reference vectors. The invariant pair is the right-invariant EKF over a pose in $SE(3)$, propagated by a twist and updated by four landmarks. In both, EmrysFilter's step runs fewer instructions and takes about as long.

- **Against TinyEKF** EmrysFilter's EKF takes 0.34 to 0.86 of TinyEKF's time in `double`, 0.29 to 0.66 in `float`.
- **Against mherb/kalman** EmrysFilter's EKF takes 0.13 to 0.90 of mherb/kalman's time, its square-root EKF 0.20 to 0.40, its UKF 0.27 to 1.04, and its square-root UKF 0.36 to 0.68, over the sizes and both scalars.
- **Against KFCore** EmrysFilter's U-D EKF takes 0.53 to 0.85 of KFCore's time.
- **Against OpenCV's `cv::KalmanFilter`** EmrysFilter's EKF takes 2 to 5% of OpenCV's time at every size and in either scalar, which is the cost of OpenCV's matrices sized at run time and of its singular value decomposition at each update. OpenCV's rows are left out of the tables, and of the summary.

## Against hand-written Eigen

Each problem is also solved in plain Eigen, by the same algorithm as the library's. The EKFs have two hand-written references, which differ only in how they factorize the innovation covariance and solve for the gain:

- *Hand code with Eigen's LLT* writes `Eigen::LLT<Matrix>{S}.solve(Pxy.transpose()).transpose()`, as a careful user of Eigen does. Its ratio is what the library gives that user.
- *Hand code* does both as the library does, with a Cholesky factorization without square roots written out a column at a time. Its ratio is the library's overhead.

The hand code is the fastest implementation of the algorithm that we know how to write, and it is kept so. When the library measures faster than the hand code, the hand code is at fault, and it is rewritten before the numbers are published, so the ratio is the price of using the library in place of a filter written by hand as well as it can be. The fastest hand code may differ from one compiler to another, and it is not tuned for each: [With MSVC](#with-msvc) gives MSVC's.

| Problem | Time per step, Linux, against hand code with Eigen's LLT | Time per step, Linux | Time per step, Windows | Instructions per step |
|---|---|---|---|---|
| Ranging EKF, 2D, 4 anchors | 0.47–0.64 | 1.24–1.68 | 1.06–1.46 | 1.53–1.79 |
| Ranging EKF, 2D, 8 anchors | 0.35–0.50 | 1.09–1.42 | 1.07–1.27 | 1.26–1.38 |
| Ranging EKF, 3D, 6 anchors | 0.68–0.81 | 1.36–1.47 | 1.40–1.57 | 1.30–1.36 |
| Ranging EKF, 12 or more anchors | 0.38–0.57 | 1.09–1.24 | 1.07–1.29 | 1.08–1.17 |
| Attitude EKF, analytic Jacobians | 1.19 | 1.62 | 1.66 | 1.44 |
| Attitude EKF, autodiff | 1.32 | 1.71 | 1.81 | 1.46 |
| Right-invariant EKF on SE(3) | 1.38 | 1.92 | 2.17 | 1.86 |
| Particle filter, 2D | | 1.02–1.04 | 1.31–1.43 | 1.06–1.09 |
| Particle filter, 3D | | 1.06–1.10 | 1.30–1.43 | 1.03–1.10 |

Against hand code with Eigen's LLT, the library's ranging EKF takes 0.35 to 0.81 of the time. The library's attitude and invariant EKFs take more time than that hand code, 1.19 to 1.38 times, because their 3×3 factorizations are a small part of their steps.

A range covers every case of its row: `double` and `float`, analytic and automatic Jacobians, and for the particle filter its likelihoods and every particle count. Neither side allocates on the heap during a step. The Windows column is Clang's; MSVC's is under [With MSVC](#with-msvc).

### Ranging EKF

A receiver moving at nearly constant velocity measures its range to fixed anchors. The state is position and velocity, 4 numbers in 2D and 6 in 3D, and each step is one propagation and one update by every range, the ranges' noise given by its variances.

Against hand code with Eigen's LLT:

| Time per step, Linux | 2D, 4 | 2D, 8 | 2D, 16 | 3D, 6 | 3D, 12 | 3D, 24 |
|---|---|---|---|---|---|---|
| `double`, analytic | 0.51 | 0.50 | 0.44 | 0.75 | 0.47 | 0.56 |
| `double`, autodiff | 0.59 | 0.50 | 0.44 | 0.81 | 0.49 | 0.57 |
| `float`, analytic | 0.47 | 0.35 | 0.38 | 0.68 | 0.38 | 0.39 |
| `float`, autodiff | 0.64 | 0.47 | 0.39 | 0.70 | 0.40 | 0.41 |

| Instructions per step | 2D, 4 | 2D, 8 | 2D, 16 | 3D, 6 | 3D, 12 | 3D, 24 |
|---|---|---|---|---|---|---|
| `double`, analytic | 0.24 | 0.28 | 0.36 | 0.42 | 0.35 | 0.42 |
| `double`, autodiff | 0.29 | 0.30 | 0.37 | 0.47 | 0.37 | 0.43 |
| `float`, analytic | 0.24 | 0.21 | 0.31 | 0.35 | 0.24 | 0.27 |
| `float`, autodiff | 0.29 | 0.24 | 0.30 | 0.39 | 0.25 | 0.28 |

Against hand code:

| Time per step, Linux | 2D, 4 | 2D, 8 | 2D, 16 | 3D, 6 | 3D, 12 | 3D, 24 |
|---|---|---|---|---|---|---|
| `double`, analytic | 1.24 | 1.15 | 1.09 | 1.37 | 1.19 | 1.10 |
| `double`, autodiff | 1.41 | 1.11 | 1.10 | 1.47 | 1.22 | 1.12 |
| `float`, analytic | 1.31 | 1.09 | 1.09 | 1.40 | 1.20 | 1.10 |
| `float`, autodiff | 1.68 | 1.42 | 1.15 | 1.36 | 1.24 | 1.13 |

| Instructions per step | 2D, 4 | 2D, 8 | 2D, 16 | 3D, 6 | 3D, 12 | 3D, 24 |
|---|---|---|---|---|---|---|
| `double`, analytic | 1.53 | 1.33 | 1.11 | 1.31 | 1.14 | 1.08 |
| `double`, autodiff | 1.63 | 1.26 | 1.13 | 1.30 | 1.13 | 1.08 |
| `float`, analytic | 1.79 | 1.38 | 1.09 | 1.36 | 1.17 | 1.09 |
| `float`, autodiff | 1.59 | 1.26 | 1.10 | 1.32 | 1.17 | 1.09 |

The three runs behind each time ratio differ by at most 0.03 against hand code and 0.01 against hand code with Eigen's LLT.

| Time per step, Linux, `double`, analytic | 2D, 4 | 2D, 8 | 2D, 16 | 3D, 6 | 3D, 12 | 3D, 24 |
|---|---|---|---|---|---|---|
| Hand code with Eigen's LLT | 127 ns | 297 ns | 834 ns | 231 ns | 777 ns | 1,763 ns |
| EmrysFilter | 65 ns | 141 ns | 369 ns | 171 ns | 366 ns | 984 ns |
| Hand code | 52 ns | 123 ns | 333 ns | 123 ns | 308 ns | 899 ns |

At 2D with 4 anchors in `double` with analytic Jacobians, the hand code takes 405 instructions, the library 621, and the hand code with Eigen's LLT 2,538. The library's fixed cost per step there is about 216 instructions, so its ratios are highest at the smallest sizes. On Windows a step of the library takes from 54 ns to 1,350 ns, and the hand code's from 50 ns to 1,203 ns.

At 3D with 6 anchors a step on Linux takes about as long in `float` as in `double` (the library 175 against 171 ns, the hand code 125 against 123 ns), though it takes fewer instructions.

### Attitude EKF

A unit quaternion attitude and a gyroscope bias, propagated by a 100 Hz gyroscope and updated by gravity and a magnetic field. The hand code is the multiplicative EKF of Markley (2003) with a 6×6 error covariance and a covariance reset.

| Time per step, Linux | Hand code with Eigen's LLT | EmrysFilter | Hand code | Ratio, against Eigen's LLT | Ratio |
|---|---|---|---|---|---|
| Analytic measurement Jacobians | 358 ns | 424 ns | 262 ns | 1.19 | 1.62 |
| Autodiff measurement Jacobians | 440 ns | 575 ns | 336 ns | 1.32 | 1.71 |

| Instructions per step | Hand code with Eigen's LLT | EmrysFilter | Hand code | Ratio, against Eigen's LLT | Ratio |
|---|---|---|---|---|---|
| Analytic measurement Jacobians | 7,321 | 4,927 | 3,425 | 0.67 | 1.44 |
| Autodiff measurement Jacobians | 8,889 | 7,290 | 4,985 | 0.82 | 1.46 |

The library's step runs fewer instructions than the hand code with Eigen's LLT and takes more time. On Windows the hand code takes 226 and 281 ns, the hand code with Eigen's LLT 350 and 409 ns, and the library 374 and 509 ns.

### Right-invariant EKF on SE(3)

A pose in $SE(3)$ propagated by a measured twist and updated by sightings of four landmarks in the body's frame, as the right-invariant EKF of Barrau and Bonnabel (2017) does it, with the covariance in the parent frame. The hand code keeps its covariance in the parent frame as well.

| Per step | Hand code with Eigen's LLT | EmrysFilter | Hand code | Ratio, against Eigen's LLT | Ratio |
|---|---|---|---|---|---|
| Time, Linux | 682 ns | 933 ns | 487 ns | 1.38 | 1.92 |
| Time, Windows | 577 ns | 739 ns | 339 ns | 1.27 | 2.17 |
| Instructions | 12,724 | 9,153 | 4,912 | 0.72 | 1.86 |

### Particle filter

The bootstrap particle filter on the ranging problem, with systematic resampling when the effective sample size falls below half. The two sides, seeded alike, hold the same particles with the same weights to 1e-9 over 200 steps at every particle count up to a million; with the measurement's own likelihood they are bitwise equal. It factorizes no innovation covariance, so it has one reference. Instructions are counted at 1000 particles.

| Per particle and step | Hand code | EmrysFilter |
|---|---|---|
| 2D, Windows | 46–49 ns | 61–70 ns |
| 3D, Windows | 63–68 ns | 83–97 ns |
| 2D, Linux | 138–146 ns | 141–152 ns |
| 3D, Linux | 208–218 ns | 221–240 ns |

On Linux most of each side's step is libstdc++'s `std::normal_distribution`, whose uniform draws take a `long double` logarithm at every call, so the Linux ratios say less about the library than the Windows ones.

| Instructions per particle and step | Hand code | The noise's likelihood | Its own likelihood | Batched |
|---|---|---|---|---|
| 2D | 833 | 896 | 881 | 910 |
| 3D | 1,345 | 1,474 | 1,443 | 1,390 |

The batched likelihood takes a batch of particles in one call, at most 65536 unless its model says otherwise with `batchSize(n)`. On Windows with Clang it takes 1.41 to 1.43 times the hand code's time at every count from a thousand particles to a million, in 2D and in 3D, against 1.35 to 1.39 for the noise's likelihood at each particle; with MSVC 1.42 to 1.46, against 1.38 to 1.54.

## On Cortex-M

### Cycles per step

The ranging EKF at 2D with 4 anchors and at 3D with 6, in `float` with the analytic Jacobian, each implementation stepped over the same 200 simulated steps on a NUCLEO-F446RE (Cortex-M4F at 180 MHz, 5 flash wait states, the flash's ART cache and prefetch on) and a NUCLEO-F767ZI (Cortex-M7 at 216 MHz, 7 flash wait states, the core's L1 caches on, data and stack in DTCM). A step is a propagation and an update, timed by the core's cycle counter. Each implementation is a program of its own, so that the code GCC makes of one, and where it puts it, does not depend on the others. Each cell is the median cycles of a step, and in parentheses its ratio to the hand code's median. In Release the least step of a run is within 5% of its median, and the most within 1% on the M4F and up to 1.7 times the median on the M7. Every estimate ends within 2 m of the true position ([benchmarks/cortex_m/](../benchmarks/cortex_m/), the `cycles` target).

In MinSizeRel (`-Os`):

| Case | Implementation | Cortex-M4F | Cortex-M7 |
|---|---|---:|---:|
| 2D, 4 anchors | Hand code | 16,384 | 10,880 |
| 2D, 4 anchors | EmrysFilter | 22,536 (1.38) | 14,812 (1.36) |
| 2D, 4 anchors | TinyEKF | 14,748 (0.90) | 8,305 (0.76) |
| 2D, 4 anchors | EmrysFilter U-D | 27,792 (1.70) | 17,333 (1.59) |
| 2D, 4 anchors | KFCore | 13,544 (0.83) | 8,471 (0.78) |
| 3D, 6 anchors | Hand code | 44,873 | 31,304 |
| 3D, 6 anchors | EmrysFilter | 55,955 (1.25) | 37,490 (1.20) |
| 3D, 6 anchors | TinyEKF | 40,787 (0.91) | 21,052 (0.67) |
| 3D, 6 anchors | EmrysFilter U-D | 60,346 (1.34) | 36,817 (1.18) |
| 3D, 6 anchors | KFCore | 30,959 (0.69) | 18,439 (0.59) |

In Release (`-O3`):

| Case | Implementation | Cortex-M4F | Cortex-M7 |
|---|---|---:|---:|
| 2D, 4 anchors | Hand code | 2,022 | 1,397 |
| 2D, 4 anchors | EmrysFilter | 5,328 (2.64) | 2,643 (1.89) |
| 2D, 4 anchors | TinyEKF | 3,782 (1.87) | 2,730 (1.95) |
| 2D, 4 anchors | EmrysFilter U-D | 7,229 (3.58) | 4,372 (3.13) |
| 2D, 4 anchors | KFCore | 11,396 (5.64) | 6,449 (4.62) |
| 3D, 6 anchors | Hand code | 9,541 | 5,905 |
| 3D, 6 anchors | EmrysFilter | 12,500 (1.31) | 6,925 (1.17) |
| 3D, 6 anchors | TinyEKF | 25,132 (2.63) | 14,610 (2.47) |
| 3D, 6 anchors | EmrysFilter U-D | 25,615 (2.68) | 13,868 (2.35) |
| 3D, 6 anchors | KFCore | 24,625 (2.58) | 14,789 (2.50) |

The optimization level decides the ranking. At `-Os` GCC inlines little of Eigen, and the hand code's step takes 4.7 to 8.1 times its cycles at `-O3`, EmrysFilter's 4.2 to 5.6 times, and TinyEKF's, whose every product is a loop over arrays, 1.4 to 3.9 times; so at `-Os` TinyEKF and KFCore are the fastest. At `-O3` EmrysFilter's EKF takes fewer cycles than TinyEKF's but at 2D with 4 anchors on the M4F, and its U-D EKF 0.63 to 1.04 times KFCore's. At 2D with 4 anchors on the M4F EmrysFilter's step takes 2.64 times the hand code's in Release, above its ratios on x86-64 under [Against hand-written Eigen](#against-hand-written-eigen), where elsewhere on the boards it takes 1.17 to 1.89 times. At 3D with 6 anchors in Release, EmrysFilter's step takes 69 µs on the M4F and 32 µs on the M7; in MinSizeRel, 311 µs and 174 µs.

### Footprint

The ranging EKF at 3D with 6 anchors in `float` with the analytic Jacobian, built for the Cortex-M4F and the Cortex-M7 in MinSizeRel with no heap, exceptions, or RTTI. A filter's footprint is its program's code less that of the simulator that drives it, which every program shares. Each program runs under QEMU and ends within 2 m of the true position ([benchmarks/cortex_m/](../benchmarks/cortex_m/), the `footprint` target).

| `.text` less the simulator's | Cortex-M4F | Cortex-M7 |
|---|---:|---:|
| EmrysFilter | 12,352 B | 12,160 B |
| Hand code | 7,024 B | 6,872 B |
| TinyEKF | 2,256 B | 2,040 B |
| EmrysFilter U-D | 16,416 B | 16,200 B |
| KFCore | 5,860 B | 5,620 B |

EmrysFilter's EKF takes 1.76 to 1.77 times the hand-written Eigen EKF's code and 5.5 to 6.0 times TinyEKF's, whose every product is a loop over arrays; its U-D EKF takes 2.8 to 2.9 times KFCore's. None adds `.data`; EmrysFilter adds 4 bytes of `.bss`. The largest stack frame is the one that holds the filter: on the M4F 6,792 bytes for EmrysFilter, 6,552 for its U-D EKF, 5,016 for the hand code, 6,712 for TinyEKF, and 5,368 for KFCore, against the simulator's 4,376. Their cycles per step are in the section above.

## Compile time

The wall seconds to compile each benchmark as a program uses it, and in parentheses the ratio to the hand-written program, each translation unit compiled alone on an idle machine, the least of three runs.

| Unit | Clang Release | Clang Debug | GCC Release | MSVC Release |
|---|---:|---:|---:|---:|
| Ranging EKF, analytic | 2.9 (2.13) | 3.4 (1.95) | 3.2 (1.81) | 5.7 (1.86) |
| Ranging EKF, autodiff | 2.8 (2.16) | 3.5 (1.94) | 3.2 (1.82) | 7.9 (1.56) |
| Attitude EKF, analytic | 4.1 (2.01) | 5.3 (1.86) | 5.1 (1.81) | 10.1 (1.77) |
| Attitude EKF, autodiff | 4.8 (2.03) | 5.9 (1.76) | 5.6 (1.74) | 12.1 (1.62) |
| Right-invariant EKF on SE(3) | 4.1 (1.84) | 6.4 (2.18) | 5.6 (1.97) | 12.7 (1.94) |
| Particles, the noise's likelihood | 2.9 (2.00) | 3.7 (1.92) | 4.0 (1.83) | 6.4 (1.86) |
| Particles, its own likelihood | 2.9 (2.03) | 3.6 (1.89) | 3.8 (1.75) | 6.4 (1.84) |
| `EmrysFilter.h` alone, against `Eigen/Dense` | 1.5 (2.21) | 1.5 (2.17) | 1.6 (1.50) | 2.2 (2.04) |
| `examples/consumer/main.cpp` | 3.4 | 3.6 | 4.4 | 6.3 |

Peak memory is 1.4 to 2.2 times the hand-written program's, at most 1.7 GB (the invariant EKF, Clang Debug). `python tools/compile_cost.py <build directory>` measures them.

## With MSVC

Every pair also builds with MSVC 19.52 (the `msvc-bench` preset, `/O2`) and agrees as it does with Clang. Times on Windows, at high priority on one core:

| Time per step, MSVC | Against hand code with Eigen's LLT | Against hand code |
|---|---|---|
| Ranging EKF, 2D, 4 anchors | 0.74–0.86 | 1.49–1.89 |
| Ranging EKF, 2D, 8 anchors | 0.46–0.65 | 1.25–1.53 |
| Ranging EKF, 3D, 6 anchors, `double` | 0.68–0.82 | 1.45–1.57 |
| Ranging EKF, 12 or more anchors, `double`, and 2D with 16 in `float` | 0.40–0.76 | 1.10–1.28 |
| Ranging EKF, 3D, 6, 12, and 24 anchors, `float` | 0.45–0.85 | 0.20–0.68 |
| Attitude EKF, analytic and autodiff | 1.12, 1.14 | 1.62, 1.28 |
| Right-invariant EKF on SE(3) | 1.24 | 1.83 |
| Particle filter, 2D and 3D | | 1.35–1.54 |

The ratios below 1 against hand code, in `float` at 3D, are MSVC's code for the hand code, not the library's. With 6, 12, and 24 anchors the hand code's step takes 442, 1,459, and 5,581 ns, against 172, 427, and 1,581 ns in `double`, while the library's takes 252, 408, and 1,125 ns. MSVC compiles the hand code's lazy products in `float` to code several times slower than the library's for the same operations.

MSVC's steps are longer than Clang's on the same machine: EmrysFilter's at 2D with 4 anchors takes 134 ns against 70, in `double` with analytic Jacobians. Against the other libraries built by MSVC, EmrysFilter's EKF takes 1.21 times mherb/kalman's time at 2D with 4 anchors in `double` and 1.64 in `float`, and its UKF 1.13 and 1.09 times; at every other size, and against TinyEKF (0.22 to 0.72) and KFCore (0.61 to 0.72), EmrysFilter takes less. Its attitude UKF takes 1.08 times sfwa/ukf's, and its right-invariant EKF 0.77 times kalmanif's.

## The marked pairs

A pair of [Against other libraries](#against-other-libraries) marked \* does not agree in its estimate. The largest distance over the timed run, relative to the size of the mean and of the covariance of the estimate it is measured from, as mean / covariance, over the six sizes.

| Marked pair | Measured from | EmrysFilter | The other library |
|---|---|---|---|
| EKF, `float`, mherb/kalman | the `double` estimate | up to 7e-6 / 5e-5 | 2e-4 to 4e-2 / 6e-4 to 9e-2 |
| EKF, `float`, TinyEKF | the `double` estimate | up to 7e-6 / 5e-5 | 2e-4 to 5e-3 / 1e-3 to 3e-2 |
| EKF, `float`, OpenCV | the `double` estimate | up to 7e-6 / 5e-5 | 2e-4 to 2e-3 / 4e-3 to 2e-2 |
| UKF and square-root UKF, `double` | EmrysFilter's filter | | 5e-4 to 3e-3 / 2e-3 to 4e-3 |
| UKF, `float` | each library's own `double` UKF | up to 2e-5 / 7e-5 | 1e-4 to 1e-2 / 1e-3 to 6e-2 |
| Square-root UKF, `float` | each library's own `double` filter | up to 3e-6 / 1e-5 | up to 2e-5 / 1e-4 |

- **mherb/kalman** (`9f40c2f`, 2018-08-22).
  - *Its EKF in `float`* forms the gain with an explicit inverse of the innovation covariance (`S.inverse()`), which loses accuracy while the prior is wide. With that one line changed to solve by the Cholesky factor of $S$, it stays within 6e-5 of the `double` estimate at every size.
  - *Its two UKFs* compute the innovation and cross covariances from sigma points drawn before the process noise was added, so both leave the process noise out. On a linear problem, where a UKF gives the Kalman filter's estimate, its UKF agrees with its own EKF to 1e-12 without process noise and differs by 2e-3 in the covariance with this problem's. Without process noise the two libraries' UKFs agree on the ranging problem to 1e-5 in 2D and 1e-3 in 3D.
  - *Its UKF in `float`* also strays from its own `double` UKF, by up to 1e-2 in the mean, likely because it too forms the gain with an explicit inverse.
  - Its square-root UKF allocates on the heap in its propagation, so its times include its allocator.
- **TinyEKF** (`ba0d2a9`, 2026-04-09) runs in `float` unless `_float_t` is defined. Its estimate strays in `float` while the prior is wide, from three of its choices together: the gain through an explicit inverse of $S$, the covariance updated as $(I - G H) P$, and no triangle mirrored. With all three changed it stays within 4e-5 of the `double` estimate; no one of them alone suffices.
- **OpenCV** 4.14.0 (core, imgproc, and video built from source in Release with its default CPU flags). `cv::KalmanFilter` is linear, and runs as an EKF by the pseudo-measurement $z - h(x) + H x$.
  - *In `double`* it never makes its covariance symmetric again, and the asymmetry grows until the filter diverges, somewhere between steps 400 and 504. So it is timed over runs of 300 steps that start over, untimed, at their end.
  - *In `float`*, its default, it strays within those 300 steps: it solves for the gain by a singular value decomposition of an innovation covariance the unmirrored covariance has left asymmetric. Solving by Cholesky instead keeps it within 1e-5 of the `double` estimate, and mirroring `errorCovPost` by `cv::completeSymm()` after each `correct()` within 4e-5.
  - With 8 anchors or more in `double`, and 12 or more in `float`, it allocates once per step.
- **sfwa/ukf** (`da20332`, 2026-12-09) is paired on the attitude problem with EmrysFilter's UKF in its chart, the Gibbs vector, and with its parameters. Its update does not carry the covariance to the moved mean, as EmrysFilter's does, so the pair is marked, and its step does that much less work; carried by sfwa/ukf's own reset Jacobian, its covariance after an update is EmrysFilter's to rounding (`sfwa_agreement.cpp`). At the run's end its estimate is 0.009 of EmrysFilter's standard deviation from EmrysFilter's in the attitude and 0.012 in the bias.
- **kalmanif** (`9a97a82`, 2023-04-13), over manif (`65166b3`, 2025-11-01), is paired on the invariant filter's problem and agrees to rounding, so it is not marked. Its README says: "kalmanif is very much a work in progress. As such, do not expect it to work out of the box, nor support your application. Do expect its API to change." Its own system model adds the noise before the step, so its side of the pair is a system model of the user's own with the problem's noise after it.
- **KFCore** (`e57d028`) has its U-D filter built as C, in `float`; the pair agrees, so it is not marked.

## Not measured yet

- The particle filter's scaling with threads under `std::execution::par`.
- The price of each option (update form, Gaussian form, sigma points) relative to the plain EKF.
- The accuracy of each form of the Gaussian in `float` as the measurement grows more precise than the prior, which `emrys_filter_kfcore_benchmark` prints after its times and this page does not give yet.

## Running them yourself

```sh
cmake --workflow --preset clang-bench   # or gcc-bench, msvc-bench
```

This builds the runners in Release and runs them; each prints its table. The Linux numbers below add `-DCMAKE_CXX_FLAGS=-march=x86-64-v3` at configuration. Every number on this page is at the compiler's default inlining limits. With Clang, adding `-mllvm -inline-threshold=3000` to those flags inlines the library's larger step functions as well, which lowers EmrysFilter's counts and times far more than the hand code's ([installing](install.md) says why). To count instructions, on Linux:

```sh
valgrind --tool=callgrind --toggle-collect='*runSteps*' \
    build/clang-bench/benchmarks/emrys_filter_ranging_benchmark --count
callgrind_annotate --inclusive=yes callgrind.out.<pid>
```

The Cortex-M programs are a project of their own, [benchmarks/cortex_m/](../benchmarks/cortex_m/), built with the Arm GNU toolchain; the comment at the top of its `CMakeLists.txt` gives the commands, under QEMU and on the boards.

## Machines

- **Instructions:** Clang 21.1.8 with `-march=x86-64-v3`, Callgrind under Ubuntu 26.04 in WSL2.
- **Time on Linux:** Intel Core i9-13900F, Ubuntu 26.04 under WSL2 with Clang 21.1.8 and `-march=x86-64-v3`, pinned to one CPU by `taskset` at normal priority. Each time is the median of three runs.
- **Time on Windows:** the same machine, Windows 11 with Clang 22.1.8 and no `-march`, and with MSVC 19.52, at high priority on one CPU. Each time is the median of three runs.
- **Footprint:** the Arm GNU toolchain 14.2.1, MinSizeRel, and QEMU 10.2.1.
- **Cycles on Cortex-M:** a NUCLEO-F446RE and a NUCLEO-F767ZI with ST-LINK firmware V2J49M36, the Arm GNU toolchain 15.3.Rel2 (GCC 15.3.1) under Windows 11, and OpenOCD 0.12.0.
- **Compile time:** the same machine, Windows 11 with Clang 22.1.8 and MSVC 19.52, and GCC 15.2 under Ubuntu 26.04 in WSL2.

Every number was measured at `e64a7d44` on 2026-12-16 and 2026-12-17, but for the instructions of every runner other than the particle filter's and the cycles on Cortex-M, which are of `b07bc296` (2026-12-16), the commit before it, which differs only in the particle filter's housekeeping.
