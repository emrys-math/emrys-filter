# Benchmarks

EmrysFilter is written for users who care about speed, as anyone who chooses C++ does. It does not aim to be the best choice for every project whose first requirement is speed: a filter written for one problem, or a library built around a few filters, can be tuned further than a library this broad, though on some problems EmrysFilter is the fastest of those measured.

This page gives what a filter step costs with EmrysFilter, in two kinds of comparison:

- **Against the alternatives**, what a user might run in its place: the filter written by hand with Eigen, and other libraries. On a PC and on Cortex-M boards.
- **Overhead**, EmrysFilter's time over that of the fastest implementation of the same algorithm that we know how to write.

A ratio is EmrysFilter's cost divided by the other implementation's: below 1 EmrysFilter costs less, above 1 it costs more. Two implementations are timed only after tests show that they compute the same estimate, but for the pairs marked \*, whose difference a test shows to be the other library's ([The marked pairs](#the-marked-pairs)). [design/benchmarks.md](design/benchmarks.md) gives the method and the claim that each benchmark backs.

## Summary

| EmrysFilter against | Problem | Time per step |
|---|---|---|
| Hand-coded Eigen | Ranging EKF, analytic Jacobians | 0.35–0.73 |
| Hand-coded Eigen | Ranging EKF, autodiff Jacobians | 0.37–1.12 |
| Hand-coded Eigen | Attitude EKF | 1.22–1.31 |
| Hand-coded Eigen | Right-invariant EKF on SE(3) | 1.33 |
| Hand-coded Eigen | Particle filter | 1.01–1.35 (Windows 1.25–1.95) |
| Hand-coded Eigen | Rao-Blackwellized particle filter, one covariance | 0.85–1.10 (Windows 0.92–1.56) |
| Hand-coded Eigen, on Cortex-M at `-O3` | Ranging EKF | 0.76–0.93 |
| Hand-coded Eigen, on Cortex-M at `-Os` | Ranging EKF | 1.63–3.14 |
| mherb/kalman | Ranging EKF | 0.14–0.72 |
| mherb/kalman | Ranging square-root EKF | 0.21–0.40 |
| TinyEKF | Ranging EKF | 0.29–0.96 |
| TinyEKF, on Cortex-M at `-O3` | Ranging EKF | 0.42–0.76 |
| TinyEKF, on Cortex-M at `-Os` | Ranging EKF | 1.38–2.26 |
| KFCore, in `float` | Ranging U-D EKF | 0.48–0.68 |
| KFCore, on Cortex-M at `-O3` | Ranging U-D EKF | 0.57–2.04 |
| KFCore, on Cortex-M at `-Os` | Ranging U-D EKF | 1.87–2.36 |
| sfwa/ukf \* | Attitude UKF | 1.15 |
| kalmanif | Right-invariant EKF on SE(3) | 1.00 |
| pf | Particle filter, resampled at every step | 0.90–0.98 |
| pf | Rao-Blackwellized particle filter, one covariance per particle | 0.18–0.59 |
| pf | Rao-Blackwellized particle filter, one covariance, which pf has no form for | 0.05–0.39 |

| Overhead | Time per step |
|---|---|
| Ranging EKF | 1.08–2.04 |
| Attitude EKF | 1.68–1.70 |
| Right-invariant EKF on SE(3) | 1.85 |
| Particle filter | 1.01–1.35 |
| Rao-Blackwellized particle filter, one covariance | 1.09–1.23 |
| Rao-Blackwellized particle filter, one covariance per particle | 1.22–1.43 |

A range covers every case of its row, over the three sizes of the ranging problem and, unless the row says otherwise, `double` and `float`; the Rao-Blackwellized filter runs at the two sizes in space, in `double`. The rows without a processor are with Clang on Linux; the Cortex-M rows are cycles per step in `float` on two boards. The particle filter is in both tables because one hand-written filter serves as both: it has no factorization to write two ways.

- **Hand-coded Eigen.** On the ranging problem EmrysFilter's EKF takes less time than the EKF a careful user of Eigen writes, but with autodiff Jacobians in `float` at the smallest size. On the attitude problem and on SE(3) it takes more. Its Rao-Blackwellized particle filter takes less with 24 anchors, or as long built with MSVC, and more with 6.
- **Other libraries.** On the ranging problem EmrysFilter's step takes less time than that of each library measured, at every size, with Clang; [with MSVC](#with-msvc) the smallest size differs, and the particle filter takes as long as pf's or up to an eighth longer. The gap to the EKFs is smallest at 2D with 2 anchors, where EmrysFilter's EKF and TinyEKF's take about as long, and the gap to pf's particle filter is small at every size. Its Rao-Blackwellized filter takes less than 0.6 of pf's time, and far less where one covariance serves every particle. mherb/kalman's square-root EKF updates the full covariance and factorizes it again, where EmrysFilter's updates the root, so that row does not compare two implementations of one algorithm ([below](#other-libraries)). On the attitude UKF it takes more time than sfwa/ukf, whose UKF does less work, and on SE(3) as long as kalmanif.
- **Microcontrollers.** The optimization level decides. At `-O3` EmrysFilter's EKF takes fewer cycles than hand-coded Eigen's and TinyEKF's at every size, on both boards; at `-Os` it takes more than either. Its U-D EKF takes more cycles than KFCore's at `-Os`, and at `-O3` with 24 anchors.
- **Compile time.** A benchmark's program compiles in 1.4–2.1 times the time of the same program in hand-coded Eigen.

## The problems

- **Ranging.** A receiver moving at nearly constant velocity measures its range to fixed anchors, all with the same noise. The state is position and velocity, and each step is one propagation and one update by every range. It runs at three sizes: 2D with 2 anchors (a state of 4), 3D with 6, and 3D with 24 (a state of 6). A column such as "3D, 6" is a case in space with 6 anchors.
- **Ranging with a receiver clock.** The same receiver and anchors in space, with every range too long by the offset of the receiver's clock, which drifts. It is the Rao-Blackwellized particle filter's problem: the particles sample position and velocity (6), and a Kalman filter keeps the clock's offset and drift (2).
- **Attitude.** A unit quaternion and a gyroscope bias, propagated by a 100 Hz gyroscope and updated by gravity and a magnetic field.
- **Right-invariant EKF on SE(3).** A pose propagated by a measured twist and updated by sightings of four landmarks in the body's frame, as the right-invariant EKF of Barrau and Bonnabel (2017) does it.

None of EmrysFilter's steps, nor the hand code's, allocates on the heap.

## Hand-coded Eigen

*Hand-coded Eigen* is the filter as a careful user of Eigen writes it for one problem, with fixed-size matrices and `Eigen::LLT<Matrix>{S}.solve(Pxy.transpose()).transpose()` for the gain. It runs the same algorithm as the library.

| Time per step, Linux | 2D, 2 | 3D, 6 | 3D, 24 |
|---|---|---|---|
| `double`, analytic | 0.68 | 0.73 | 0.53 |
| `double`, autodiff | 0.84 | 0.80 | 0.54 |
| `float`, analytic | 0.67 | 0.66 | 0.35 |
| `float`, autodiff | 1.12 | 0.69 | 0.37 |

| Time per step, Windows | 2D, 2 | 3D, 6 | 3D, 24 |
|---|---|---|---|
| `double`, analytic | 0.58 | 0.54 | 0.59 |
| `double`, autodiff | 0.77 | 0.61 | 0.61 |
| `float`, analytic | 0.59 | 0.53 | 0.44 |
| `float`, autodiff | 1.01 | 0.59 | 0.46 |

| Instructions per step | 2D, 2 | 3D, 6 | 3D, 24 |
|---|---|---|---|
| `double`, analytic | 0.30 | 0.42 | 0.42 |
| `double`, autodiff | 0.38 | 0.47 | 0.43 |
| `float`, analytic | 0.33 | 0.34 | 0.26 |
| `float`, autodiff | 0.37 | 0.38 | 0.28 |

| Time per step, Linux, analytic | 2D, 2 | 3D, 6 | 3D, 24 |
|---|---|---|---|
| EmrysFilter, `double` | 42 ns | 172 ns | 949 ns |
| Hand-coded Eigen, `double` | 62 ns | 235 ns | 1,789 ns |
| EmrysFilter, `float` | 40 ns | 180 ns | 733 ns |
| Hand-coded Eigen, `float` | 59 ns | 271 ns | 2,063 ns |

| Other EKFs | EmrysFilter, Linux | Hand-coded Eigen, Linux | Time, Linux | Time, Windows | Instructions |
|---|---|---|---|---|---|
| Attitude, analytic measurement Jacobians | 442 ns | 361 ns | 1.22 | 1.04 | 0.68 |
| Attitude, autodiff measurement Jacobians | 573 ns | 438 ns | 1.31 | 1.21 | 0.82 |
| Right-invariant on SE(3) | 904 ns | 682 ns | 1.33 | 1.24 | 0.69 |

The attitude filter by hand is the multiplicative EKF of Markley (2003), with a 6×6 error covariance and a covariance reset. On these two problems the library's step runs fewer instructions than hand-coded Eigen and takes more time.

### Particle filter

The bootstrap particle filter on the ranging problem, with systematic resampling when the effective sample size falls below half. The two sides, seeded alike, hold the same particles with the same weights to 1e-9 at every particle count; with the measurement's own likelihood they are bitwise equal. EmrysFilter takes the likelihood in one of three ways: from the noise's density at each particle, from the measurement's own closed form, or from the noise's density at the ranges that a function of a batch of particles returns. Each range covers 1,000, 10,000, 100,000, and 1,000,000 particles.

| Time per particle and step | Linux | Windows, Clang | Windows, MSVC |
|---|---|---|---|
| The noise's likelihood, 2D, 2 | 1.01–1.02 | 1.30–1.33 | 1.35–1.39 |
| The noise's likelihood, 3D, 6 | 1.07–1.08 | 1.29–1.31 | 1.31–1.35 |
| The noise's likelihood, 3D, 24 | 1.08 | 1.25–1.26 | 1.22–1.23 |
| Its own likelihood, 2D, 2 | 1.02–1.03 | 1.31–1.34 | 1.37–1.41 |
| Its own likelihood, 3D, 6 | 1.09–1.10 | 1.30–1.32 | 1.27–1.31 |
| Its own likelihood, 3D, 24 | 1.09 | 1.25–1.26 | 1.23–1.25 |
| Batched likelihood, 2D, 2 | 1.02–1.04 | 1.35–1.37 | 1.40–1.42 |
| Batched likelihood, 3D, 6 | 1.05–1.09 | 1.37–1.40 | 1.31–1.33 |
| Batched likelihood, 3D, 24 | 1.16–1.35 | 1.46–1.95 | 1.31–1.66 |

| Per particle and step | 2D, 2 | 3D, 6 | 3D, 24 |
|---|---|---|---|
| EmrysFilter, Linux | 139–149 ns | 220–238 ns | 232–296 ns |
| Hand-coded Eigen, Linux | 137–144 ns | 208–219 ns | 212–221 ns |
| EmrysFilter, Windows, Clang | 57–64 ns | 82–94 ns | 94–153 ns |
| Hand-coded Eigen, Windows, Clang | 43–47 ns | 63–68 ns | 75–80 ns |
| Instructions, the noise's likelihood | 1.05 | 1.06 | 1.07 |
| Instructions, its own likelihood | 1.05 | 1.07 | 1.08 |
| Instructions, batched likelihood | 1.05 | 1.01 | 1.22 |

The batched likelihood at 24 anchors costs the most, and most of all from 100,000 particles up ([#189](https://github.com/emrys-math/emrys-filter/issues/189)). On Linux most of each side's step is libstdc++'s `std::normal_distribution`, whose uniform draws take a `long double` logarithm at every call, so the Linux ratios say less about the library than the Windows ones. Instructions are counted at 1,000 particles.

### Rao-Blackwellized particle filter

The ranging problem with a receiver clock that is wrong, as in satellite navigation: every range is too long by the clock's offset, which drifts. The particles sample the receiver's position and velocity, and a Kalman filter for each particle keeps the clock's offset and drift. Every filter resamples systematically at every step, as pf does, and all of them, seeded alike, hold the same particles, clocks, covariances, and weights to 1e-9.

On this problem every particle's Kalman filter has the same covariance, because the clock's model and the ranges' Jacobian in the clock don't depend on the particle. So one covariance for all the particles is exact here (`SharedCovariance`), and hand-coded Eigen keeps one, as anyone writing this filter would. Where the model or the Jacobian depends on the particle, each needs its own covariance (`PerPointCovariance`), and the rows with one per particle are the ones to read. Each range covers 1,000, 10,000, 100,000, and 1,000,000 particles.

| Time per particle and step, one covariance | Linux | Windows, Clang | Windows, MSVC |
|---|---|---|---|
| 3D, 6 | 1.08–1.10 | 1.47–1.56 | 1.50–1.54 |
| 3D, 24 | 0.85–0.88 | 0.92–0.96 | 1.00–1.05 |

| Per particle and step, 3D, 6 | Linux | Windows, Clang | Windows, MSVC | Instructions |
|---|---|---|---|---|
| EmrysFilter, one covariance | 259–274 ns | 113–124 ns | 132–139 ns | 1,665 |
| Hand-coded Eigen, one covariance | 240–249 ns | 77–80 ns | 87–91 ns | 1,464 |
| EmrysFilter, one per particle | 383–415 ns | 220–242 ns | 288–308 ns | 3,283 |
| pf, one per particle | 682–711 ns | 517–536 ns | 681–701 ns | 11,615 |

| Per particle and step, 3D, 24 | Linux | Windows, Clang | Windows, MSVC | Instructions |
|---|---|---|---|---|
| EmrysFilter, one covariance | 343–362 ns | 199–208 ns | 231–240 ns | 3,794 |
| Hand-coded Eigen, one covariance | 401–412 ns | 215–218 ns | 229–232 ns | 3,402 |
| EmrysFilter, one per particle | 1,187–1,231 ns | 1,374–1,407 ns | 1,878–1,922 ns | 22,755 |
| pf, one per particle | 6,436–6,540 ns | 8,158–8,180 ns | 9,633–9,672 ns | 172,547 |

pf's rows are compared [below](#other-libraries). The normal draws weigh on the Linux ratios here as they do for the [particle filter](#particle-filter), most with 6 anchors and one covariance. Instructions are counted at 1,000 particles.

## Other libraries

The libraries compared are popular, established, and well engineered, and their users find them fast enough for their work. The comparison shows whether EmrysFilter's steps take time in the same range as theirs. A library with fewer filters to serve can be tuned further for them than EmrysFilter can, so a ratio here is of the commit of each library that `benchmarks/CMakeLists.txt` fetches, and changes as the library does.

Each filter is written as its library's users write it, with the analytic Jacobian, the only one these libraries have. Most pairs agree to 1e-9 in `double` and 1e-4 in `float`. TinyEKF and OpenCV run in `float` unless told otherwise, so their `float` rows are what their users get by default. In a row marked \* the pair does not agree; mherb/kalman's EKF and TinyEKF's agree with EmrysFilter's in `float` at 2D with 2 anchors, and not at the larger sizes.

| EKF | 2D, 2 | 3D, 6 | 3D, 24 |
|---|---|---|---|
| mherb/kalman, `double`, instructions | 0.50 | 0.23 | 0.13 |
| mherb/kalman, `double`, time | 0.72 | 0.34 | 0.16 |
| mherb/kalman, `float` \*, instructions | 0.48 | 0.20 | 0.10 |
| mherb/kalman, `float` \*, time | 0.61 | 0.37 | 0.14 |
| TinyEKF, `double`, instructions | 0.73 | 0.40 | 0.33 |
| TinyEKF, `double`, time | 0.91 | 0.55 | 0.34 |
| TinyEKF, `float` \*, instructions | 0.81 | 0.31 | 0.25 |
| TinyEKF, `float` \*, time | 0.96 | 0.59 | 0.29 |

| Against mherb/kalman | 2D, 2 | 3D, 6 | 3D, 24 |
|---|---|---|---|
| Square-root EKF, `double`, instructions | 0.04 | 0.10 | 0.20 |
| Square-root EKF, `double`, time | 0.23 | 0.29 | 0.40 |
| Square-root EKF, `float`, instructions | 0.02 | 0.06 | 0.13 |
| Square-root EKF, `float`, time | 0.21 | 0.30 | 0.29 |
| UKF, `double` \*, instructions | 0.58 | 0.42 | 0.28 |
| UKF, `double` \*, time | 0.78 | 0.61 | 0.37 |
| UKF, `float` \*, instructions | 0.56 | 0.34 | 0.24 |
| UKF, `float` \*, time | 0.90 | 0.67 | 0.30 |
| Square-root UKF, `double` \*, instructions | 0.25 | 0.43 | 0.52 |
| Square-root UKF, `double` \*, time | 0.50 | 0.64 | 0.67 |
| Square-root UKF, `float` \*, instructions | 0.21 | 0.33 | 0.37 |
| Square-root UKF, `float` \*, time | 0.53 | 0.57 | 0.41 |

The square-root EKF's rows compare two different updates. mherb/kalman's keeps a square root of the covariance between steps, but each update forms the covariance $P$ from it, subtracts $K H P$, and factorizes the difference again. The subtraction loses digits, as the covariance form's does, when a measurement is far more precise than the prior, which is the case a square-root filter is for. EmrysFilter's updates the root itself and never forms $P$. The two agree on this problem, whose measurements are not that precise, so the rows give the time that a user of each library spends, and not how EmrysFilter's update compares with another implementation of the same one ([#234](https://github.com/emrys-math/emrys-filter/issues/234)).

| EKF, time per step | 2D, 2 | 3D, 6 | 3D, 24 |
|---|---|---|---|
| EmrysFilter, `double` | 44 ns | 170 ns | 952 ns |
| mherb/kalman, `double` | 61 ns | 498 ns | 5,926 ns |
| TinyEKF, `double` | 46 ns | 313 ns | 2,935 ns |
| EmrysFilter, `float` | 40 ns | 181 ns | 731 ns |
| mherb/kalman, `float` \* | 65 ns | 496 ns | 5,347 ns |
| TinyEKF, `float` \* | 42 ns | 304 ns | 2,522 ns |

EmrysFilter's times are those of its runs against mherb/kalman; they differ by a few percent between runners, so times from different runners compare only to about that.

| U-D EKF in `float`, against KFCore | 2D, 2 | 3D, 6 | 3D, 24 |
|---|---|---|---|
| Instructions | 0.23 | 0.32 | 0.50 |
| Time, Linux | 0.48 | 0.68 | 0.68 |
| Time, Windows | 0.36 | 0.51 | 0.65 |

KFCore's U-D filter is built as C and runs in `float` alone, so its pair is EmrysFilter's `UdKalmanFilter` in `float`.

| Other problems | Instructions | Time, Linux | Time, Windows |
|---|---|---|---|
| Attitude UKF, against sfwa/ukf \* | 0.77 | 1.15 | 1.08 |
| Right-invariant EKF on SE(3), against kalmanif | 0.57 | 1.00 | 0.84 |

The attitude UKF is EmrysFilter's `KalmanFilter` with `Unscented` over a `UnitQuaternion` in the Gibbs vector's chart, with sfwa/ukf's parameters, updated by both reference vectors at once.

**Against pf** the filter is the bootstrap particle filter on the ranging problem, with systematic resampling at every step, since pf resamples on a schedule and not by the effective sample size; so these rows are not those of [hand-coded Eigen's](#particle-filter). The two sides, seeded alike, hold the same particles to 1e-9 at 1,000 and 10,000 particles. At more, pf's rounding as it adds up its resampling positions gives a few particles another ancestor, so there the runner compares the particles after one step and the estimates after 20. pf's model is written as its users write it, a class that supplies the model as virtual functions, with the closed-form likelihood of the hand code; EmrysFilter takes the likelihood from the noise's density or from that closed form. Each range covers 1,000, 10,000, 100,000, and 1,000,000 particles. pf holds a step's working arrays on the stack, up to 80 bytes per particle here, so the runner has a stack of 128 MB; the default is 1 MB on Windows and usually 8 MB on Linux.

| Time per particle and step, against pf | Linux | Windows, Clang | Windows, MSVC |
|---|---|---|---|
| The noise's likelihood, 2D, 2 | 0.90–0.91 | 0.96–0.98 | 1.09–1.11 |
| The noise's likelihood, 3D, 6 | 0.97 | 0.93–0.94 | 1.08–1.10 |
| The noise's likelihood, 3D, 24 | 0.96–0.97 | 0.90–0.91 | 1.00–1.02 |
| Its own likelihood, 2D, 2 | 0.91 | 0.98–0.99 | 1.10–1.12 |
| Its own likelihood, 3D, 6 | 0.98 | 0.94–0.95 | 1.05–1.07 |
| Its own likelihood, 3D, 24 | 0.98 | 0.90–0.91 | 1.03–1.05 |

| Per particle and step | 2D, 2 | 3D, 6 | 3D, 24 |
|---|---|---|---|
| EmrysFilter, Linux | 141–146 ns | 226–234 ns | 231–238 ns |
| pf, Linux | 156–161 ns | 234–240 ns | 237–245 ns |
| EmrysFilter, Windows, Clang | 56–60 ns | 79–85 ns | 92–96 ns |
| pf, Windows, Clang | 57–61 ns | 84–90 ns | 101–107 ns |
| EmrysFilter, Windows, MSVC | 65–69 ns | 96–104 ns | 117–124 ns |
| pf, Windows, MSVC | 59–62 ns | 90–95 ns | 115–121 ns |
| Instructions, the noise's likelihood | 0.82 | 0.89 | 0.90 |
| Instructions, its own likelihood | 0.83 | 0.90 | 0.90 |

On Linux most of each side's step is the normal draws, as it is against hand-coded Eigen. Instructions are counted at 1,000 particles.

**Against pf's Rao-Blackwellized filter**, `rbpf_kalman`, the problem is the one of [hand-coded Eigen's](#rao-blackwellized-particle-filter), in `double`. pf keeps a Kalman filter with a covariance of its own for every particle and has no form with one for all, so the row with one covariance per particle compares the same work, and the row with one covariance gives what a user of EmrysFilter runs on this problem.

| Time per particle and step, against pf | Linux | Windows, Clang | Windows, MSVC |
|---|---|---|---|
| One covariance per particle, 3D, 6 | 0.56–0.59 | 0.43–0.45 | 0.42–0.44 |
| One covariance per particle, 3D, 24 | 0.18–0.19 | 0.17 | 0.19–0.20 |
| One covariance, 3D, 6 | 0.38–0.39 | 0.22–0.23 | 0.19–0.20 |
| One covariance, 3D, 24 | 0.05–0.06 | 0.02–0.03 | 0.02 |

pf's Kalman filter does not compile for more than one measurement at a time, so the pair supplies its update with one type corrected and every operation as pf has it ([#216](https://github.com/emrys-math/emrys-filter/issues/216)).

**Against OpenCV's `cv::KalmanFilter`** EmrysFilter's EKF takes 2 to 5% of OpenCV's time at every size and in either scalar, which is the cost of OpenCV's matrices sized at run time and of its singular value decomposition at each update. OpenCV's rows are left out of the tables, and of the summary.

## Overhead

The overhead is EmrysFilter's time over that of the best case: the same algorithm written by hand for the one problem, with the library's factorization and substitution written out too, as fast as we know how to make it. When the library measures faster than the best case, the best case is at fault, and it is rewritten before the numbers are published. It is a standard to measure the library against, not code that we expect a user to write.

The fastest code differs from one compiler to another. The best case here is written for Clang on Linux. The Windows compilers would each need a best case of their own, so the overhead is given for Clang on Linux alone.

| Ranging EKF, time | 2D, 2 | 3D, 6 | 3D, 24 |
|---|---|---|---|
| `double`, analytic | 1.33 | 1.36 | 1.08 |
| `double`, autodiff | 1.69 | 1.44 | 1.11 |
| `float`, analytic | 1.23 | 1.43 | 1.09 |
| `float`, autodiff | 2.04 | 1.37 | 1.11 |

| Ranging EKF, instructions | 2D, 2 | 3D, 6 | 3D, 24 |
|---|---|---|---|
| `double`, analytic | 2.44 | 1.31 | 1.07 |
| `double`, autodiff | 2.30 | 1.30 | 1.07 |
| `float`, analytic | 2.06 | 1.32 | 1.08 |
| `float`, autodiff | 2.18 | 1.28 | 1.08 |

| Other filters | Best case | EmrysFilter | Overhead, time | Overhead, instructions |
|---|---|---|---|---|
| Attitude EKF, analytic measurement Jacobians | 264 ns | 442 ns | 1.68 | 1.46 |
| Attitude EKF, autodiff measurement Jacobians | 338 ns | 573 ns | 1.70 | 1.47 |
| Right-invariant EKF on SE(3) | 488 ns | 904 ns | 1.85 | 1.78 |

The particle filter's best case is its hand-coded Eigen, whose Linux ratios [above](#particle-filter) are its overhead.

The Rao-Blackwellized particle filter, on the [ranging problem with a receiver clock](#rao-blackwellized-particle-filter), has a best case for each of its two forms:

| Rao-Blackwellized particle filter | 3D, 6 | 3D, 24 |
|---|---|---|
| One covariance, time | 1.20–1.23 | 1.09–1.13 |
| One covariance per particle, time | 1.36–1.43 | 1.22–1.26 |
| One covariance, instructions | 1.18 | 1.35 |
| One covariance per particle, instructions | 1.45 | 1.34 |

The best cases against each other give what a covariance per particle costs in itself, where one would do: 1.30–1.32 times the time with 6 anchors and 3.05–3.09 with 24.

At 2D with 2 anchors in `double` with analytic Jacobians, the best case takes 179 instructions and 31 ns, and the library 437 and 42 ns. The library's fixed cost per step decides the ratio there, and the arithmetic, which both sides do alike, decides it at 3D with 24. On SE(3) the best case forms each sighting's residual in the frame where its Jacobian is constant, and the library does not yet ([#191](https://github.com/emrys-math/emrys-filter/issues/191)).

## On Cortex-M

### Cycles per step

The ranging EKF in `float` with the analytic Jacobian, each implementation stepped over the same 200 simulated steps on a NUCLEO-F446RE (Cortex-M4F at 180 MHz, 5 flash wait states, the flash's ART cache and prefetch on) and a NUCLEO-F767ZI (Cortex-M7 at 216 MHz, 7 flash wait states, the core's L1 caches on, data and stack in DTCM). A step is a propagation and an update, timed by the core's cycle counter. Each implementation is a program of its own, so that the code GCC makes of one, and where it puts it, does not depend on the others. Each cell is the median cycles of a step. In parentheses is EmrysFilter's cycles over that implementation's: its EKF's over hand-coded Eigen's and TinyEKF's, and its U-D EKF's over KFCore's. Every estimate ends within 2 m of the true position ([benchmarks/cortex_m/](../benchmarks/cortex_m/), the `cycles` target).

In Release (`-O3`):

| Case | Implementation | Cortex-M4F | Cortex-M7 |
|---|---|---:|---:|
| 2D, 2 anchors | EmrysFilter | 1,468 | 966 |
| 2D, 2 anchors | Hand-coded Eigen | 1,607 (0.91) | 1,111 (0.87) |
| 2D, 2 anchors | TinyEKF | 1,939 (0.76) | 1,501 (0.64) |
| 2D, 2 anchors | EmrysFilter U-D | 5,072 | 2,910 |
| 2D, 2 anchors | KFCore | 8,872 (0.57) | 5,003 (0.58) |
| 3D, 6 anchors | EmrysFilter | 11,369 | 6,597 |
| 3D, 6 anchors | Hand-coded Eigen | 12,232 (0.93) | 8,044 (0.82) |
| 3D, 6 anchors | TinyEKF | 21,962 (0.52) | 12,733 (0.52) |
| 3D, 6 anchors | EmrysFilter U-D | 23,566 | 12,772 |
| 3D, 6 anchors | KFCore | 24,608 (0.96) | 14,805 (0.86) |
| 3D, 24 anchors | EmrysFilter | 106,648 | 69,960 |
| 3D, 24 anchors | Hand-coded Eigen | 139,913 (0.76) | 84,350 (0.83) |
| 3D, 24 anchors | TinyEKF | 254,550 (0.42) | 154,907 (0.45) |
| 3D, 24 anchors | EmrysFilter U-D | 106,461 | 55,521 |
| 3D, 24 anchors | KFCore | 52,148 (2.04) | 35,085 (1.58) |

In MinSizeRel (`-Os`):

| Case | Implementation | Cortex-M4F | Cortex-M7 |
|---|---|---:|---:|
| 2D, 2 anchors | EmrysFilter | 14,302 | 9,116 |
| 2D, 2 anchors | Hand-coded Eigen | 8,406 (1.70) | 5,600 (1.63) |
| 2D, 2 anchors | TinyEKF | 9,586 (1.49) | 5,389 (1.69) |
| 2D, 2 anchors | EmrysFilter U-D | 19,905 | 12,351 |
| 2D, 2 anchors | KFCore | 10,658 (1.87) | 6,398 (1.93) |
| 3D, 6 anchors | EmrysFilter | 56,388 | 38,907 |
| 3D, 6 anchors | Hand-coded Eigen | 34,012 (1.66) | 22,155 (1.76) |
| 3D, 6 anchors | TinyEKF | 40,735 (1.38) | 21,048 (1.85) |
| 3D, 6 anchors | EmrysFilter U-D | 60,585 | 37,081 |
| 3D, 6 anchors | KFCore | 31,695 (1.91) | 18,449 (2.01) |
| 3D, 24 anchors | EmrysFilter | 462,226 | 368,873 |
| 3D, 24 anchors | Hand-coded Eigen | 187,660 (2.46) | 117,570 (3.14) |
| 3D, 24 anchors | TinyEKF | 269,125 (1.72) | 162,912 (2.26) |
| 3D, 24 anchors | EmrysFilter U-D | 159,677 | 93,133 |
| 3D, 24 anchors | KFCore | 67,518 (2.36) | 45,883 (2.03) |

At `-Os` GCC inlines little of Eigen, and EmrysFilter's step takes 4.3–9.7 times its cycles at `-O3`, hand-coded Eigen's 1.3–5.2 times, and TinyEKF's, whose every product is a loop over arrays, 1.1–4.9 times. EmrysFilter's ratios at 24 anchors, the EKF's at `-Os` and the U-D EKF's at both levels, are the subject of an open issue ([#189](https://github.com/emrys-math/emrys-filter/issues/189)). In Release EmrysFilter's EKF step takes from 8 to 592 µs on the M4F and from 4 to 324 µs on the M7.

### Footprint

The same programs in `float` with the analytic Jacobian, built in MinSizeRel with no heap, exceptions, or RTTI. A filter's footprint is its program's code less that of the simulator that drives it, which every program shares. Each program runs under QEMU and ends within 2 m of the true position ([benchmarks/cortex_m/](../benchmarks/cortex_m/), the `footprint` target).

| `.text` less the simulator's, bytes | M4F, 2D, 2 | M4F, 3D, 6 | M4F, 3D, 24 | M7, 2D, 2 | M7, 3D, 6 | M7, 3D, 24 |
|---|---:|---:|---:|---:|---:|---:|
| EmrysFilter | 8,560 | 12,248 | 12,344 | 8,384 | 12,208 | 12,296 |
| Hand-coded Eigen | 7,720 | 10,344 | 11,560 | 7,560 | 10,200 | 11,512 |
| TinyEKF | 2,016 | 2,672 | 2,824 | 1,792 | 2,504 | 2,712 |
| EmrysFilter U-D | 12,840 | 16,272 | 15,832 | 12,616 | 16,104 | 15,736 |
| KFCore | 5,940 | 6,028 | 6,060 | 5,620 | 5,892 | 5,964 |

EmrysFilter's EKF takes 1.07–1.20 times hand-coded Eigen's code and 4.2–4.9 times TinyEKF's; its U-D EKF takes 2.2–2.7 times KFCore's. None adds `.data`; EmrysFilter adds 4 bytes of `.bss`, and hand-coded Eigen 12.

| Largest stack frame on the M4F, bytes | 2D, 2 | 3D, 6 | 3D, 24 |
|---|---:|---:|---:|
| Simulator | 3,760 | 5,216 | 6,056 |
| EmrysFilter | 4,768 | 6,824 | 13,848 |
| Hand-coded Eigen | 3,856 | 5,528 | 9,832 |
| TinyEKF | 4,472 | 7,544 | 19,976 |
| EmrysFilter U-D | 4,760 | 6,672 | 11,728 |
| KFCore | 4,344 | 6,536 | 10,288 |

The largest frame is the program's own, which holds the simulator's state and the filter, but for hand-coded Eigen at 3D with 24 anchors, where it is the update's.

## Compile time

The wall seconds to compile each benchmark as a program uses it, and in parentheses the ratio to the same program in hand-coded Eigen, each translation unit compiled alone on an idle machine, the least of three runs.

| Unit | Clang Release | Clang Debug | GCC Release | MSVC Release |
|---|---:|---:|---:|---:|
| Ranging EKF, analytic | 2.8 (1.63) | 3.6 (1.58) | 3.0 (1.45) | 6.6 (1.54) |
| Ranging EKF, autodiff | 2.9 (1.63) | 3.6 (1.60) | 3.3 (1.53) | 7.4 (1.45) |
| Attitude EKF, analytic | 4.0 (1.60) | 5.5 (1.62) | 5.1 (1.53) | 10.5 (1.55) |
| Attitude EKF, autodiff | 4.4 (1.72) | 6.2 (1.60) | 5.5 (1.52) | 12.6 (1.47) |
| Right-invariant EKF on SE(3) | 4.2 (1.77) | 6.6 (1.88) | 5.5 (1.70) | 13.2 (1.74) |
| Particles, the noise's likelihood | 3.0 (2.11) | 3.8 (2.02) | 3.7 (1.94) | 6.7 (1.86) |
| Particles, its own likelihood | 2.9 (2.10) | 3.8 (2.02) | 3.7 (1.95) | 6.6 (1.85) |
| `EmrysFilter.h` alone, against `Eigen/Dense` | 1.6 (2.24) | 1.6 (2.13) | 1.4 (1.72) | 2.3 (2.01) |
| `examples/consumer/main.cpp` | 3.4 | 3.7 | 4.3 | 6.6 |

Peak memory is 1.3–2.1 times that of hand-coded Eigen's program, at most 1.7 GB (Right-invariant EKF on SE(3), Clang Debug). `python tools/compile_cost.py <build directory>` measures them.

## With MSVC

Every pair but OpenCV's also builds with MSVC 19.52 (the `msvc-bench` preset, `/O2`) and agrees as it does with Clang. Times on Windows:

| Time per step, MSVC, against hand-coded Eigen | 2D, 2 | 3D, 6 | 3D, 24 |
|---|---|---|---|
| Ranging EKF, `double`, analytic | 0.99 | 0.67 | 0.72 |
| Ranging EKF, `double`, autodiff | 0.97 | 0.76 | 0.74 |
| Ranging EKF, `float`, analytic | 1.03 | 0.77 | 0.51 |
| Ranging EKF, `float`, autodiff | 1.15 | 0.85 | 0.63 |

The attitude EKF takes 1.15 times hand-coded Eigen's time with analytic Jacobians and 1.15 with autodiff, and the right-invariant EKF 1.22 times. The particle filter's ratios are [above](#particle-filter), and so are the [Rao-Blackwellized filter's](#rao-blackwellized-particle-filter).

MSVC's steps are longer than Clang's on the same machine: EmrysFilter's at 2D with 2 anchors takes 94 ns against 43, in `double` with analytic Jacobians. Against the other libraries built by MSVC, EmrysFilter's EKF takes 1.30 times mherb/kalman's time at 2D with 2 anchors in `double` and 1.57 in `float`, and its UKF 1.05 and 1.31 times; at the other sizes, in the square-root forms, and against TinyEKF (0.22–0.84) and KFCore (0.62–0.75), EmrysFilter takes less. Its attitude UKF takes 1.16 times sfwa/ukf's, and its right-invariant EKF 0.74 times kalmanif's. Its particle filter takes 1.00–1.12 times pf's time, and its Rao-Blackwellized filter less than half of it.

## The marked pairs

A pair of [Other libraries](#other-libraries) marked \* does not agree in its estimate. The largest distance over the run, relative to the size of the mean and of the covariance of the estimate it is measured from, as mean / covariance:

| Marked pair | Measured from | EmrysFilter | Other library, 2D, 2 | 3D, 6 | 3D, 24 |
|---|---|---|---|---|---|
| EKF, `float`, mherb/kalman | the `double` estimate | up to 7e-6 / 5e-5 | 2e-6 / 6e-6 | 2e-4 / 6e-4 | 1e-3 / 1e-2 |
| EKF, `float`, TinyEKF | the `double` estimate | up to 7e-6 / 5e-5 | 2e-6 / 1e-6 | 2e-4 / 2e-3 | 5e-3 / 3e-2 |
| EKF, `float`, OpenCV | the `double` estimate | up to 7e-6 / 5e-5 | 1e-4 / 1e-3 | 4e-4 / 6e-3 | 1e-3 / 2e-2 |
| UKF and square-root UKF, `double`, mherb/kalman | EmrysFilter's filter | | 5e-4 / 2e-3 | 9e-4 / 2e-3 | 3e-3 / 4e-3 |
| UKF, `float`, mherb/kalman | each library's own `double` UKF | up to 1e-5 / 6e-5 | 2e-6 / 3e-5 | 4e-4 / 2e-3 | 1e-2 / 6e-2 |
| Square-root UKF, `float`, mherb/kalman | each library's own `double` filter | up to 3e-6 / 2e-5 | 2e-6 / 3e-5 | 8e-6 / 3e-5 | 2e-5 / 1e-4 |

The findings below about a changed copy of a library, and about filters without process noise, are from 2026-12-17 and earlier, at 2D with 4, 8, and 16 anchors and 3D with 6, 12, and 24.

- **mherb/kalman** (`9f40c2f`, 2018-08-22).
  - *Its EKF in `float`* forms the gain with an explicit inverse of the innovation covariance (`S.inverse()`), which loses accuracy while the prior is wide. With that one line changed to solve by the Cholesky factor of $S$, it stays within 6e-5 of the `double` estimate at every size.
  - *Its two UKFs* compute the innovation and cross covariances from sigma points drawn before the process noise was added, so both leave the process noise out. On a linear problem, where a UKF gives the Kalman filter's estimate, its UKF agrees with its own EKF to 1e-12 without process noise and differs by 2e-3 in the covariance with this problem's. Without process noise the two libraries' UKFs agree on the ranging problem to 1e-5 in 2D and 1e-3 in 3D.
  - *Its UKF in `float`* also strays from its own `double` UKF, by up to 1e-2 in the mean, likely because it too forms the gain with an explicit inverse.
  - Its square-root UKF allocates on the heap in its propagation, so its times include its allocator.
- **TinyEKF** (`ba0d2a9`, 2026-04-09) runs in `float` unless `_float_t` is defined. Its estimate strays in `float` while the prior is wide, from three of its choices together: the gain through an explicit inverse of $S$, the covariance updated as $(I - G H) P$, and no triangle mirrored. With all three changed it stays within 4e-5 of the `double` estimate; no one of them alone suffices.
- **OpenCV** 4.14.0 (core, imgproc, and video built from source in Release with its default CPU flags). `cv::KalmanFilter` is linear, and runs as an EKF by the pseudo-measurement $z - h(x) + H x$.
  - *In `double`* it never makes its covariance symmetric again, and the asymmetry grows: after 1,000 steps its covariance is 3e-6 to 1e-3 from EmrysFilter's, relative to its size, and by step 2,000 the filter has diverged in 3D and its covariance is off by most of its size in 2D. So it is timed over runs of 300 steps that start over, untimed, at their end.
  - *In `float`*, its default, it strays within those 300 steps: it solves for the gain by a singular value decomposition of an innovation covariance the unmirrored covariance has left asymmetric. Solving by Cholesky instead keeps it within 1e-5 of the `double` estimate, and mirroring `errorCovPost` by `cv::completeSymm()` after each `correct()` within 4e-5.
  - At 3D with 24 anchors it allocates once per step.
- **sfwa/ukf** (`da20332`, 2026-12-09) is paired on the attitude problem with EmrysFilter's UKF in its chart, the Gibbs vector, and with its parameters. Its update does not carry the covariance to the moved mean, as EmrysFilter's does, so the pair is marked, and its step does that much less work; carried by sfwa/ukf's own reset Jacobian, its covariance after an update is EmrysFilter's to rounding (`sfwa_agreement.cpp`). At the run's end its estimate is 0.009 of EmrysFilter's standard deviation from EmrysFilter's in the attitude and 0.012 in the bias.
- **kalmanif** (`9a97a82`, 2023-04-13), over manif (`65166b3`, 2025-11-01), is paired on the invariant filter's problem and agrees to rounding, so it is not marked. Its README says: "kalmanif is very much a work in progress. As such, do not expect it to work out of the box, nor support your application. Do expect its API to change." Its own system model adds the noise before the step, so its side of the pair is a system model of the user's own with the problem's noise after it.
- **KFCore** (`e57d028`) has its U-D filter built as C, in `float`; the pair agrees, so it is not marked.
- **pf** (`a19f769`, 2026-10-14), with Boost.Math 1.93.0, which its resamplers include, agrees particle by particle, so it is not marked. In its Rao-Blackwellized filter the pair corrects one type, without which the update of several measurements does not compile.

## Not measured yet

- The particle filter's scaling with threads under `std::execution::par`.
- The compile time of the Rao-Blackwellized particle filter's program.
- The price of each option (update form, Gaussian form, sigma points) relative to the plain EKF.
- The accuracy of each form of the Gaussian in `float` as the measurement grows more precise than the prior, which `emrys_filter_kfcore_benchmark` prints after its times and this page does not give yet.

## Running them yourself

```sh
cmake --workflow --preset clang-bench   # or gcc-bench, msvc-bench
```

This builds the runners in Release and runs them; each prints its table. The runner against pf's bootstrap filter, and pf's rows in the Rao-Blackwellized filters' runner, need `-DEMRYS_FILTER_BENCHMARK_PF=ON` at configuration, since it fetches Boost.Math, a large archive. The Linux numbers below add `-DCMAKE_CXX_FLAGS=-march=x86-64-v3` at configuration. Every number on this page is at the compiler's default inlining limits. With Clang, adding `-mllvm -inline-threshold=3000` to those flags inlines the library's larger step functions as well, which lowers EmrysFilter's counts and times far more than those of the filters written by hand ([installing](install.md) says why). To count instructions, on Linux:

```sh
valgrind --tool=callgrind --toggle-collect='*runSteps*' \
    build/clang-bench/benchmarks/emrys_filter_ranging_benchmark --count
callgrind_annotate --inclusive=yes callgrind.out.<pid>
```

The Cortex-M programs are a project of their own, [benchmarks/cortex_m/](../benchmarks/cortex_m/), built with the Arm GNU toolchain; the comment at the top of its `CMakeLists.txt` gives the commands, under QEMU and on the boards.

## Machines

- **Instructions:** Clang 21.1.8 with `-march=x86-64-v3`, Callgrind under Ubuntu 26.04 in WSL2.
- **Time on Linux:** Intel Core i9-13900F, Ubuntu 26.04 under WSL2 with Clang 21.1.8 and `-march=x86-64-v3`, pinned to one CPU by `taskset` at normal priority.
- **Time on Windows:** the same machine, Windows 11 with Clang 22.1.8 and no `-march`, and with MSVC 19.52, at high priority on one CPU, a performance core.
- **Each time** is the median of three runs, and each run the median of 2,000 batches of steps, but for the particle filter at 100,000 particles, of 500 batches, and at 1,000,000, one run of 100, or the median of three against pf with Clang on Windows, where the first run was disturbed. The Rao-Blackwellized filter's runs are the median of 1,000 batches at 1,000 particles, 200 at 10,000, and 30 at 100,000, and at 1,000,000 one run of 5.
- **Footprint:** the Arm GNU toolchain 14.2.1, MinSizeRel, and QEMU 10.2.1.
- **Cycles on Cortex-M:** a NUCLEO-F446RE and a NUCLEO-F767ZI with ST-LINK firmware V2J49M36, the Arm GNU toolchain 15.3.Rel2 (GCC 15.3.1) under Windows 11, and OpenOCD 0.12.0.
- **Compile time:** the same machine, Windows 11 with Clang 22.1.8 and MSVC 19.52, on the performance cores, and GCC 15.2 under Ubuntu 26.04 in WSL2.

Every number was measured at `47fcf64f` on 2026-12-24, but for those against pf, measured on 2026-12-25 at `0337139b` for 1,000 and 10,000 particles and at `a6c67f59` for more, those of the Rao-Blackwellized particle filter, measured on 2026-12-26 with the library at `ce26fa90`, and the findings that [The marked pairs](#the-marked-pairs) dates.
