# EmrysFilter

[![CI](https://github.com/emrys-math/emrys-filter/actions/workflows/dev.yml/badge.svg?branch=dev)](https://github.com/emrys-math/emrys-filter/actions/workflows/dev.yml) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24195424.svg)](https://doi.org/10.5281/zenodo.24195424) [![OpenSSF Best Practices](https://www.bestpractices.dev/projects/17308/badge)](https://www.bestpractices.dev/projects/17308)

**EmrysFilter is a fast, flexible, header-only C++23 library of Kalman, particle, grid, and Markov filters and smoothers using Eigen 5.  Composable pieces encompassing nearly every major sequential Bayesian estimator from the Kalman filter to the Rao-Blackwellized particle filter.  Low- and no-cost abstractions for speed, allocation- and exception-free on bounded states for microcontrollers, and parallel execution for multicore machines.  Engineered by humans and agents for humans and agents.**

A linear Kalman filter that tracks a target in the plane from position fixes:

<!-- snippet: tests/pages/readme.cpp readme-filter -->
```cpp
#include <EmrysFilter/EmrysFilter.h>

#include <format>
#include <iostream>

using namespace Emrys;

// The state is named blocks: a position and a velocity in the plane.
struct Position : Linear<2> {};
struct Velocity : Linear<2> {};
using State = Composite<Position, Velocity>;

int main() {
    // The target moves at nearly constant velocity.
    auto const motion = ConstantVelocity<Position, Velocity>{0.1};

    // A GPS fix measures the position, with 1 m^2 of noise on each axis.
    auto const gps = measurementModel(
        affine(on<Position>(Eigen::Matrix2d::Identity())),
        additiveNoise(Variance{1.0}));

    // Before the first fix: near the origin, moving slowly.
    auto const prior = GaussianParams<State>{
        ValueVector<State>{0.0, 0.0, 1.0, 0.5},
        DifferenceVector<State>{10.0, 10.0, 1.0, 1.0}.asDiagonal()};
    auto filter = KalmanFilter{motion, prior};

    // A fix arrives every half second.
    Eigen::Vector2d const fixes[] = {{0.6, 0.2}, {1.1, 0.4}, {1.4, 0.8}};
    for (auto const & fix : fixes) {
        filter.propagate(0.5);
        if (!filter.update(observe(gps, fix))) {
            return 1;  // the innovation covariance was not positive definite
        }
    }
    auto const velocity = filter.state().marginal<Velocity>().copy();
    std::cout << std::format("{:.3}\n", velocity);
}
```

```
Gaussian of dimension 2
  mean: 0.934 0.532
  covariance:
    0.715     0
        0 0.715
```

A measurement model names the state blocks it needs and can be used with any filter whose state includes them, regardless of layout.  The algorithm to use for processing a non-linear update is an argument to the `update()` call, so a single filter can easily mix-and-match with no other code changes.  Using the same Kalman filter from above, add a radar at the origin that measures a range and a bearing, with bearing wrapping at plus and minus pi:

<!-- snippet: tests/pages/readme.cpp readme-radar -->
```cpp
struct Range : Linear<1> {};
struct Bearing : RadiansPi<1> {};

Eigen::Matrix2d const radarNoise = Eigen::Vector2d{1.0, 1e-4}.asDiagonal();
auto const radar = measurementModel(
    []<typename T>(auto const & inSpace, auto const & x) {
        auto const p = block<Position>(inSpace, x);
        return Eigen::Matrix<T, 2, 1>{p.norm(), atan2Of<T>(p(1), p(0))};
    },
    reads(path<Position>),
    writes(path<Range>, path<Bearing>),
    additiveNoise(radarNoise));

// z is the measured range and bearing.
auto const updated =
    filter.update(observe(methods::linearized(), radar, z));
```

`methods::linearized()` is the extended Kalman filter's update, and it differentiates the function automatically; if your model computes a Jacobian, it will use that instead.  Write `methods::unscented()`, `methods::iterated(methods::linearized())`, or `methods::gaussHermite<3>()` in its place and the update is that of a UKF, an iterated EKF, or a Gauss-Hermite filter. Write `SqrtKalmanFilter` in place of `KalmanFilter` and the filter runs in square-root form. The state, the models, and the measurements don't change. The programs in [examples/](examples/) are complete estimators, from this filter to a Rao-Blackwellized particle filter, and each simulates its problem and checks that its filter is consistent.

## How it fits together

The layers a user works with, each built on the ones before it:

- **Spaces** say what a state is made of: a `Composite` of named blocks, each a vector, an angle, a unit quaternion, a repeated block such as a growing map, or a discrete mode.
- **Distributions** put probability on a space: the Gaussian in five forms, mixtures, particle sets, grids, categoricals, and hybrids of a discrete mode and a continuous state.
- **Models** say how a state moves and is observed, and each measurement chooses its own method.
- **Filters** are the recursions over all of that, each a state with `propagate()` and `update()`, and the smoothers estimate past states from later data.

## Why EmrysFilter

- **One design, every representation.** A filter's state is any distribution over any space, so the estimators are combinations, not special cases: a mixture of IMM filters, a particle filter whose particles each carry a Gaussian, a grid of Kalman filters. Marginals, conditionals, smoothing, and printing are written once and work on all of them.
- **States on manifolds.** A space knows how to add a difference to a value and how to subtract two values, so a residual across an angle wraps, and a quaternion's covariance is three by three. Code names a block (`marginal<Position>()`) and never indexes it.
- **Efficient and embedded-friendly.** Nothing sized by a bounded space allocates, and the tests build with `EIGEN_RUNTIME_NO_MALLOC` to check it for every filter's steps. The library throws nothing, reports failure through `std::expected`, and builds with `-fno-exceptions -fno-rtti` and for Cortex-M. The scalar is a template parameter, so a `float` filter computes in `float` throughout. EmrysFilter is written for users who care about speed, as anyone who chooses C++ does. It does not aim to be the best choice for every project whose first requirement is speed: a filter written for one problem, or a library built around a few filters, can be tuned further than a library this broad, though on some problems EmrysFilter is the fastest of those measured. [The benchmark results](docs/benchmarks.md) time EmrysFilter against other libraries and on Cortex-M boards. On the desktop EmrysFilter's EKF took less time than each other library's in nearly every case measured. On the boards the optimization level decides: at `-O3` EmrysFilter's step takes fewer cycles than TinyEKF's in all but one case, and at `-Os` more. They also time each filter against the same filter written by hand in Eigen: written as a careful user writes it, with `Eigen::LLT`, it takes more time than EmrysFilter's on the ranging problem, and written as fast as we know how, it measures the library's overhead.
- **Parallel by policy.** Every loop over particles, mixture components, or grid cells takes an execution policy: `std::execution::par`, or a type of your own that wraps a thread pool.
- **Cited, documented, tested.** Every algorithm cites the paper it implements, and the library invents none. The tests run under GCC, Clang, MSVC, and the sanitizers. Every update returns its innovation and its NIS, so `simulate()` and the consistency monitors say whether an estimator works, without a plot.
- **Ready for a coding agent.** [AGENTS.md](AGENTS.md) routes an agent to the right page, the examples are programs to copy, and a skill in [skills/](skills/) takes an agent in your own project through building an estimator and checking it.

## The estimators

Each is the published algorithm, and its header cites the paper ([the bibliography](docs/reference/bibliography.md)). [docs/choosing.md](docs/choosing.md) says which to use for a problem, and why.

- **The Kalman family**, in `KalmanFilter`, with a method chosen for each model: the Kalman filter; the extended Kalman filter and the second-order extended Kalman filter; the unscented Kalman filter, with the spherical simplex and fourth-moment point sets as well; the cubature Kalman filter; the Gauss-Hermite filter; the divided-difference filters DD1 and DD2; the iterated extended Kalman filter and the iterated posterior linearization filter; and the Schmidt-Kalman consider update. A state may be on a manifold, such as an attitude, with the multiplicative EKF's reset, or on a Lie group, such as a pose in $SE_k(3)$ (`PoseGroup`), with the left- and right-invariant EKFs and the iterated invariant EKF.
- **The forms of the Gaussian**, each the same filter: the covariance form, the square-root form (`SqrtKalmanFilter`, which with the unscented method is the square-root UKF), the U-D form of Thornton and Bierman (`UdKalmanFilter`), the information filter (`InfoFilter`), and the square-root information filter (`SqrtInfoFilter`).
- **Mixtures and multiple models:** the Gaussian sum filter (`GaussianMixtureFilter`), with components split by nonlinearity before an update as the binomial Gaussian mixture filter splits them, mixture measurement noise for outliers and clutter, the interacting multiple model filter (`ImmFilter`), the multiple model adaptive estimator (`AmmFilter`), and a mixture of IMM filters (`MixtureFilter`).
- **Particle filters**, in `ParticleFilter`: the bootstrap filter; proposals from the measurement, among them the unscented particle filter's; the auxiliary particle filter; resample-move with a Metropolis-Hastings step; the regularized particle filter; KLD-sampling and KLD-resampling; and multinomial, residual, stratified, and systematic resampling.
- **Grids and Rao-Blackwellization:** the point-mass filter (`PointMassFilter`), the Rao-Blackwellized particle filter (`RbParticleFilter`), and the Rao-Blackwellized point-mass filter (`RbPointMassFilter`), whose particles or cells each carry a Kalman filter or an IMM filter over the rest of the state.
- **Discrete states:** the hidden Markov model's forward filter (`HiddenMarkovFilter`), in discrete or continuous time, with categorical, Poisson, and Markov-modulated Poisson measurements.
- **Smoothers**, in `Smoothers/`: Rauch-Tung-Striebel; the two-filter smoother; fixed-point and fixed-lag smoothing; the iterated extended Kalman smoother and the iterated posterior linearization smoother; the IMM smoother, Kim's smoother, and Barber's expectation correction for switching models; forward-backward smoothing of Gaussian mixtures; ancestor tracing and backward simulation for particles; and the forward-backward and Viterbi algorithms for discrete states.
- **Checks and bounds:** windowed NIS and NEES tests, and the posterior Cramér-Rao bound (`PosteriorCramerRaoBound`).
- **Planned:** fixed-gain and alpha-beta filters ([#18](https://github.com/emrys-math/emrys-filter/issues/18)), and the generalized pseudo-Bayesian filters ([#20](https://github.com/emrys-math/emrys-filter/issues/20)).

## Install

A C++23 compiler and Eigen 5.0. Eigen 5 is required, not the 3.4 that Linux distributions still ship; if CMake finds no Eigen 5, the build fetches it. CI tests GCC, Clang, Apple Clang, and MSVC, each at the version that [ci.yml](.github/workflows/ci.yml) installs, and [docs/install.md](docs/install.md) says which older compilers build it.

```cmake
include(FetchContent)
FetchContent_Declare(EmrysFilter
  GIT_REPOSITORY https://github.com/emrys-math/emrys-filter.git
  GIT_TAG        dev)
FetchContent_MakeAvailable(EmrysFilter)
target_link_libraries(my_estimator PRIVATE EmrysFilter::EmrysFilter)
```

Until 1.0, this README, the examples, and [the reference](https://emrys-math.github.io/emrys-filter/) describe the branch `dev`, which the code above fetches. A build that must not change fetches a commit of `dev` by its hash in place of `dev`. A release is fetched by its tag, such as `v0.3.0`, and the README at that tag describes it.

One file also builds without a CMake project: `clang++ -std=c++23 -O2 -I <checkout>/include -isystem <eigen> estimator.cpp`. [docs/benchmarks.md](docs/benchmarks.md) gives the compile time of a program the size of the examples. To start a project, copy [examples/consumer/](examples/consumer/). [docs/install.md](docs/install.md) covers an installed copy, `find_package`, older compilers, and microcontrollers.

## Documentation

- **Using it:** [docs/usage.md](docs/usage.md), the programs in [examples/](examples/), [docs/choosing.md](docs/choosing.md) for the choice of filter, [docs/patterns.md](docs/patterns.md) for the forms its calls take, and [the reference](https://emrys-math.github.io/emrys-filter/topics.html), the public API of every header by topic, whose [file list](https://emrys-math.github.io/emrys-filter/files.html) says what each header holds.
- **How fast it is:** [docs/benchmarks.md](docs/benchmarks.md), EmrysFilter timed against other libraries, against the same filters written by hand in Eigen, and on Cortex-M boards, and how to run the benchmarks on your own machine.
- **Why it is this way:** [docs/design/decisions.md](docs/design/decisions.md), the decisions and their reasons; the [issues](https://github.com/emrys-math/emrys-filter/issues), the planned work; and [docs/design/roadmap.md](docs/design/roadmap.md), the plans larger than one issue.
- **What it cites:** [docs/reference/bibliography.md](docs/reference/bibliography.md), and [docs/research.md](docs/research.md) for the problems that no published method solves yet.

## Scope

EmrysFilter does sequential inference on one state over time, continuous, discrete, or hybrid. When the problem is a graph, as in batch optimization and SLAM back ends, GTSAM is the tool today. For a robot in ROS, robot_localization's nodes fuse odometry, IMU, and GPS messages from a configuration file, with no filter to write; EmrysFilter is for a filter you write yourself, and has no node, messages, or transforms. Data association and track management for many targets are planned as a separate project that builds on this one, as are navigation models and analysis tools. I/O, plotting, and Python and ROS bindings are out of scope here. The [issues](https://github.com/emrys-math/emrys-filter/issues) list what is coming, including noise covariances adapted as the filter runs and the ensemble Kalman filter.

## Other libraries

Each of these runs a recursive filter over a model that its user writes, so it is a choice in place of EmrysFilter. They are popular, established, and well engineered, and fast enough for their users; the benchmarks show whether EmrysFilter's steps take time in the same range as theirs. [docs/benchmarks.md](docs/benchmarks.md) has the measurements, and section 9 of [docs/design/benchmarks.md](docs/design/benchmarks.md) lists the comparisons still to be made, with the issue for each.

| Library | What it is | Measured against EmrysFilter |
|---|---|---|
| [TinyEKF](https://github.com/simondlevy/TinyEKF) | An EKF in one C header, for microcontrollers. Its caller writes the propagation and the Jacobians. | TinyEKF's code is several times smaller, and built with `-Os` its step takes fewer cycles. Built with `-O3`, EmrysFilter's step takes fewer at every size measured, from updates of 2 measurements to updates of 24. |
| [mherb/kalman](https://github.com/mherb/kalman) | The EKF, the UKF, and their square-root forms over a vector state, header-only in C++11 on Eigen 3. | EmrysFilter has each of those filters. On the ranging problem, built with Clang, EmrysFilter's step takes less time than mherb/kalman's for each filter and at every size measured; built with MSVC, its EKF and UKF take more at the smallest. mherb/kalman is the choice where the compiler has no C++23 or the project stays on Eigen 3. |
| [sfwa/ukf](https://github.com/sfwa/ukf) | A UKF and a square-root UKF over scalars, vectors, and quaternions, header-only in C++17 on Eigen, with no heap allocation and no exception in a step. | On an attitude problem sfwa/ukf's UKF takes a little less time, and does less: its update does not carry the covariance to the moved mean. |
| [kalmanif](https://github.com/artivis/kalmanif) | An EKF, a square-root EKF, an invariant EKF, a UKF on manifolds, and a smoother over each, on the Lie groups of manif, in C++17. Its README calls it a work in progress. | EmrysFilter has the pose groups and the invariant EKF as well. On a right-invariant EKF over $SE(3)$ the two take about the same time. |
| [pf](https://github.com/tbrown122387/pf) | Bootstrap, SISR, auxiliary, and Rao-Blackwellized particle filters, header-only in C++17 on Eigen 3 and Boost. | On the ranging problem, with both bootstrap filters resampled at every step, EmrysFilter's step takes a little less time than pf's built with Clang, and a little more built with MSVC. With a Kalman filter for each particle, EmrysFilter's Rao-Blackwellized filter takes less than 0.6 of pf's time. pf's other filters are not compared. |
| A filter written by hand in Eigen | One problem's filter, with nothing in it that the problem does not need. | Written with `Eigen::LLT`, as a careful user of Eigen writes it, its step takes more time than EmrysFilter's on the ranging problem in all but one case, and less on the attitude problem and on $SE(3)$. The results page gives the library's overhead apart, against the fastest code we know how to write. |

## Status, contributing, and citing

The releases are on the [releases page](https://github.com/emrys-math/emrys-filter/releases), and `dev` is ahead of the latest. Before 1.0, a minor release may change the API, and [CHANGELOG.md](CHANGELOG.md) records every change a user can see, with what to write instead where one breaks code.

The road to 1.0 implements a large set of features first, so that the API is shaped to hold all of them while it can still change, and then reviews the mathematics behind each in detail. 0.3.0 brought Lie groups as spaces. 0.4.0 completes the features, 0.5.0 makes the public API stable with every feature still experimental, and the releases from 0.6.0 to 1.0.0 review each feature and take it out of experimental when its review is done.

To report a bug, open a [Bug report](https://github.com/emrys-math/emrys-filter/issues/new?template=bug-report.yml) issue with a short program that shows it. Report a vulnerability privately instead, as [SECURITY.md](SECURITY.md) says. The library implements algorithms from the public literature, so a feature request names the paper it would implement; see [CONTRIBUTING.md](CONTRIBUTING.md). To cite the library, use `CITATION.cff` or its DOI, [10.5281/zenodo.24195424](https://doi.org/10.5281/zenodo.24195424), which resolves to the latest release. To take the library to another language, or to C++20 or C++17, start from [docs/porting.md](docs/porting.md).

Apache License 2.0 with LLVM Exceptions ([LICENSE](LICENSE)); [NOTICE](NOTICE) says who holds any copyright.
