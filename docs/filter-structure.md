# What the filters share

Most of the library's filters are one structure with a different discrete part. This page gives that structure, what each filter is parameterized by, and what each does with a part of its state that a measurement rules out. [filters.md](filters.md) says how a filter's steps are called, and [choosing.md](choosing.md) which filter fits a problem.

## A discrete variable and a Gaussian given it

Most of the filters share one structure, a discrete variable and a Gaussian state conditioned on it, and differ in what the discrete part is and how they handle it:

| Filter | Discrete part | Handled by |
|---|---|---|
| Kalman filter with mixture noise | inlier or outlier, memoryless | enumeration, collapsed each step |
| Gaussian mixture filter | component index, unlabeled | enumeration, reduced |
| IMM | maneuver regime, Markov with transition matrix $\Pi$ | enumeration, mixed through $\Pi$ |
| Rao-Blackwellized point mass | fixed point of one block | enumeration, no mixing |
| Rao-Blackwellized particle | a sampled block | sampling |
| Hidden Markov model | the whole state, Markov through $\Pi$ or a generator | enumeration, nothing Gaussian |

Memoryless mixture noise is the IMM's case where every row of $\Pi$ is the same, and a persistent outlier process (bursts, a stuck sensor) is an IMM on the measurement side. A noise by mode (`ModeNoise`) names the mode axis whose values its components are, and gives each a weight for the filters whose mode space has no such axis:

<!-- snippet: tests/pages/filters.cpp noise-by-mode -->
```cpp
auto const noise = Emrys::additiveNoise(
    Emrys::byMode<Sensor>(
        Emrys::when<Inlier>(inlier).weight(0.9),
        Emrys::when<Outlier>(outlier).weight(0.1)));
```

An IMM whose mode space has that axis updates by it, and a filter with no mode space reads it as memoryless mixture noise of those weights. The two readings agree exactly where they should: an IMM whose chain on the sensor axis has identical rows, the alternatives' weights, is the first-order generalized pseudo-Bayesian estimator of [Bar-Shalom, Li, and Kirubarajan (2001)](reference/bibliography.md#BarShalom2001), §11.6, and that is a `KalmanFilter` whose noise is the mixture, collapsed after each update, since mixing through identical rows starts every mode from the one collapsed Gaussian. The test `ImmFilter.NoiseByModeIsMemorylessWhereNoModeSpaceHasItsAxis` checks that the two give the same state.

## The component comes first

Every filter is parameterized by its component first: `KalmanFilter` over a `Gaussian`, `MixtureFilter` over a `Mixture` of components, `ImmFilter` over a `Hybrid` of components. The recursion a component's steps run is the IMM's for a `Hybrid` and the Kalman one for any other, so a `MixtureFilter` whose components are hybrid states is a mixture of IMM filters.

## A part of the state that a measurement rules out

Every filter's update reports its outcome in one shape, which "Failure is a value" in [filters.md](filters.md#failure-is-a-value) gives. A part of the state whose branches the reduction policy rejects gets probability zero; whether the zero is stored follows from the state, and when every part is rejected the state keeps its prior:

| Filter | A part rejected |
|---|---|
| `KalmanFilter` and the form filters | (one part) |
| `GaussianMixtureFilter` | the component is dropped |
| `ImmFilter`, `AmmFilter` | the mode keeps its prior Gaussian with probability 0, which the chain can revive |
| `RbPointMassFilter` | the cell is removed; only a process model that moves the gridded block can bring it back |
| `RbParticleFilter` | the particle keeps its Gaussian with weight 0, until resampled |
| `ParticleFilter`, `HiddenMarkovFilter` | (no policy); an observation nothing explains leaves the weights |

Under the AMM's identity chain a mode of probability zero can't come back, which is what the `FloorModes` action of [upkeep.md](upkeep.md) is for.
