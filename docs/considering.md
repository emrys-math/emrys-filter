# Considering a block

Some uncertain parameters of a model are better left unestimated: a bias or a scale factor known only from its calibration, or one that the measurements observe so weakly that estimating it lets it absorb errors it doesn't cause. Leaving it out of the state makes the filter overconfident, since nothing then carries its uncertainty. A measurement can *consider* such a block instead, the Schmidt-Kalman update of Schmidt (1966): the block stays in the state, the update leaves its mean and its variance as they were, and the rest of the state, and its covariance with the block, are updated as they would be if the block were estimated. The block's effect on the estimate stays in that covariance.

<!-- snippet: tests/pages/filters.cpp consider-tags consider -->
```cpp
struct Bias : Emrys::Linear<1> {};
using State = Emrys::Composite<Heading, Bias>;

auto const fix =
    Emrys::observe(method, compass, z, Emrys::consider(Emrys::path<Bias>));
// The bias's mean and variance are the prior's.
auto const updated = filter.update(fix);
```

`consider()` takes one or more paths, each a block of the state, and the model need not read it: a gyroscope's bias that enters only through the propagation, as in [consider_bias.cpp](../examples/consider_bias.cpp), is considered through its covariance with the heading. Each measurement chooses, so one sensor can consider a block that another estimates. The innovation is the full one, so the NIS, the log-likelihood, and a gate are as without it. It works with every method and covariance update form, mixture noise, and `Emrys::methods::iterated()`, in `KalmanFilter`, `SqrtKalmanFilter`, `UdKalmanFilter`, `MixtureFilter`, and the multiple model filters. `RbPointMassFilter` and `RbParticleFilter` take it for a block of the Gaussian part, not the gridded or sampled block, which is known at each point. The information forms, the filters that weight points, and `PointMassFilter` refuse it at compile time. A smoother run over a history whose updates considered a block smooths that block as if it had been estimated.
