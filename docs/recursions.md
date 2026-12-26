# Writing a recursion or a reduction policy

A filter runs its steps through a recursion, and keeps what a reduction policy chooses of an update's branches. Either can be a type of your own, which runs inside the library's filters with nothing in the library changed. This page shows one of each.

## Writing a recursion

A filter is a state and a recursion: the process model, the propagation method, and any scratch, acting on a state passed in. `KalmanFilter`, `MixtureFilter`, and `ImmFilter` take theirs as a template argument, the last but the upkeep's: the `KalmanRecursion` or `ImmRecursion` their component names unless given one. Each deduces it from a recursion passed to the constructor, `Filter{recursion, state}`. So a step the library doesn't ship is a type of your own that meets `Emrys::Recursion` (`Filters/Recursion.h`), and it runs over one Gaussian, over one IMM's hybrid state, or over each component of a mixture with nothing in the library changed. The shortest one wraps a library recursion and changes one step. This one inflates every propagated covariance by $\alpha^2$, a fading-memory filter that forgets old measurements:

<!-- snippet: tests/pages/extending.cpp fading-memory fading-memory-use -->
```cpp
template <Emrys::Recursion Inner>
class FadingMemory {
public:
    // The members the concept checks. StateType is what the steps act on,
    // here GaussianParams<State>; Reentrant is false for a recursion with
    // scratch.
    using Scalar = typename Inner::Scalar;
    using SpaceType = typename Inner::SpaceType;
    using StateType = typename Inner::StateType;
    using ModelType = typename Inner::ModelType;
    using MethodType = typename Inner::MethodType;
    static constexpr bool Reentrant = Inner::Reentrant;
    template <Emrys::Measurement M>
    using UpdateType = typename Inner::template UpdateType<M>;
    template <Emrys::Measurement M>
    using ResultType = typename Inner::template ResultType<M>;

    FadingMemory(Inner inner, Scalar alpha)
        : m_inner{std::move(inner)}
        , m_alpha{alpha} {}

    [[nodiscard]] ModelType const & model() const { return m_inner.model(); }
    [[nodiscard]] ModelType & model() { return m_inner.model(); }
    [[nodiscard]] MethodType const & method() const { return m_inner.method(); }

    // propagate(state, dt, inputs...), or propagate(state, inputs...) with a
    // fixed-step model
    template <typename... Args>
    void propagate(StateType & state, Args const &... args) const {
        m_inner.propagate(state, args...);
        state.setCovariance(m_alpha * m_alpha * state.covarianceLower());
    }

    // Returns UpdateType<M>, a std::expected whose value says whether the
    // policy accepted the measurement and gives the observation's
    // log-likelihood, by which a mixture reweights.
    template <Emrys::Measurement M, typename Policy>
    auto update(StateType & state, M const & m, Policy const & policy) const {
        return m_inner.update(state, m, policy);
    }

    // The same into a result whose storage is reused.
    template <Emrys::Measurement M, typename Policy, typename Result>
    auto update(
        StateType & state,
        M const & m,
        Policy const & policy,
        Result & result) const {
        return m_inner.update(state, m, policy, result);
    }

private:
    Inner m_inner;
    Scalar m_alpha;
};

using Inner =
    Emrys::KalmanRecursion<Emrys::Gaussian<State>, decltype(motion)>;
auto filter =
    Emrys::KalmanFilter{FadingMemory{Inner{motion}, 1.1}, initial};
// on each component
auto bank = Emrys::MixtureFilter{FadingMemory{Inner{motion}, 1.1}, mixture};
```

A recursion written from scratch conditions the state itself: `Emrys::update(state, measurement)` gives the branches, one per measurement-noise component, the policy reduces them to the new state or to nothing, and `update()` returns, in a `std::expected`, a result of its own with `accepted` and the observation's `logLikelihood()`. An update that returns `accepted` false must not have written the state, so that no filter copies a state to undo it. Beneath `update()`, `Emrys::condition(prior, predicted, z)` conditions a prior on one predicted measurement from `Emrys::transform()`, with no noise branches and no policy. The policy arrives as the filter wraps it: `Emrys::reduceToOne<State>(policy, std::move(measured.branches))` runs it on the branches and returns the state it keeps, or nothing. The comment on `Recursion` lists every member a filter may call, and which it calls only for `propagateJoint()`. A mixture filter runs a Gaussian component's update through the branches rather than the recursion when the policy may keep several of them (one that adds to the filter's output, below), so a recursion over Gaussians decides the update under a policy that returns its state, such as `Collapse` or `Select`, or a `Gate` over one, and under `Keep` where the measurement's noise has one component. `tests/user_recursion.h` is this recursion, and the tests run it inside both filters; beside it, `FadingModes` wraps an `ImmRecursion` the same way, inflating each mode's covariance, and runs inside an `ImmFilter`.

## Writing a reduction policy

An update gives one branch per measurement-noise component, and a policy reduces them to what the filter keeps. `reductions::collapse()`, `select()`, `keep()`, and `gate()` over one of them are the library's, and `update(measurement, policy)` takes any type that meets `Emrys::ReductionPolicy` (`Models/Reduction.h`). A policy is called with the branches, as an rvalue, and may move their posteriors out; each has its `logWeight` (its posterior probability among them), `posterior`, `innovation`, `nis()`, and `logLikelihood()`. A policy sees the branches and nothing else: it never sees the prior, so a rule that reads the prior is a recursion's (above). It does one of two things:

- returns the one state it keeps in a `std::optional`, or `std::nullopt` to keep none. What it returns stands for every branch it was given.
- takes the filter's output as a second argument and adds what it keeps by `out.add(logWeight, component)`, where `logWeight` is the log-probability among the branches of those the component stands for: a branch's own `logWeight` for a branch kept as it is, the log of their summed weights for branches merged. Adding nothing keeps none. A `MixtureFilter`'s output also takes the arguments of the component's constructor after the weight, `out.add(logWeight, mean, cov)`, and builds the component in the filter's space.

Keeping none rejects the measurement, and the filter keeps its prior. This one collapses, then keeps the position variance from falling below a floor:

<!-- snippet: tests/pages/extending.cpp floor-policy floor-policy-use -->
```cpp
struct Floor {
    double variance;

    template <typename Branches>
    auto operator()(Branches && branches) const {
        // Collapse always returns one.
        auto const g =
            *Emrys::reductions::collapse()(std::forward<Branches>(branches));
        auto cov = g.covarianceLower();
        for (int i = 0; i < 2; ++i) {
            cov(i, i) = std::max(cov(i, i), variance);
        }
        using Gaussian = std::remove_const_t<decltype(g)>;
        return std::optional{Gaussian{g.space(), g.mean(), cov}};
    }
};

auto const updated = filter.update(Emrys::observe(gps, z), Floor{0.81});
```

A policy of the wrong result fails the constraint at `update()`, which names what the policy returned and what it had to. A `MixtureFilter`'s output holds several components (`Emrys::MixtureReductionPolicy`), so a policy that adds several makes one prior component several, as `reductions::keep()` does. This one keeps the branches of posterior probability at least 1%, moving each in:

<!-- snippet: tests/pages/extending.cpp keep-likely -->
```cpp
auto keepLikely = [](auto && branches, auto & out) {
    for (auto & b : branches) {
        if (b.logWeight >= std::log(0.01)) {
            out.add(b.logWeight, std::move(b.posterior));
        }
    }
};
```

The filter weights each component added by its prior component's weight, the observation's likelihood, and `logWeight`, so branches a policy drops are not credited to the ones it keeps, as with a gate. The output of a `KalmanFilter`, and of a filter that keeps one Gaussian per mode or per point, holds one component, and a policy that adds a second fails an assertion.
