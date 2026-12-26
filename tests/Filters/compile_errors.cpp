// The compile errors that the filters claim (Filters/*.h, and the Rao-Blackwellized update's checks
// in Models/Measurement.h): each case below is a misuse that must fail to compile with the
// static_assert or constraint it names, checked by tests/compile_errors.cmake. Without a case the
// file compiles, which checks what the cases share. The evidence for [coverage]'s negative compile
// tests, for the policies and methods of [filters-and-recursions] and [gaussian-forms], and for
// the filters that take a likelihood and those that refuse one [likelihood-measurements], and for the
// refusals of [consider-states] and [adaptive-noise].

#include <EmrysFilter/EmrysFilter.h>

#include <Eigen/Core>

#include <optional>
#include <random>
#include <type_traits>

namespace
{

struct Position : Emrys::Linear<2>
{};

struct Velocity : Emrys::Linear<2>
{};

struct Cruise
{};

struct Turn
{};

struct Good
{};

struct Bad
{};

struct Maneuver : Emrys::Named<Cruise, Turn>
{};

struct Sensor : Emrys::Named<Good, Bad>
{};

using State = Emrys::Composite<Position, Velocity>;

[[maybe_unused]] std::mt19937 rng{1};

[[maybe_unused]] auto
makeModel()
{
    return Emrys::ConstantVelocity<Position, Velocity>{0.1};
}

using Model = decltype(makeModel());
using Fixed = decltype(Emrys::FixedStepModel{makeModel(), State{}, 1.0});

[[maybe_unused]] Emrys::GaussianParams<State>
makeInitial()
{
    return {State{}, Eigen::Vector4d::Zero(), Eigen::Matrix4d::Identity()};
}

[[maybe_unused]] Emrys::GaussianParams<Emrys::Linear<2>>
makeNoise()
{
    return {Eigen::Vector2d::Zero(), Eigen::Matrix2d::Identity()};
}

[[maybe_unused]] Emrys::GaussianMixtureParams<Emrys::Linear<2>>
makeMixtureNoise()
{
    auto noise = Emrys::GaussianMixtureParams<Emrys::Linear<2>>{Emrys::Linear<2>{}};
    noise.add(0.0, makeNoise());
    return noise;
}

auto const readPosition = []<typename T>(auto const & inSpace, auto const &, auto const & x) {
    return Eigen::Matrix<T, 2, 1>{Emrys::block<Position>(inSpace, x)};
};

[[maybe_unused]] auto
makeFix(auto method, auto noise)
{
    return Emrys::observe(
        method,
        Emrys::measurementModel(
            readPosition,
            Emrys::reads(Emrys::path<Position>),
            Emrys::additiveNoise(std::move(noise))
        ),
        Eigen::Vector2d::Zero()
    );
}

[[maybe_unused]] auto
makeImm()
{
    return Emrys::ImmFilter{
        Emrys::ContinuousTimeMarkovChain<Maneuver>::persistent(0.1),
        Emrys::byMode<Maneuver>(Emrys::when<Cruise>(makeModel()), Emrys::when<Turn>(makeModel())),
        Emrys::HybridParams{
            Emrys::CategoricalParams<Maneuver>::fromWeights(Maneuver{}, Eigen::Vector2d{0.5, 0.5}),
            makeInitial()
        }
    };
}

[[maybe_unused]] auto
makeRbParticle()
{
    return Emrys::RbParticleFilter{makeModel(), Emrys::drawParticleGaussian<Position>(makeInitial(), 10, rng)};
}

// A measurement known only by its likelihood, over the block named by Path.
template <typename Path>
[[maybe_unused]] auto
makeLikelihood()
{
    return Emrys::observe(
        Emrys::measurementModel(
            Emrys::reads(Emrys::path<Path>),
            Emrys::logLikelihood([](auto const & inSpace, auto const & x, auto const &) {
                return -Emrys::block<Path>(inSpace, x).squaredNorm();
            })
        ),
        Eigen::Vector2d::Zero()
    );
}

[[maybe_unused]] auto
makeRbParticlePerPoint()
{
    return Emrys::RbParticleFilter<State, Position, Model, Emrys::PerPointCovariance>{
        makeModel(),
        Emrys::drawParticleGaussian<Position, Emrys::PerPointCovariance>(makeInitial(), 10, rng)
    };
}

[[maybe_unused]] auto
makeRbPointMassPerPoint()
{
    auto const grid = Emrys::regularGrid<Position>(State{}, Eigen::Vector2d::Zero(), Eigen::Vector2d::Ones(), {3, 4});
    using Rest = std::remove_cvref_t<decltype(grid)>::RestSpace;
    return Emrys::RbPointMassFilter{
        Emrys::RandomWalk<Velocity>{0.1},
        Emrys::GridGaussianParams{
            grid,
            Emrys::GaussianParams<Rest>{Rest{}, Eigen::Vector2d::Zero(), Eigen::Matrix2d::Identity()},
            Emrys::PerPointCovariance{}
        }
    };
}

[[maybe_unused]] void
everyCaseSharesThis()
{
    auto kalman = Emrys::KalmanFilter{makeModel(), makeInitial()};
    [[maybe_unused]] auto const kalmanUpdate = kalman.update(makeFix(Emrys::methods::linearized(), makeNoise()));
    auto imm = makeImm();
    [[maybe_unused]] auto const immUpdate = imm.update(makeFix(Emrys::methods::linearized(), makeNoise()));
    auto rb = makeRbParticle();
    [[maybe_unused]] auto const rbUpdate = rb.update(makeFix(Emrys::methods::linearized(), makeNoise()));
    [[maybe_unused]] auto const mixture = makeMixtureNoise();
    auto rbPerPoint = makeRbParticlePerPoint();
    [[maybe_unused]] auto const rbLikelihood = rbPerPoint.update(makeLikelihood<Position>());
    auto grid = makeRbPointMassPerPoint();
    [[maybe_unused]] auto const gridLikelihood = grid.update(makeLikelihood<Position>());
}

// A filter with a fixed-step model propagates by the model's method, so another is an error.

#if defined(KALMAN_FIXED_STEP_METHOD)  // static_assert: KalmanFilter.h: a filter with a fixed-step model propagates by
[[maybe_unused]] constexpr auto size =
    sizeof(Emrys::KalmanFilter<Emrys::Gaussian<State>, Fixed, Emrys::methods::Unscented<>>);
#endif

#if defined(IMM_FIXED_STEP_METHOD)  // static_assert: ImmFilter.h: a filter with fixed-step models propagates each mode
// Each fixed-step mode propagates by its own method, so the filter's is ModelsMethod, and any other
// method named in its type is an error, even the one every mode's model carries.
[[maybe_unused]] constexpr auto size = sizeof(
    Emrys::
        ImmRecursion<Emrys::Gaussian<State>, Emrys::SwitchingModel<Maneuver, double, Fixed>, Emrys::methods::Linearized>
);
#endif

#if defined(MIXTURE_FIXED_STEP_METHOD)  // static_assert: MixtureFilter.h: a filter with a fixed-step model propagates
                                        // by
[[maybe_unused]] constexpr auto size =
    sizeof(Emrys::MixtureFilter<Emrys::Gaussian<State>, Fixed, Emrys::methods::Unscented<>>);
#endif

#if defined(RB_PARTICLE_FIXED_STEP_METHOD)  // static_assert: RbParticleFilter.h: a filter with a fixed-step model
[[maybe_unused]] constexpr auto size = sizeof(Emrys::RbParticleFilter<
                                              State,
                                              Position,
                                              Fixed,
                                              Emrys::SharedCovariance,
                                              Emrys::SharedKernel,
                                              Emrys::methods::Unscented<>>);
#endif

#if defined(RB_POINT_MASS_FIXED_STEP_METHOD)  // static_assert: RbPointMassFilter.h: a filter with a fixed-step model
[[maybe_unused]] constexpr auto size =
    sizeof(Emrys::RbPointMassFilter<
           decltype(Emrys::regularGrid<Position>(State{}, Eigen::Vector2d{}, Eigen::Vector2d{}, {3, 4})),
           Fixed,
           Emrys::PerPointCovariance,
           Emrys::methods::Unscented<>>);
#endif

// Iterated is a measurement update's method, so a filter or a fixed-step model that propagates by it is
// an error at its type, before any propagation.

#if defined(KALMAN_ITERATED_PROPAGATION)  // static_assert: ProcessModel.h: a propagation has no posterior to
                                          // relinearize
[[maybe_unused]] void
kalmanIteratedPropagation()
{
    [[maybe_unused]] auto filter = Emrys::KalmanFilter{makeModel(), makeInitial(), Emrys::methods::iterated()};
}
#endif

#if defined(IMM_ITERATED_PROPAGATION)  // static_assert: ProcessModel.h: a propagation has no posterior to relinearize
[[maybe_unused]] constexpr auto size =
    sizeof(Emrys::ImmRecursion<Emrys::Gaussian<State>, Model, Emrys::methods::Iterated<>>);
#endif

#if defined(MIXTURE_ITERATED_PROPAGATION)  // static_assert: ProcessModel.h: a propagation has no posterior to
[[maybe_unused]] constexpr auto size =
    sizeof(Emrys::MixtureFilter<Emrys::Gaussian<State>, Model, Emrys::methods::Iterated<>>);
#endif

#if defined(RB_PARTICLE_ITERATED_PROPAGATION)  // static_assert: ProcessModel.h: a propagation has no posterior to
[[maybe_unused]] constexpr auto size = sizeof(Emrys::RbParticleFilter<
                                              State,
                                              Position,
                                              Model,
                                              Emrys::SharedCovariance,
                                              Emrys::SharedKernel,
                                              Emrys::methods::Iterated<>>);
#endif

#if defined(RB_POINT_MASS_ITERATED_PROPAGATION)  // static_assert: ProcessModel.h: a propagation has no posterior to
[[maybe_unused]] constexpr auto size =
    sizeof(Emrys::RbPointMassFilter<
           decltype(Emrys::regularGrid<Position>(State{}, Eigen::Vector2d{}, Eigen::Vector2d{}, {3, 4})),
           Model,
           Emrys::PerPointCovariance,
           Emrys::methods::Iterated<>>);
#endif

#if defined(FIXED_STEP_ITERATED_PROPAGATION)  // static_assert: ProcessModel.h: a propagation has no posterior to
[[maybe_unused]] constexpr auto size = sizeof(Emrys::FixedStepModel<State, Model, Emrys::methods::Iterated<>>);
#endif

#if defined(POINT_MASS_PROPAGATE_INPUT)  // static_assert: RbPointMassFilter.h: a point-mass filter over the whole state
[[maybe_unused]] void
pointMassPropagateInput()
{
    using Whole = Emrys::Composite<Position>;
    auto filter = Emrys::PointMassFilter{
        Emrys::regularGrid<Position>(Whole{}, Eigen::Vector2d::Zero(), Eigen::Vector2d::Ones(), {3, 4})
    };
    filter.propagate(1.0, Emrys::sure<Velocity>(Eigen::Vector2d::Zero()));
}
#endif

// A model that writes the whole state moves the sampled block, which takes a regular grid, a covariance per cell, and,
// with no Gaussian part, sure inputs alone [rb-point-mass].

#if defined(RB_POINT_MASS_MOVES_SHARED)  // static_assert: RbPointMassFilter.h: merges the Gaussians that reach each
                                         // cell
[[maybe_unused]] void
rbPointMassMovesShared()
{
    auto const grid = Emrys::regularGrid<Position>(State{}, Eigen::Vector2d::Zero(), Eigen::Vector2d::Ones(), {3, 4});
    using Rest = std::remove_cvref_t<decltype(grid)>::RestSpace;
    [[maybe_unused]] auto filter = Emrys::RbPointMassFilter{
        makeModel(),
        Emrys::GridGaussianParams{
            grid,
            Emrys::GaussianParams<Rest>{Rest{}, Eigen::Vector2d::Zero(), Eigen::Matrix2d::Identity()},
            Emrys::SharedCovariance{}
        }
    };
}
#endif

#if defined(POINT_MASS_MOVES_GIVEN_POINTS)  // static_assert: RbPointMassFilter.h: needs a regular grid, regularGrid()
[[maybe_unused]] void
pointMassMovesGivenPoints()
{
    using Whole = Emrys::Composite<Position>;
    [[maybe_unused]] auto filter = Emrys::PointMassFilter{
        Emrys::RandomWalk<Position>{0.1},
        Emrys::pointGrid<Position>(Whole{}, Eigen::Matrix<double, 2, 3>::Zero())
    };
}
#endif

#if defined(POINT_MASS_UNCERTAIN_INPUT)  // static_assert: RbPointMassFilter.h: has no Gaussian part to carry an
                                         // uncertain input
[[maybe_unused]] void
pointMassUncertainInput()
{
    using Whole = Emrys::Composite<Position>;
    auto const driven = Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x, double dt) {
            return Eigen::Matrix<T, 2, 1>{
                Emrys::block<Position>(inSpace, x) + T(dt) * Emrys::block<Velocity>(inSpace, x)
            };
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::writes(Emrys::path<Position>),
        Emrys::continuousNoise(Emrys::on<Position>(Eigen::Matrix2d::Identity().eval()))
    );
    auto filter = Emrys::PointMassFilter{
        driven,
        Emrys::regularGrid<Position>(Whole{}, Eigen::Vector2d::Zero(), Eigen::Vector2d::Ones(), {3, 4})
    };
    [[maybe_unused]] auto const moved = filter.propagate(
        1.0,
        Emrys::GaussianParams<Velocity>{Velocity{}, Eigen::Vector2d::Zero(), Eigen::Matrix2d::Identity()}
    );
}
#endif

// A particle filter's step that uses the measurement proposes by a method that linearizes once, about
// a measurement with noise of one component [particle-steps]; its step carries an uncertain input in
// the draws of a Composite state, and its auxiliary step takes sure inputs alone [carried-inputs].

#if defined(PARTICLE_AUXILIARY_UNCERTAIN_INPUT)  // static_assert: ParticleFilter.h: auxiliaryStep() of a particle
[[maybe_unused]] void
particleAuxiliaryUncertainInput()
{
    struct Force : Emrys::Linear<2>
    {};

    auto const pushed = Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double dt) {
            auto y = Emrys::zeros<T>(outSpace);
            Emrys::block<Position>(outSpace, y) =
                Emrys::block<Position>(inSpace, x) + T(dt) * Emrys::block<Force>(inSpace, x);
            Emrys::block<Velocity>(outSpace, y) = Emrys::block<Velocity>(inSpace, x);
            return y;
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>, Emrys::path<Force>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>)
    );
    auto const initial = makeInitial();
    auto filter = Emrys::ParticleFilter{
        pushed,
        Emrys::ParticleSet<State>{Emrys::drawSamples(initial.toDensity().value(), 10, rng)}
    };
    auto const fix = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
        Emrys::additiveNoise(makeNoise())
    );
    auto const force = Emrys::GaussianParams<Force>{Eigen::Vector2d::Zero(), Eigen::Matrix2d::Identity()};
    [[maybe_unused]] auto const stepped =
        filter.auxiliaryStep(1.0, Emrys::observe(fix, Eigen::Vector2d::Zero()), rng, force);
}
#endif

#if defined(PARTICLE_PROPAGATE_DERIVATIVE_CARRIED)  // static_assert: ParticleFilter.h: propagate() through a
[[maybe_unused]] void
particlePropagateDerivativeCarried()
{
    struct Force : Emrys::Linear<2>
    {};

    // The model writes the whole state, so that the refusal of the uncertain input is the only error.
    auto const pushed = Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x) {
            auto rate = Emrys::zeros<T>(outSpace);
            Emrys::block<Position>(outSpace, rate) = Emrys::block<Velocity>(inSpace, x);
            Emrys::block<Velocity>(outSpace, rate) = Emrys::block<Force>(inSpace, x);
            return rate;
        },
        Emrys::returnsTimeDerivative(),
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>, Emrys::path<Force>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>)
    );
    auto const initial = makeInitial();
    auto filter = Emrys::ParticleFilter{
        pushed,
        Emrys::ParticleSet<State>{Emrys::drawSamples(initial.toDensity().value(), 10, rng)}
    };
    filter.propagate(1.0, rng, Emrys::GaussianParams<Force>{Eigen::Vector2d::Zero(), Eigen::Matrix2d::Identity()});
}
#endif

// A particle filter draws a sampled input [sampled-inputs] only where it moves each particle by the model's step:
// a model that draws from each particle's state, and step(), which carries an uncertain input with the state,
// refuse one.

#if defined(PARTICLE_PROPAGATE_DERIVATIVE_SAMPLED)  // static_assert: ParticleFilter.h: propagate() through a
[[maybe_unused]] void
particlePropagateDerivativeSampled()
{
    struct Force : Emrys::Linear<2>
    {};

    // The model writes the whole state, so that the refusal of the sampled input is the only error.
    auto const pushed = Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x) {
            auto rate = Emrys::zeros<T>(outSpace);
            Emrys::block<Position>(outSpace, rate) = Emrys::block<Velocity>(inSpace, x);
            Emrys::block<Velocity>(outSpace, rate) = Emrys::block<Force>(inSpace, x);
            return rate;
        },
        Emrys::returnsTimeDerivative(),
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>, Emrys::path<Force>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>)
    );
    auto const initial = makeInitial();
    auto filter = Emrys::ParticleFilter{
        pushed,
        Emrys::ParticleSet<State>{Emrys::drawSamples(initial.toDensity().value(), 10, rng)}
    };
    auto force = Emrys::GaussianMixtureParams<Force>{Force{}};
    force.add(0.0, Eigen::Vector2d::Zero(), Eigen::Matrix2d::Identity());
    filter.propagate(1.0, rng, force.toDensity().value());
}
#endif

#if defined(PARTICLE_STEP_SAMPLED_INPUT)  // static_assert: ProcessModel.h: an input that is not Gaussian, such as a
[[maybe_unused]] void
particleStepSampledInput()
{
    struct Odometry : Emrys::Linear<2>
    {};

    auto const driven = Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double) {
            auto y = Emrys::zeros<T>(outSpace);
            Emrys::block<Position>(outSpace, y) =
                Emrys::block<Position>(inSpace, x) + Emrys::block<Odometry>(inSpace, x);
            return y;
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<Odometry>),
        Emrys::writes(Emrys::path<Position>)
    );
    auto const fix = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
        Emrys::additiveNoise(makeNoise())
    );
    auto filter =
        Emrys::ParticleFilter{driven, Emrys::ParticleSet<Position>{Position{}, Eigen::Matrix<double, 2, 3>::Zero()}};
    auto odometry = Emrys::GaussianMixtureParams<Odometry>{Odometry{}};
    odometry.add(0.0, Eigen::Vector2d::Zero(), Eigen::Matrix2d::Identity());
    [[maybe_unused]] auto const stepped =
        filter.step(1.0, Emrys::observe(fix, Eigen::Vector2d::Zero()), rng, odometry.toDensity().value());
}
#endif

#if defined(PARTICLE_STEP_NO_COMPOSITE)  // static_assert: ParticleFilter.h: step() of a particle filter carries
[[maybe_unused]] void
particleStepNoComposite()
{
    struct Odometry : Emrys::Linear<2>
    {};

    auto const driven = Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double) {
            auto y = Emrys::zeros<T>(outSpace);
            Emrys::block<Position>(outSpace, y) =
                Emrys::block<Position>(inSpace, x) + Emrys::block<Odometry>(inSpace, x);
            return y;
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<Odometry>),
        Emrys::writes(Emrys::path<Position>)
    );
    auto const fix = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
        Emrys::additiveNoise(makeNoise())
    );
    auto filter =
        Emrys::ParticleFilter{driven, Emrys::ParticleSet<Position>{Position{}, Eigen::Matrix<double, 2, 3>::Zero()}};
    [[maybe_unused]] auto const stepped = filter.step(
        1.0,
        Emrys::observe(fix, Eigen::Vector2d::Zero()),
        rng,
        Emrys::GaussianParams<Odometry>{Eigen::Vector2d::Zero(), Eigen::Matrix2d::Identity()}
    );
}
#endif

#if defined(PARTICLE_STEP_ITERATED)  // static_assert: ParticleFilter.h: by a measurement's method that linearizes once
[[maybe_unused]] void
particleStepIterated()
{
    auto const initial = makeInitial();
    auto filter = Emrys::ParticleFilter{
        makeModel(),
        Emrys::ParticleSet<State>{Emrys::drawSamples(initial.toDensity().value(), 10, rng)}
    };
    auto const fix = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
        Emrys::additiveNoise(makeNoise())
    );
    [[maybe_unused]] auto const stepped =
        filter.step(1.0, Emrys::observe(Emrys::methods::iterated(), fix, Eigen::Vector2d::Zero()), rng);
}
#endif

#if defined(PARTICLE_STEP_MIXTURE_NOISE)  // static_assert: ParticleFilter.h: by a measurement with noise of one
                                          // component
[[maybe_unused]] void
particleStepMixtureNoise()
{
    auto const initial = makeInitial();
    auto filter = Emrys::ParticleFilter{
        makeModel(),
        Emrys::ParticleSet<State>{Emrys::drawSamples(initial.toDensity().value(), 10, rng)}
    };
    auto const fix = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
        Emrys::additiveNoise(makeMixtureNoise())
    );
    [[maybe_unused]] auto const stepped = filter.step(1.0, Emrys::observe(fix, Eigen::Vector2d::Zero()), rng);
}
#endif

// The Rao-Blackwellized particle filter's step proposes by the update of a particle's propagation, so
// by a measurement with noise of one component; its auxiliary step looks ahead by that update, so it
// takes no measurement known by its likelihood alone; and neither the auxiliary step nor the
// Metropolis move takes hybrid particles [particle-steps].

#if defined(RB_STEP_MIXTURE_NOISE)  // static_assert: RbForms.h: a Rao-Blackwellized particle filter's step()
                                    // proposes by a measurement with noise of one component
[[maybe_unused]] void
rbStepMixtureNoise()
{
    auto filter = makeRbParticlePerPoint();
    [[maybe_unused]] auto const stepped =
        filter.step(1.0, makeFix(Emrys::methods::linearized(), makeMixtureNoise()), rng);
}
#endif

#if defined(RB_AUXILIARY_LIKELIHOOD)  // static_assert: RbParticleFilter.h: an auxiliary step looks ahead by a Kalman
                                      // update
[[maybe_unused]] void
rbAuxiliaryLikelihood()
{
    auto filter = makeRbParticle();
    [[maybe_unused]] auto const stepped = filter.auxiliaryStep(1.0, makeLikelihood<Position>(), rng);
}
#endif

// Over a static block, whose process model leaves the sampled block as it is, a step has no value to propose; and
// only a static block holds a kernel per particle (decisions.md [resampler-shape]).

#if defined(RB_STATIC_BLOCK_STEP)  // static_assert: RbParticleFilter.h: a static block keeps each particle's value
[[maybe_unused]] void
rbStaticBlockStep()
{
    auto filter = Emrys::RbParticleFilter{
        Emrys::RandomWalk<Velocity>{0.1},
        Emrys::drawParticleGaussian<Position>(makeInitial(), 10, rng)
    };
    [[maybe_unused]] auto const stepped = filter.step(1.0, makeLikelihood<Position>(), rng);
}
#endif

#if defined(RB_KERNELS_WITHOUT_STATIC_BLOCK)  // static_assert: RbParticleFilter.h: kernels per particle need a static
[[maybe_unused]] constexpr auto size =
    sizeof(Emrys::RbParticleFilter<State, Position, Model, Emrys::SharedCovariance, Emrys::DiagonalKernels>);
#endif

// Hybrid particles under a switching model whose modes move alike.
[[maybe_unused]] auto
makeRbHybrid()
{
    using Rest = typename Emrys::ParticleGaussianParams<State, Position>::RestSpace;
    return Emrys::RbParticleFilter{
        Emrys::ContinuousTimeMarkovChain<Maneuver>::persistent(0.1),
        Emrys::byMode<Maneuver>(Emrys::when<Cruise>(makeModel()), Emrys::when<Turn>(makeModel())),
        Emrys::particleGaussian<Position>(
            State{},
            Emrys::ParticleSet<Position>{Eigen::Matrix<double, 2, 3>::Zero()},
            Emrys::HybridGaussianParams<Rest, Maneuver>{
                Emrys::CategoricalParams<Maneuver>::fromWeights(Maneuver{}, Eigen::Vector2d{0.5, 0.5}),
                Emrys::GaussianParams<Rest>{Rest{}, Eigen::Vector2d::Zero(), Eigen::Matrix2d::Identity()}
            }
        )
    };
}

#if defined(RB_AUXILIARY_HYBRID)  // static_assert: RbParticleFilter.h: an auxiliary step of hybrid particles is not
                                  // supported
[[maybe_unused]] void
rbAuxiliaryHybrid()
{
    auto filter = makeRbHybrid();
    [[maybe_unused]] auto const stepped =
        filter.auxiliaryStep(1.0, makeFix(Emrys::methods::linearized(), makeNoise()), rng);
}
#endif

#if defined(RB_STEP_SWITCHING_CARRIED)  // static_assert: RbParticleFilter.h: step() under a switching model takes
[[maybe_unused]] void
rbStepSwitchingCarried()
{
    struct Force : Emrys::Linear<2>
    {};

    auto filter = makeRbHybrid();
    [[maybe_unused]] auto const stepped = filter.step(
        1.0,
        makeFix(Emrys::methods::linearized(), makeNoise()),
        rng,
        Emrys::GaussianParams<Force>{Eigen::Vector2d::Zero(), Eigen::Matrix2d::Identity()}
    );
}
#endif

#if defined(RB_AUXILIARY_UNCERTAIN_INPUT)  // static_assert: RbParticleFilter.h: auxiliaryStep() of a
                                           // Rao-Blackwellized particle filter
[[maybe_unused]] void
rbAuxiliaryUncertainInput()
{
    struct Force : Emrys::Linear<2>
    {};

    auto filter = makeRbParticle();
    [[maybe_unused]] auto const stepped = filter.auxiliaryStep(
        1.0,
        makeFix(Emrys::methods::linearized(), makeNoise()),
        rng,
        Emrys::GaussianParams<Force>{Eigen::Vector2d::Zero(), Eigen::Matrix2d::Identity()}
    );
}
#endif

#if defined(RB_METROPOLIS_HYBRID)  // static_assert: RbParticleFilter.h: a Metropolis move of hybrid particles is not
                                   // supported
[[maybe_unused]] void
rbMetropolisHybrid()
{
    auto filter = makeRbHybrid();
    [[maybe_unused]] auto const moves = filter.metropolisMove(makeFix(Emrys::methods::linearized(), makeNoise()), rng);
}
#endif

#if defined(HIDDEN_MARKOV_OTHER_CHAIN)  // static_assert: HiddenMarkovFilter.h: the chain must be on the filter's
[[maybe_unused]] constexpr auto size = sizeof(Emrys::HiddenMarkovFilter<Maneuver, Emrys::MarkovChain<Sensor>>);
#endif

// Policies that do not reduce the branches as the filter keeps them.

#if defined(KALMAN_KEEPS_BRANCHES)  // constraint: KalmanFilter.h: ReductionPolicy
[[maybe_unused]] void
kalmanKeeps()
{
    auto filter = Emrys::KalmanFilter{makeModel(), makeInitial()};
    [[maybe_unused]] auto const updated =
        filter.update(makeFix(Emrys::methods::linearized(), makeMixtureNoise()), Emrys::reductions::keep());
}
#endif

#if defined(MIXTURE_POLICY_RETURNS_OTHER)  // constraint: MixtureFilter.h: MixtureReductionPolicy
[[maybe_unused]] void
mixturePolicyReturnsOther()
{
    auto mixture = Emrys::GaussianMixtureParams<State>{State{}};
    mixture.add(0.0, makeInitial());
    auto filter = Emrys::GaussianMixtureFilter{makeModel(), std::move(mixture)};
    [[maybe_unused]] auto const updated =
        filter.update(makeFix(Emrys::methods::linearized(), makeMixtureNoise()), [](auto const & branches) {
            return branches[0].posterior.mean();
        });
}
#endif

#if defined(SQUARE_ROOT_USER_POLICY)  // static_assert: KalmanFilter.h: or U-D form has one branch
[[maybe_unused]] void
squareRootUserPolicy()
{
    auto filter = Emrys::SqrtKalmanFilter{
        makeModel(),
        Emrys::SqrtGaussianParams<State>{State{}, Eigen::Vector4d::Zero(), Eigen::Matrix4d::Identity()}
    };
    auto const rejectAll = [](auto const &) {
        return std::optional<Emrys::GaussianParams<State>>{};
    };
    [[maybe_unused]] auto const updated = filter.update(makeFix(Emrys::methods::linearized(), makeNoise()), rejectAll);
}
#endif

#if defined(IMM_KEEPS_BRANCHES)  // static_assert: ImmFilter.h: an IMM filter keeps one component per mode, so its
[[maybe_unused]] void
immKeeps()
{
    auto filter = makeImm();
    [[maybe_unused]] auto const updated =
        filter.update(makeFix(Emrys::methods::linearized(), makeMixtureNoise()), Emrys::reductions::keep());
}
#endif

#if defined(RB_PARTICLE_SHARED_POLICY)  // static_assert: RbParticleFilter.h: a SharedCovariance filter takes no
[[maybe_unused]] void
rbParticleSharedPolicy()
{
    auto filter = makeRbParticle();
    [[maybe_unused]] auto const updated =
        filter.update(makeFix(Emrys::methods::linearized(), makeNoise()), Emrys::reductions::gate(0.99));
}
#endif

#if defined(RB_POINT_MASS_SHARED_POLICY)  // static_assert: RbPointMassFilter.h: a SharedCovariance filter takes no
[[maybe_unused]] void
rbPointMassSharedPolicy()
{
    auto const grid = Emrys::regularGrid<Position>(State{}, Eigen::Vector2d::Zero(), Eigen::Vector2d::Ones(), {3, 4});
    using Rest = Emrys::RestSpaceOf<State, Position>;
    auto filter = Emrys::RbPointMassFilter{
        Emrys::RandomWalk<Velocity>{0.1},
        Emrys::GridGaussianParams{
            grid,
            Emrys::GaussianParams<Rest>{Rest{}, Eigen::Vector2d::Zero(), Eigen::Matrix2d::Identity()}
        }
    };
    [[maybe_unused]] auto const updated =
        filter.update(makeFix(Emrys::methods::linearized(), makeNoise()), Emrys::reductions::gate(0.99));
}
#endif

#if defined(RB_KEEPS_BRANCHES)  // static_assert: RbUpdate.h: a Rao-Blackwellized filter keeps one Gaussian per point
[[maybe_unused]] void
rbKeeps()
{
    auto filter = Emrys::RbParticleFilter<State, Position, Model, Emrys::PerPointCovariance>{
        makeModel(),
        Emrys::drawParticleGaussian<Position, Emrys::PerPointCovariance>(makeInitial(), 10, rng)
    };
    [[maybe_unused]] auto const updated =
        filter.update(makeFix(Emrys::methods::linearized(), makeMixtureNoise()), Emrys::reductions::keep());
}
#endif

#if defined(MIXTURE_OF_IMMS_IN_PARALLEL)  // static_assert: MixtureFilter.h: a recursion with scratch, such as the
// A policy of the user's own, since libc++ has no std::execution::par.
struct InOrder
{
    template <typename F>
    void
    forEachIndex(Eigen::Index count, F const & f) const
    {
        for (Eigen::Index i = 0; i < count; ++i)
        {
            f(i);
        }
    }
};

[[maybe_unused]] void
mixtureOfImmsInParallel()
{
    auto bank = Emrys::MixtureFilter{
        Emrys::ContinuousTimeMarkovChain<Maneuver>::persistent(0.1),
        Emrys::byMode<Maneuver>(Emrys::when<Cruise>(makeModel()), Emrys::when<Turn>(makeModel())),
        Emrys::MixtureParams<Emrys::Hybrid<Emrys::Gaussian<State>, Maneuver>>{}
    };
    bank.propagate(InOrder{}, 1.0);
}
#endif

#if defined(REUSED_UPDATE_OTHER_INNOVATION)  // static_assert: MeasurementReads.h: the update reused must be over the
                                             // state and
[[maybe_unused]] void
reusedUpdateOtherInnovation()
{
    auto filter = Emrys::KalmanFilter{makeModel(), makeInitial()};
    auto result = Emrys::ReusableFilterUpdate<State, Emrys::Linear<3>>{};
    [[maybe_unused]] auto const updated =
        filter.update(makeFix(Emrys::methods::linearized(), makeMixtureNoise()), Emrys::reductions::collapse(), result);
}
#endif

// The Rao-Blackwellized update, given the sampled block.

#if defined(RB_SHARED_MIXTURE_NOISE)  // static_assert: RbUpdate.h: a shared covariance needs additive Gaussian noise
[[maybe_unused]] void
rbSharedMixtureNoise()
{
    auto filter = makeRbParticle();
    [[maybe_unused]] auto const updated = filter.update(makeFix(Emrys::methods::linearized(), makeMixtureNoise()));
}
#endif

#if defined(RB_UPDATE_WITHOUT_METHOD)  // static_assert: RbUpdate.h: a Kalman update pushes the prior through the model
[[maybe_unused]] void
rbWithoutMethod()
{
    auto filter = makeRbParticle();
    [[maybe_unused]] auto const updated = filter.update(
        Emrys::observe(
            Emrys::measurementModel(
                readPosition,
                Emrys::reads(Emrys::path<Position>),
                Emrys::additiveNoise(makeNoise())
            ),
            Eigen::Vector2d::Zero()
        )
    );
}
#endif

#if defined(RB_ITERATED_UPDATE)  // static_assert: RbUpdate.h: an update given a block does not support Iterated yet
[[maybe_unused]] void
rbIterated()
{
    auto filter = makeRbParticle();
    [[maybe_unused]] auto const updated = filter.update(makeFix(Emrys::methods::iterated(), makeNoise()));
}
#endif

#if defined(IMM_NOISE_AXIS_MISSING)  // static_assert: ImmFilter.h: the measurement's noise is by a mode axis
[[maybe_unused]] void
immNoiseAxisMissing()
{
    auto filter = makeImm();
    auto const fix = Emrys::observe(
        Emrys::methods::linearized(),
        Emrys::measurementModel(
            readPosition,
            Emrys::reads(Emrys::path<Position>),
            Emrys::additiveNoise(Emrys::byMode<Sensor>(Emrys::when<Good>(makeNoise()), Emrys::when<Bad>(makeNoise())))
        ),
        Eigen::Vector2d::Zero()
    );
    [[maybe_unused]] auto const updated = filter.update(fix);
}
#endif

#if defined(IMM_BY_MODE_RESULT_TYPES)  // static_assert: ImmFilter.h: the alternatives of a measurement by mode axis
[[maybe_unused]] void
immByModeResultTypes()
{
    auto filter = makeImm();
    [[maybe_unused]] auto const updated = filter.update(
        Emrys::byMode<Maneuver>(
            Emrys::when<Cruise>(makeFix(Emrys::methods::linearized(), makeNoise())),
            Emrys::when<Turn>(makeFix(Emrys::methods::linearized(), makeMixtureNoise()))
        )
    );
}
#endif

#if defined(IMM_BY_MODE_AXIS_MISSING)  // static_assert: ImmFilter.h: a measurement by mode axis, byMode<Axis>(),
                                       // chooses
[[maybe_unused]] void
immByModeAxisMissing()
{
    // The filter's mode space is Maneuver alone.
    auto filter = makeImm();
    [[maybe_unused]] auto const updated = filter.update(
        Emrys::byMode<Sensor>(
            Emrys::when<Good>(makeFix(Emrys::methods::linearized(), makeNoise())),
            Emrys::when<Bad>(makeFix(Emrys::methods::linearized(), makeNoise()))
        )
    );
}
#endif

#if defined(IMM_BY_MODE_NOISE_SAME_AXIS)  // static_assert: ImmFilter.h: a measurement chosen by a mode axis has noise
[[maybe_unused]] void
immByModeNoiseSameAxis()
{
    auto filter = makeImm();
    auto const byManeuver = [] {
        return Emrys::observe(
            Emrys::methods::linearized(),
            Emrys::measurementModel(
                readPosition,
                Emrys::reads(Emrys::path<Position>),
                Emrys::additiveNoise(
                    Emrys::byMode<Maneuver>(Emrys::when<Cruise>(makeNoise()), Emrys::when<Turn>(makeNoise()))
                )
            ),
            Eigen::Vector2d::Zero()
        );
    };
    [[maybe_unused]] auto const updated =
        filter.update(Emrys::byMode<Maneuver>(Emrys::when<Cruise>(byManeuver()), Emrys::when<Turn>(byManeuver())));
}
#endif

#if defined(IMM_BY_MODE_SAME_AXIS_TWICE)  // static_assert: ImmFilter.h: a measurement chosen by a mode axis chooses
                                          // again
[[maybe_unused]] void
immByModeSameAxisTwice()
{
    auto filter = makeImm();
    auto const fix = makeFix(Emrys::methods::linearized(), makeNoise());
    [[maybe_unused]] auto const updated = filter.update(
        Emrys::byMode<Maneuver>(
            Emrys::when<Cruise>(Emrys::byMode<Maneuver>(Emrys::when<Cruise>(fix), Emrys::when<Turn>(fix))),
            Emrys::when<Turn>(fix)
        )
    );
}
#endif

#if defined(IMM_BY_MODE_WEIGHTED)  // static_assert: ImmFilter.h: a measurement per value of a mode axis takes no
                                   // weight
[[maybe_unused]] void
immByModeWeighted()
{
    auto filter = makeImm();
    auto const fix = makeFix(Emrys::methods::linearized(), makeNoise());
    [[maybe_unused]] auto const updated = filter.update(
        Emrys::byMode<Maneuver>(Emrys::when<Cruise>(fix).weight(0.9), Emrys::when<Turn>(fix).weight(0.1))
    );
}
#endif

#if defined(RB_PARTICLE_BY_MODE_UNSWITCHED)  // static_assert: RbParticleFilter.h: a measurement per value of a mode
                                             // axis
[[maybe_unused]] void
rbParticleByModeUnswitched()
{
    auto filter = makeRbParticlePerPoint();
    auto const fix = makeFix(Emrys::methods::linearized(), makeNoise());
    [[maybe_unused]] auto const updated =
        filter.update(Emrys::byMode<Maneuver>(Emrys::when<Cruise>(fix), Emrys::when<Turn>(fix)));
}
#endif

#if defined(RB_POINT_MASS_BY_MODE_UNSWITCHED)  // static_assert: RbPointMassFilter.h: a measurement per value of a mode
[[maybe_unused]] void
rbPointMassByModeUnswitched()
{
    auto filter = makeRbPointMassPerPoint();
    auto const fix = makeFix(Emrys::methods::linearized(), makeNoise());
    [[maybe_unused]] auto const updated =
        filter.update(Emrys::byMode<Maneuver>(Emrys::when<Cruise>(fix), Emrys::when<Turn>(fix)));
}
#endif

#if defined(RB_PER_POINT_ITERATED_UPDATE)  // static_assert: Measurement.h: a block does not support Iterated yet
[[maybe_unused]] void
rbPerPointIterated()
{
    auto filter = Emrys::RbParticleFilter<State, Position, Model, Emrys::PerPointCovariance>{
        makeModel(),
        Emrys::drawParticleGaussian<Position, Emrys::PerPointCovariance>(makeInitial(), 10, rng)
    };
    [[maybe_unused]] auto const updated = filter.update(makeFix(Emrys::methods::iterated(), makeNoise()));
}
#endif

// Points that hold square-root or U-D factors take what the filters of those forms take, given each point's block; and
// the state's distributions are those the model and the grid ask for (decisions.md [gaussian-forms],
// [rao-blackwellized-core]).

[[maybe_unused]] auto
makeRbRoots()
{
    return Emrys::RbParticleFilter{
        makeModel(),
        Emrys::drawParticleGaussian<Position, Emrys::PerPointCovariance>(
            Emrys::SqrtGaussianParams<State>{State{}, Eigen::Vector4d::Zero(), Eigen::Matrix4d::Identity()},
            10,
            rng
        )
    };
}

#if defined(RB_ROOTS_ITERATED_UPDATE)  // static_assert: FormSteps.h: an update given a block does not support Iterated
[[maybe_unused]] void
rbRootsIterated()
{
    auto filter = makeRbRoots();
    [[maybe_unused]] auto const updated = filter.update(makeFix(Emrys::methods::iterated(), makeNoise()));
}
#endif

#if defined(RB_ROOTS_CONSIDER_GIVEN_BLOCK)  // static_assert: FormSteps.h: consider() names blocks of the rest
[[maybe_unused]] void
rbRootsConsiderGivenBlock()
{
    auto filter = makeRbRoots();
    [[maybe_unused]] auto const updated = filter.update(
        Emrys::observe(
            Emrys::methods::linearized(),
            Emrys::measurementModel(
                readPosition,
                Emrys::reads(Emrys::path<Position>),
                Emrys::additiveNoise(makeNoise())
            ),
            Eigen::Vector2d::Zero(),
            Emrys::consider(Emrys::path<Position>)
        )
    );
}
#endif

#if defined(RB_ROOTS_USER_POLICY)  // static_assert: RbUpdate.h: a point in the square-root or U-D form has one branch
[[maybe_unused]] void
rbRootsUserPolicy()
{
    auto filter = makeRbRoots();
    using Conditional = typename decltype(filter)::ConditionalType;
    auto const rejectAll = [](auto const &) {
        return std::optional<Conditional>{};
    };
    [[maybe_unused]] auto const updated = filter.update(makeFix(Emrys::methods::linearized(), makeNoise()), rejectAll);
}
#endif

#if defined(RB_PARTICLE_COMPONENT_OF_MODEL)  // static_assert: RbParticleFilter.h: a switching model takes a state whose
                                             // particles
using Rest = typename Emrys::ParticleGaussianParams<State, Position>::RestSpace;
[[maybe_unused]] constexpr auto size = sizeof(Emrys::RbParticleFilter<
                                              State,
                                              Position,
                                              Model,
                                              Emrys::PerPointCovariance,
                                              Emrys::SharedKernel,
                                              Emrys::methods::Linearized,
                                              double,
                                              Emrys::DefaultAllocator,
                                              Emrys::upkeep::None,
                                              Emrys::HybridGaussian<Rest, Maneuver>>);
#endif

#if defined(RB_POINT_MASS_COMPONENT_OF_MODEL)  // static_assert: RbPointMassFilter.h: a switching model takes a state
                                               // whose cells
using Cells = Emrys::PointGrid<State, Position, Emrys::Finite<4>>;
[[maybe_unused]] constexpr auto size = sizeof(Emrys::RbPointMassFilter<
                                              Cells,
                                              Emrys::RandomWalk<Velocity>,
                                              Emrys::PerPointCovariance,
                                              Emrys::methods::Linearized,
                                              Emrys::upkeep::None,
                                              Emrys::HybridGaussian<typename Cells::RestSpace, Maneuver>>);
#endif

#if defined(POINT_MASS_ROOTS)  // static_assert: RbPointMassFilter.h: a grid over the whole state leaves nothing
using Whole = Emrys::Composite<Position>;
using Cells = Emrys::PointGrid<Whole, Position, Emrys::Finite<4>>;
[[maybe_unused]] constexpr auto size = sizeof(Emrys::RbPointMassFilter<
                                              Cells,
                                              Emrys::NoProcessModel,
                                              Emrys::PerPointCovariance,
                                              Emrys::methods::Linearized,
                                              Emrys::upkeep::None,
                                              Emrys::SqrtGaussian<typename Cells::RestSpace>>);
#endif

// A measurement known only by its likelihood, which a Kalman update can't take, nor a policy, and
// which a Rao-Blackwellized filter takes only over its sampled block.

#if defined(KALMAN_TAKES_NO_LIKELIHOOD)  // static_assert: Measurement.h: a Kalman update needs the model's function
[[maybe_unused]] void
kalmanTakesNoLikelihood()
{
    auto filter = Emrys::KalmanFilter{makeModel(), makeInitial()};
    [[maybe_unused]] auto const updated = filter.update(
        Emrys::observe(
            Emrys::methods::linearized(),
            Emrys::measurementModel(
                Emrys::reads(Emrys::path<Position>),
                Emrys::logLikelihood([](auto const & inSpace, auto const & x, auto const &) {
                    return -Emrys::block<Position>(inSpace, x).squaredNorm();
                })
            ),
            Eigen::Vector2d::Zero()
        )
    );
}
#endif

#if defined(RB_LIKELIHOOD_READS_THE_REST)  // static_assert: RbUpdate.h: logLikelihood() may read only the sampled
[[maybe_unused]] void
rbLikelihoodReadsTheRest()
{
    auto filter = makeRbParticle();
    [[maybe_unused]] auto const updated = filter.update(makeLikelihood<Velocity>());
}
#endif

#if defined(RB_PARTICLE_LIKELIHOOD_POLICY)  // static_assert: RbParticleFilter.h: has no branches to reduce, so it
[[maybe_unused]] void
rbParticleLikelihoodPolicy()
{
    auto filter = makeRbParticlePerPoint();
    [[maybe_unused]] auto const updated = filter.update(makeLikelihood<Position>(), Emrys::reductions::collapse());
}
#endif

#if defined(RB_POINT_MASS_LIKELIHOOD_POLICY)  // static_assert: RbPointMassFilter.h: has no branches to reduce, so it
[[maybe_unused]] void
rbPointMassLikelihoodPolicy()
{
    auto filter = makeRbPointMassPerPoint();
    [[maybe_unused]] auto const updated = filter.update(makeLikelihood<Position>(), Emrys::reductions::collapse());
}
#endif

// A fixed-step filter takes no step, and a square-root IMM takes no gate.

#if defined(FIXED_STEP_GIVEN_A_STEP)  // static_assert: Time.h: a fixed-step filter takes its own step
[[maybe_unused]] void
fixedStepGivenAStep()
{
    auto filter = Emrys::KalmanFilter{Emrys::FixedStepModel{makeModel(), State{}, 1.0}, makeInitial()};
    filter.propagate(1.0);
}
#endif

#if defined(SQRT_IMM_GATES)  // static_assert: ImmFilter.h: a square-root form has one branch and takes the Collapse
[[maybe_unused]] void
sqrtImmGates()
{
    auto filter = Emrys::ImmFilter{
        Emrys::ContinuousTimeMarkovChain<Maneuver>::persistent(0.1),
        Emrys::byMode<Maneuver>(Emrys::when<Cruise>(makeModel()), Emrys::when<Turn>(makeModel())),
        Emrys::HybridParams{
            Emrys::CategoricalParams<Maneuver>::fromWeights(Maneuver{}, Eigen::Vector2d{0.5, 0.5}),
            Emrys::SqrtGaussianParams<State>{State{}, Eigen::Vector4d::Zero(), Eigen::Matrix4d::Identity()}
        }
    };
    [[maybe_unused]] auto const updated =
        filter.update(makeFix(Emrys::methods::linearized(), makeNoise()), Emrys::reductions::gate(0.99));
}
#endif

#if defined(OBSERVE_OF_TEMPORARY_TABLE)  // deleted: Emission.h: observe(Eigen::Index observed) const &&
[[maybe_unused]] auto const observation =
    Emrys::EmissionTable<Maneuver, Sensor>::create(Eigen::Matrix2d::Identity()).value().observe(0);
#endif

// The consider update's refusals [consider-states].

#if defined(RB_CONSIDER_GIVEN_BLOCK)  // static_assert: RbUpdate.h: consider() names blocks of the rest
[[maybe_unused]] void
rbConsiderGivenBlock()
{
    auto filter = makeRbParticle();
    [[maybe_unused]] auto const updated = filter.update(
        Emrys::observe(
            Emrys::methods::linearized(),
            Emrys::measurementModel(
                readPosition,
                Emrys::reads(Emrys::path<Position>),
                Emrys::additiveNoise(makeNoise())
            ),
            Eigen::Vector2d::Zero(),
            Emrys::consider(Emrys::path<Position>)
        )
    );
}
#endif

#if defined(POINT_MASS_CONSIDER)  // static_assert: RbPointMassFilter.h: a PointMassFilter has no Gaussian part
[[maybe_unused]] void
pointMassConsider()
{
    using Whole = Emrys::Composite<Position>;
    auto filter = Emrys::PointMassFilter{
        Emrys::regularGrid<Position>(Whole{}, Eigen::Vector2d::Zero(), Eigen::Vector2d::Ones(), {3, 4})
    };
    [[maybe_unused]] auto const updated = filter.update(
        Emrys::observe(
            Emrys::methods::linearized(),
            Emrys::measurementModel(
                readPosition,
                Emrys::reads(Emrys::path<Position>),
                Emrys::additiveNoise(makeNoise())
            ),
            Eigen::Vector2d::Zero(),
            Emrys::consider(Emrys::path<Position>)
        )
    );
}
#endif

#if defined(RB_LIKELIHOOD_CONSIDER)  // static_assert: RbUpdate.h: consider() is a Kalman update's
[[maybe_unused]] void
rbLikelihoodConsider()
{
    auto filter = makeRbParticle();
    [[maybe_unused]] auto const updated = filter.update(
        Emrys::observe(
            Emrys::measurementModel(
                Emrys::reads(Emrys::path<Position>),
                Emrys::logLikelihood([](auto const & inSpace, auto const & x, auto const &) {
                    return -Emrys::block<Position>(inSpace, x).squaredNorm();
                })
            ),
            Eigen::Vector2d::Zero(),
            Emrys::consider(Emrys::path<Velocity>)
        )
    );
}
#endif


// A filter whose fixed-step model type is named by hand without the caches its form reads: a
// filter deduced from fixedStep() or from a FixedStepModel keeps them [fixed-step-models].
#if defined(KALMAN_FIXED_STEP_WITHOUT_TRANSITION)  // static_assert: ProcessModel.h: a filter's fixed-step model keeps
[[maybe_unused]] void
kalmanFixedStepWithoutTransition()
{
    using Noise = Emrys::FixedStepModel<State, Model, Emrys::methods::Linearized, double, Emrys::StepCaches::Noise>;
    auto filter = Emrys::KalmanFilter<Emrys::Gaussian<State>, Noise>{Noise{makeModel(), State{}, 1.0}, makeInitial()};
    filter.propagate();
}
#endif

#if defined(SQRT_FIXED_STEP_WITHOUT_ROOT)  // static_assert: FormSteps.h: a square-root filter's fixed-step model
[[maybe_unused]] void
sqrtFixedStepWithoutRoot()
{
    auto filter = Emrys::SqrtKalmanFilter<State, Fixed>{
        Fixed{makeModel(), State{}, 1.0},
        Emrys::SqrtGaussianParams<State>{State{}, Eigen::Vector4d::Zero(), Eigen::Matrix4d::Identity()}
    };
    [[maybe_unused]] auto const propagated = filter.propagate();
}
#endif

#if defined(UD_FIXED_STEP_WITHOUT_ROOT)  // static_assert: UdSteps.h: a U-D filter's fixed-step model keeps the root
[[maybe_unused]] void
udFixedStepWithoutRoot()
{
    auto filter =
        Emrys::UdKalmanFilter<State, Fixed>{Fixed{makeModel(), State{}, 1.0}, Emrys::UdGaussianParams<State>{State{}}};
    [[maybe_unused]] auto const propagated = filter.propagate();
}
#endif

#if defined(SQRT_INFO_FIXED_STEP_WITHOUT_INVERSE)  // static_assert: FormSteps.h: a square-root information filter's
[[maybe_unused]] void
sqrtInfoFixedStepWithoutInverse()
{
    using Root = Emrys::FixedStepModel<State, Model, Emrys::methods::Linearized, double, Emrys::StepCaches::NoiseRoot>;
    auto filter =
        Emrys::SqrtInfoFilter<State, Root>{Root{makeModel(), State{}, 1.0}, Emrys::toSqrtInfo(makeInitial()).value()};
    [[maybe_unused]] auto const propagated = filter.propagate();
}
#endif

#if defined(PARTICLE_FIXED_STEP_WITHOUT_ROOT)  // static_assert: ParticleFilter.h: a particle filter's fixed-step model
[[maybe_unused]] void
particleFixedStepWithoutRoot()
{
    auto filter = Emrys::ParticleFilter<State, Fixed>{
        Fixed{makeModel(), State{}, 1.0},
        Emrys::ParticleSet<State>{State{}, Eigen::Matrix<double, 4, 3>::Zero()}
    };
    filter.propagate(rng);
}
#endif

#if defined(STEP_CARRIES_INTO_NO_COMPOSITE)  // static_assert: KalmanFilter.h: step() carries an uncertain input with
struct Odometry : Emrys::Linear<2>
{};

[[maybe_unused]] void
stepCarriesIntoNoComposite()
{
    auto const driven = Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double) {
            auto y = Emrys::zeros<T>(outSpace);
            Emrys::block<Position>(outSpace, y) =
                Emrys::block<Position>(inSpace, x) + Emrys::block<Odometry>(inSpace, x);
            return y;
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<Odometry>),
        Emrys::writes(Emrys::path<Position>)
    );
    auto const fix = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
        Emrys::additiveNoise(Eigen::Matrix2d::Identity())
    );
    auto filter = Emrys::KalmanFilter{
        driven,
        Emrys::GaussianParams<Position>{Eigen::Vector2d::Zero(), Eigen::Matrix2d::Identity()}
    };
    [[maybe_unused]] auto const stepped = filter.step(
        1.0,
        Emrys::observe(fix, Eigen::Vector2d::Zero()),
        Emrys::GaussianParams<Odometry>{Eigen::Vector2d::Zero(), Eigen::Matrix2d::Identity()}
    );
}
#endif

#if defined(MIXTURE_ADAPTED_NOISE)  // static_assert: MeasurementModel.h: is updated with one filter state, which a
[[maybe_unused]] void
mixtureAdaptedNoise()
{
    auto mixture = Emrys::GaussianMixtureParams<State>{State{}};
    mixture.add(0.0, makeInitial());
    auto filter = Emrys::GaussianMixtureFilter{makeModel(), std::move(mixture)};
    auto noise =
        Emrys::InverseGamma<Emrys::Linear<2>>::fromMeanAndDegreesOfFreedom(Eigen::Vector2d::Ones().eval(), 5.0);
    [[maybe_unused]] auto const updated = filter.update(
        Emrys::observe(
            Emrys::methods::variationalBayes(),
            Emrys::measurementModel(
                readPosition,
                Emrys::reads(Emrys::path<Position>),
                Emrys::outputSpace(Emrys::Linear<2>{})
            ),
            Eigen::Vector2d::Zero(),
            Emrys::measurementNoise(noise)
        )
    );
}
#endif

}  // namespace
