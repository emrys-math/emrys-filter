// The compile errors that the models claim (Models/Transform.h, MeasurementModel.h, MeasurementReads.h, Measurement.h,
// Likelihood.h, Simulation.h, ProcessModel.h, SwitchingModel.h, Consistency.h, CramerRao.h, FormSteps.h,
// Condition.h, NamedArguments.h, Hessians.h, PointOutput.h, Increments.h, IncrementBlocks.h, Insertion.h, UdSteps.h,
// TimeDerivatives.h, Constraint.h, AdaptiveNoise.h, ColoredNoise.h): each case
// below is a misuse that must fail to compile with the static_assert it names, checked by tests/compile_errors.cmake.
// Without a case the file compiles, which checks what the cases share. The evidence for [coverage]'s negative compile
// tests, and for the method parameters of [sigma-point-sets] and [iterated-update] and the refusals of
// [consider-states], [state-constraints], [adaptive-noise], [colored-noise], and [measurement-scalars].

#include <EmrysFilter/EmrysFilter.h>
#include <EmrysFilter/Spaces/UnitQuaternion.h>

#include <Eigen/Core>

#include <concepts>
#include <random>
#include <tuple>
#include <type_traits>
#include <utility>

namespace methods = Emrys::methods;

namespace
{

struct Position : Emrys::Linear<2>
{};

struct Velocity : Emrys::Linear<2>
{};

struct Heading : Emrys::RadiansPi<>
{};

struct Speed : Emrys::Linear<1>
{};

struct Attitude : Emrys::UnitQuaternion<>
{};

struct Spin : Emrys::Linear<4>
{};

// The noise of a position fix that passes through the function, an input of the call.
struct Offset : Emrys::Linear<2>
{};

// A measurement's block, written by a model's writes(), alone and repeated.
struct Fix : Emrys::Linear<2>
{};

struct Fixes : Emrys::Repeated<Fix, 4>
{};

struct Cruise
{};

struct Turn
{};

struct Maneuver : Emrys::Named<Cruise, Turn>
{};

struct Inlier
{};

struct Outlier
{};

struct Sensor : Emrys::Named<Inlier, Outlier>
{};

using State = Emrys::Composite<Position, Velocity>;
using Swapped = Emrys::Composite<Velocity, Position>;
using Pose = Emrys::Composite<Position, Heading>;

[[maybe_unused]] auto
makeModel()
{
    return Emrys::ConstantVelocity<Position, Velocity>{0.1};
}

[[maybe_unused]] auto
makeFixed()
{
    return Emrys::FixedStepModel{makeModel(), State{}, 1.0};
}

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

[[maybe_unused]] Emrys::GaussianParams<Offset>
makeOffset()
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

// A function of transform()'s: the position, and the position plus an offset, read by tag.
auto const readPosition = []<typename T>(auto const & x) {
    return Eigen::Matrix<T, 2, 1>{x};
};

auto const sum = []<typename T>(auto const & inSpace, auto const & x) {
    return Eigen::Matrix<T, 2, 1>{Emrys::block<Position>(inSpace, x) + Emrys::block<Offset>(inSpace, x)};
};

[[maybe_unused]] Emrys::GaussianParams<Position>
makePosition()
{
    return {Eigen::Vector2d::Zero(), Eigen::Matrix2d::Identity()};
}

// A whole-state model of each kind: the identity step, and the position of a Composite<Position, Velocity>.
[[maybe_unused]] auto
makeWholeStep()
{
    return Emrys::processModel([](auto const & x, auto) {
        return x.eval();
    });
}

[[maybe_unused]] auto
makeWholeFix()
{
    return Emrys::measurementModel(
        [](auto const & x) {
            return x.template head<2>().eval();
        },
        Emrys::additiveNoise(makeNoise())
    );
}

// Models whose reads() selects repetitions of a repeated block: one repetition of Fixes, which no block that these
// cases place a model on holds, and a step from what its item reads, a whole block or repetitions of it.
[[maybe_unused]] auto
makeFixOfOne()
{
    return Emrys::measurementModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x) {
            return Eigen::Matrix<T, 2, 1>{Emrys::block<Fix>(inSpace, x)};
        },
        Emrys::reads(Emrys::path<Fixes>[1]),
        Emrys::additiveNoise(makeNoise())
    );
}

[[maybe_unused]] auto
makeStepOfOne()
{
    return Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x, auto) {
            return Eigen::Matrix<T, 2, 1>{Emrys::block<Fix>(inSpace, x)};
        },
        Emrys::reads(Emrys::path<Fixes>[1]),
        Emrys::writes(Emrys::path<Offset>)
    );
}

template <typename Written>
[[maybe_unused]] auto
makeStepFromFixes(auto const & item)
{
    return Emrys::processModel(
        []<typename T>(auto const &, auto const &, auto const & x, auto) {
            return Eigen::Matrix<T, 2, 1>{x.template head<2>()};
        },
        Emrys::reads(item),
        Emrys::writes(Emrys::path<Written>)
    );
}

// A measurement model's function: the position of its input, and the position plus the offset it reads from the call.
auto const positionOf = []<typename T>(auto const & inSpace, auto const &, auto const & x) {
    return Eigen::Matrix<T, 2, 1>{Emrys::block<Position>(inSpace, x)};
};

auto const offsetPosition = []<typename T>(auto const & inSpace, auto const &, auto const & x) {
    return Eigen::Matrix<T, 2, 1>{Emrys::block<Position>(inSpace, x) + Emrys::block<Offset>(inSpace, x)};
};

// A likelihood of the position alone, g(inSpace, x, z).
auto const laplace = [](auto const & inSpace, auto const & x, auto const & z) {
    return -(z - Emrys::block<Position>(inSpace, x)).norm();
};

// A draw of the position itself, g(inSpace, x, rng).
[[maybe_unused]] auto const drawPosition = [](auto const & inSpace, auto const & x, auto &) {
    return Emrys::block<Position>(inSpace, x).eval();
};

[[maybe_unused]] auto
makeFixModel()
{
    return Emrys::measurementModel(positionOf, Emrys::reads(Emrys::path<Position>), Emrys::additiveNoise(makeNoise()));
}

// The fix with its noise read from the call as an input.
[[maybe_unused]] auto
makeOffsetModel()
{
    return Emrys::measurementModel(offsetPosition, Emrys::reads(Emrys::path<Position>, Emrys::path<Offset>));
}

[[maybe_unused]] auto
makeLikelihoodModel()
{
    return Emrys::measurementModel(Emrys::reads(Emrys::path<Position>), Emrys::logLikelihood(laplace));
}

[[maybe_unused]] auto
makeFix(auto method)
{
    return Emrys::observe(method, makeFixModel(), Eigen::Vector2d::Zero());
}

[[maybe_unused]] void
everyCaseSharesThis()
{
    [[maybe_unused]] auto const propagated = Emrys::propagate(makeInitial(), makeFixed());
    [[maybe_unused]] auto const updated = Emrys::update(makeInitial(), makeFix(Emrys::methods::linearized()));
    [[maybe_unused]] auto const moved = Emrys::transform(
        Emrys::methods::unscented(),
        sum,
        Emrys::reads(Emrys::path<Position>, Emrys::path<Offset>),
        makePosition(),
        makeOffset()
    );
    [[maybe_unused]] auto const read = Emrys::transform(Emrys::methods::unscented(), readPosition, makeNoise());
    [[maybe_unused]] auto const wholeStep =
        Emrys::propagate(Emrys::methods::linearized(), makeInitial(), makeWholeStep(), 1.0);
    [[maybe_unused]] auto const wholeFix = Emrys::update(
        makeInitial(),
        Emrys::observe(Emrys::methods::linearized(), makeWholeFix(), Eigen::Vector2d::Zero())
    );
    [[maybe_unused]] auto const monitor = Emrys::NisMonitor<3>{};
    [[maybe_unused]] auto const chain = Emrys::Kinematic<double, Position, Velocity>{0.1};
    [[maybe_unused]] auto const mixture = makeMixtureNoise();
    [[maybe_unused]] auto const offset = Emrys::update(
        makeInitial(),
        Emrys::observe(Emrys::methods::linearized(), makeOffsetModel(), Eigen::Vector2d::Zero(), makeOffset())
    );
    [[maybe_unused]] auto const weights = Emrys::logLikelihoods(
        Emrys::observe(makeLikelihoodModel(), Eigen::Vector2d::Zero()),
        State{},
        Eigen::Matrix4d::Zero()
    );
}

// Methods and their parameters.

#if defined(UNSCENTED_ALPHA)  // static_assert: Methods.h: the unscented transform's alpha must be positive
[[maybe_unused]] constexpr auto size = sizeof(Emrys::methods::Unscented<0.0>);
#endif

#if defined(SPHERICAL_SIMPLEX_WEIGHT)  // static_assert: Methods.h: a spherical simplex's center weight must be in
[[maybe_unused]] constexpr auto size = sizeof(Emrys::methods::SphericalSimplex<1.0>);
#endif

#if defined(GAUSS_HERMITE_ORDER)  // static_assert: Methods.h: a Gauss-Hermite rule has at least one point per
[[maybe_unused]] constexpr auto size = sizeof(Emrys::methods::GaussHermite<0>);
#endif

#if defined(ITERATED_OTHER_METHOD)  // static_assert: Methods.h: Iterated relinearizes Linearized or a sigma-point
                                    // method
[[maybe_unused]] constexpr auto size = sizeof(Emrys::methods::Iterated<int>);
#endif

#if defined(ITERATED_SECOND_ORDER)  // static_assert: Methods.h: SecondOrder has no published iterated form
[[maybe_unused]] constexpr auto size = sizeof(Emrys::methods::Iterated<Emrys::methods::SecondOrder<>>);
#endif

#if defined(AFFINE_NOT_DIFFERENTIABLE)  // static_assert: Transform.h: a function that a sigma-point method factors
[[maybe_unused]] void
affineNotDifferentiable()
{
    // The function takes plain doubles and returns no Jacobian, so its Jacobian in the affine
    // coordinates, the velocity, can be found neither way. A model reaches the same refusal
    // only where its own function fails on dual numbers first.
    auto const prior = Emrys::GaussianParams<State>{State{}, Eigen::Vector4d::Zero(), Eigen::Matrix4d::Identity()};
    auto const drift = [](std::same_as<Eigen::Vector4d> auto const & x) {
        return Eigen::Vector2d{x.template head<2>() + x.template tail<2>()};
    };
    auto const method = Emrys::internal::FactoredAt<2, 2, Emrys::methods::Unscented<>>{
        Emrys::methods::unscented(),
        Eigen::Matrix<Eigen::Index, 2, 1>{2, 3}
    };
    [[maybe_unused]] auto const moved = Emrys::transform(method, drift, prior);
}
#endif

// transform() and its inputs.

#if defined(TRANSFORM_OF_CERTAIN_INPUTS)  // static_assert: TransformArgs.h: transform() needs at least one uncertain
                                          // input
[[maybe_unused]] auto const moved = Emrys::transform(
    Emrys::methods::unscented(),
    sum,
    Emrys::reads(Emrys::path<Position>, Emrys::path<Offset>),
    Emrys::sure<Position>(Eigen::Vector2d{Eigen::Vector2d::Zero()}),
    Emrys::sure<Offset>(Eigen::Vector2d{Eigen::Vector2d::Zero()})
);
#endif

#if defined(TRANSFORM_OF_TWO_SCALARS)  // static_assert: TransformArgs.h: every uncertain input must have the same
                                       // scalar
[[maybe_unused]] auto const moved = Emrys::transform(
    Emrys::methods::unscented(),
    sum,
    Emrys::reads(Emrys::path<Position>, Emrys::path<Offset>),
    makePosition(),
    Emrys::GaussianParams<Offset, float>{Eigen::Vector2f::Zero(), Eigen::Matrix2f::Identity()}
);
#endif

#if defined(TRANSFORM_SPACE_AS_INPUT)  // static_assert: Transform.h: an input of transform() is an uncertain input
[[maybe_unused]] auto const moved =
    Emrys::transform(Emrys::methods::unscented(), readPosition, Position{}, makeNoise());
#endif

#if defined(TRANSFORM_TWO_INPUTS_ONE_TAG)  // static_assert: Transform.h: two inputs of transform() have one tag
[[maybe_unused]] auto const moved = Emrys::transform(
    Emrys::methods::unscented(),
    sum,
    Emrys::reads(Emrys::path<Position>, Emrys::path<Offset>),
    makePosition(),
    makePosition(),
    makeOffset()
);
#endif

#if defined(TRANSFORM_SEVERAL_INPUTS_WITHOUT_READS)  // static_assert: Transform.h: transform() of a function without
                                                     // reads() takes one uncertain input
[[maybe_unused]] auto const moved = Emrys::transform(
    Emrys::methods::unscented(),
    [](auto const & x) {
        return x.eval();
    },
    makeNoise(),
    Emrys::GaussianParams<Emrys::Linear<1>>{
        Eigen::Matrix<double, 1, 1>::Zero(),
        Eigen::Matrix<double, 1, 1>::Identity()
    }
);
#endif

#if defined(TRANSFORM_READS_A_PATH)  // static_assert: Transform.h: transform() matches each item of reads() to an input
[[maybe_unused]] auto const moved = Emrys::transform(
    Emrys::methods::unscented(),
    readPosition,
    Emrys::reads(Emrys::path<State, Position>),
    makePosition()
);
#endif

#if defined(TRANSFORM_INPUT_MISSING)  // static_assert: Transform.h: the function reads an input that transform() was
                                      // not
[[maybe_unused]] auto const moved = Emrys::transform(
    Emrys::methods::unscented(),
    sum,
    Emrys::reads(Emrys::path<Position>, Emrys::path<Offset>),
    makePosition()
);
#endif

#if defined(TRANSFORM_INPUT_NOT_READ)  // static_assert: Transform.h: transform() was given an input the function does
[[maybe_unused]] auto const moved = Emrys::transform(
    Emrys::methods::unscented(),
    sum,
    Emrys::reads(Emrys::path<Position>, Emrys::path<Offset>),
    makePosition(),
    makeOffset(),
    makeNoise()
);
#endif

#if defined(TRANSFORM_MIXTURE_NOISE)  // static_assert: Transform.h: transform() adds one Gaussian noise
[[maybe_unused]] auto const moved =
    Emrys::transform(Emrys::methods::unscented(), readPosition, Emrys::additiveNoise(makeMixtureNoise()), makeNoise());
#endif

#if defined(TRANSFORM_LIKELIHOOD_MODEL)  // static_assert: Transform.h: a model known by its likelihood alone has
[[maybe_unused]] auto const moved =
    Emrys::transform(Emrys::methods::unscented(), makeLikelihoodModel(), makePosition());
#endif

#if defined(TRANSFORM_ARGUMENT_AFTER_INPUT)  // static_assert: Transform.h: transform() takes its named arguments before
[[maybe_unused]] auto const moved =
    Emrys::transform(Emrys::methods::unscented(), readPosition, makeNoise(), Emrys::outputSpace(Position{}));
#endif

#if defined(TRANSFORM_PROCESS_MODEL)  // static_assert: Transform.h: transform() pushes its inputs through a measurement
[[maybe_unused]] auto const moved = Emrys::transform(Emrys::methods::unscented(), makeModel(), makeInitial());
#endif

#if defined(TRANSFORM_MODEL_WITH_ARGUMENTS)  // static_assert: Transform.h: transform() of a model takes the model's own
[[maybe_unused]] auto const moved =
    Emrys::transform(Emrys::methods::unscented(), makeFixModel(), Emrys::outputSpace(Position{}), makePosition());
#endif

#if defined(TRANSFORM_TO_MATRIX)  // static_assert: Transform.h: a transformed function must return a column vector
[[maybe_unused]] auto const moved = Emrys::transform(
    Emrys::methods::unscented(),
    []<typename T>(auto const & x) {
        return Eigen::Matrix<T, 2, 2>{x * x.transpose()};
    },
    makeNoise()
);
#endif

#if defined(TRANSFORM_LINEARIZED_PLAIN_ARGUMENT)  // static_assert: Transform.h: methods::linearized() differentiates f
[[maybe_unused]] auto const moved = Emrys::transform(
    Emrys::methods::linearized(),
    [](Eigen::Vector2d const & x) {
        return Eigen::Vector2d{2.0 * x};
    },
    makeNoise()
);
#endif

#if defined(TRANSFORM_LINEARIZED_PLAIN_RESULT)  // static_assert: Transform.h: methods::linearized() differentiates f
[[maybe_unused]] auto const moved = Emrys::transform(
    Emrys::methods::linearized(),
    [](auto const & x) {
        Eigen::Vector2d const plain = x;
        return Eigen::Vector2d{2.0 * plain};
    },
    makeNoise()
);
#endif

#if defined(TRANSFORM_ITERATED)  // static_assert: Transform.h: Iterated is a measurement update's method
[[maybe_unused]] auto const moved = Emrys::transform(Emrys::methods::iterated(), readPosition, makeNoise());
#endif

#if defined(TRANSFORM_SPREAD)  // static_assert: Transform.h: the sigma-point spread must be positive
[[maybe_unused]] auto const moved =
    Emrys::transform(Emrys::methods::unscented<1.0, 2.0, -3.0>(), readPosition, makeNoise());
#endif

#if defined(TRANSFORM_GAUSS_HERMITE_POINTS)  // static_assert: Transform.h: a point set over this many coordinates
[[maybe_unused]] auto const moved = Emrys::transform(
    Emrys::methods::gaussHermite<3>(),
    []<typename T>(auto const & x) {
        return Eigen::Matrix<T, 9, 1>{x};
    },
    Emrys::GaussianParams<Emrys::Linear<9>>{Eigen::Vector<double, 9>::Zero(), Eigen::Matrix<double, 9, 9>::Identity()}
);
#endif

// Process models.

#if defined(KINEMATIC_ONE_BLOCK)  // static_assert: ProcessModel.h: a kinematic chain needs at least two blocks
[[maybe_unused]] constexpr auto size = sizeof(Emrys::Kinematic<double, Position>);
#endif

#if defined(RANDOM_WALK_RESIZABLE)  // static_assert: ProcessModel.h: the block of a random walk must have a fixed size
struct Landmarks : Emrys::Linear<Eigen::Dynamic, 8>
{};

[[maybe_unused]] constexpr auto size = sizeof(Emrys::RandomWalk<Landmarks>);
#endif

#if defined(KINEMATIC_SIZES)  // static_assert: ProcessModel.h: a kinematic chain must have the same fixed size
[[maybe_unused]] constexpr auto size = sizeof(Emrys::Kinematic<double, Position, Speed>);
#endif

#if defined(KINEMATIC_QUATERNION)  // static_assert: ProcessModel.h: differences of the same size as their values
[[maybe_unused]] constexpr auto size = sizeof(Emrys::Kinematic<double, Attitude, Spin>);
#endif

#if defined(PROPAGATE_ADDITIVE_NOISE)  // static_assert: ProcessModel.h: only fixedStep(model, dt) propagates it
[[maybe_unused]] auto const propagated = Emrys::propagate(
    methods::linearized(),
    makeInitial(),
    Emrys::processModel(
        [](auto const & x, auto) {
            return x.eval();
        },
        Emrys::additiveNoise(makeInitial())
    ),
    1.0
);
#endif

#if defined(PROPAGATE_COMPOSED_ADDITIVE_NOISE)  // static_assert: ProcessModel.h: only fixedStep(model, dt) propagates
                                                // it
[[maybe_unused]] auto const propagated = Emrys::propagate(
    methods::linearized(),
    makeInitial(),
    Emrys::blockwise(
        Emrys::Constant<Position>{},
        Emrys::processModel(
            []<typename T>(auto const & inSpace, auto const &, auto const & x, auto) {
                return Eigen::Matrix<T, 2, 1>{Emrys::block<Velocity>(inSpace, x)};
            },
            Emrys::reads(Emrys::path<Velocity>),
            Emrys::writes(Emrys::path<Velocity>),
            Emrys::additiveNoise(makeNoise())
        )
    ),
    1.0
);
#endif

#if defined(FILTER_PROPAGATE_ADDITIVE_NOISE)  // static_assert: ProcessModel.h: only fixedStep(model, dt) propagates it
[[maybe_unused]] auto const propagated = [] {
    auto filter = Emrys::KalmanFilter{
        Emrys::processModel(
            [](auto const & x, auto) {
                return x.eval();
            },
            Emrys::additiveNoise(makeInitial())
        ),
        makeInitial()
    };
    filter.propagate(1.0);
    return filter.state().mean();
}();
#endif

// Whether an update of makeInitial() by \a model, a model of the position, succeeds: what calls its function.
template <typename Model>
[[maybe_unused]] bool
updatedBy(Model const & model)
{
    return bool(Emrys::update(makeInitial(), Emrys::observe(methods::linearized(), model, Eigen::Vector2d::Zero())));
}

#if defined(AFFINE_CONSTANT_READ_TOO)  // static_assert: AffineConstants.h: so reads() does not name it too
[[maybe_unused]] auto const model = Emrys::measurementModel(
    positionOf,
    Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
    Emrys::affine(Emrys::on<Velocity>(Eigen::Matrix2d::Identity())),
    Emrys::additiveNoise(makeNoise())
);
#endif

#if defined(AFFINE_CONSTANT_NO_READS)  // static_assert: AffineConstants.h: names what its function reads with reads()
[[maybe_unused]] auto const model = Emrys::measurementModel(
    [](auto const & x) {
        return x.template head<2>().eval();
    },
    Emrys::affine(Emrys::on<Velocity>(Eigen::Matrix2d::Identity())),
    Emrys::additiveNoise(makeNoise())
);
#endif

#if defined(AFFINE_CONSTANT_ON_A_MANIFOLD)  // static_assert: AffineConstants.h: its output's plus() is the plain one
[[maybe_unused]] auto const constantUpdate = [] {
    auto const model = Emrys::measurementModel(
        []<typename T>(auto const &, auto const &, auto const &) {
            return Eigen::Matrix<T, 4, 1>{T(1), T(0), T(0), T(0)};
        },
        Emrys::reads(Emrys::path<Position>),
        Emrys::affine(Emrys::on<Velocity>(Eigen::Matrix<double, 3, 2>::Zero())),
        Emrys::outputSpace(Attitude{}),
        Emrys::additiveNoise(
            Emrys::GaussianParams<Emrys::Linear<3>>{Eigen::Vector3d::Zero(), Eigen::Matrix3d::Identity()}
        )
    );
    return bool(
        Emrys::update(makeInitial(), Emrys::observe(methods::linearized(), model, Eigen::Vector4d{1.0, 0.0, 0.0, 0.0}))
    );
}();
#endif

#if defined(AFFINE_CONSTANT_SIZE)  // static_assert: AffineConstants.h: has a row per difference of the output
[[maybe_unused]] auto const constantUpdate = updatedBy(
    Emrys::measurementModel(
        positionOf,
        Emrys::reads(Emrys::path<Position>),
        Emrys::affine(Emrys::on<Velocity>(Eigen::Matrix<double, 3, 2>::Zero())),
        Emrys::additiveNoise(makeNoise())
    )
);
#endif

#if defined(AFFINE_CONSTANT_NAMED_TWICE)  // static_assert: NamedArguments.h: gives each input one item
[[maybe_unused]] auto const affine =
    Emrys::affine(Emrys::path<Velocity>, Emrys::on<Velocity>(Eigen::Matrix2d::Identity()));
#endif

#if defined(OFFSET_OFF_THE_OUTPUT)  // static_assert: AffineConstants.h: so the output names Block
[[maybe_unused]] auto const constantUpdate = updatedBy(
    Emrys::measurementModel(
        positionOf,
        Emrys::reads(Emrys::path<Position>),
        Emrys::affine(Emrys::offset(Emrys::on<Offset>(Eigen::Vector2d::Zero()))),
        Emrys::outputSpace(Emrys::Composite<Fix>{}),
        Emrys::additiveNoise(makeNoise())
    )
);
#endif

#if defined(OFFSET_TWO)  // static_assert: NamedArguments.h: affine() takes one offset()
[[maybe_unused]] auto const affine =
    Emrys::affine(Emrys::offset(Eigen::Vector2d::Zero()), Emrys::offset(Eigen::Vector2d::Zero()));
#endif

#if defined(OFFSET_BLOCK_TWICE)  // static_assert: NamedArguments.h: offset() gives each block of the output one part
[[maybe_unused]] auto const parts =
    Emrys::offset(Emrys::on<Fix>(Eigen::Vector2d::Zero()), Emrys::on<Fix>(Eigen::Vector2d::Zero()));
#endif

#if defined(OFFSET_OF_SEVERAL_ARGUMENTS)  // static_assert: NamedArguments.h: on<Path>() and onEach<Path>() of several
[[maybe_unused]] auto const parts = Emrys::offset(Emrys::on<Fix>(Eigen::Vector2d::Zero(), Eigen::Matrix2d::Identity()));
#endif

#if defined(CONTINUOUS_NOISE_OF_A_VARIANCE)  // static_assert: NamedArguments.h: continuousNoise() takes spectral
[[maybe_unused]] auto const noise = Emrys::continuousNoise(Emrys::on<Position>(Emrys::Variance{0.1}));
#endif

#if defined(OFFSET_BY_PATH)  // static_assert: NamedArguments.h: on a block of the output by its one tag, on<Block>(c)
[[maybe_unused]] auto const parts = Emrys::offset(Emrys::on<Emrys::TagPath<Position, Fix>>(Eigen::Vector2d::Zero()));
#endif

#if defined(PROPAGATE_CONSTANT_ITEM)  // static_assert: ProcessModel.h: only fixedStep(model, dt) propagates it
[[maybe_unused]] auto const propagated = Emrys::propagate(
    methods::linearized(),
    makeInitial(),
    Emrys::blockwise(
        Emrys::Constant<Velocity>{},
        Emrys::processModel(
            []<typename T>(auto const & inSpace, auto const &, auto const & x, auto) {
                return Eigen::Matrix<T, 2, 1>{Emrys::block<Position>(inSpace, x)};
            },
            Emrys::reads(Emrys::path<Position>),
            Emrys::writes(Emrys::path<Position>),
            Emrys::affine(Emrys::on<Velocity>(Eigen::Matrix2d::Identity()))
        )
    ),
    1.0
);
#endif

#if defined(AFFINE_EACH_WITH_FUNCTION)  // static_assert: AffineConstants.h: are a model's without one
[[maybe_unused]] auto const model = Emrys::measurementModel(
    positionOf,
    Emrys::reads(Emrys::path<Position>),
    Emrys::affine(Emrys::onEach<Fixes>(Eigen::Matrix2d::Identity())),
    Emrys::additiveNoise(makeNoise())
);
#endif

#if defined(AFFINE_SELECTION_WITH_FUNCTION)  // static_assert: AffineConstants.h: are a model's without one
[[maybe_unused]] auto const model = Emrys::measurementModel(
    positionOf,
    Emrys::reads(Emrys::path<Position>),
    Emrys::affine(Emrys::on(Emrys::path<Fixes>[1], Eigen::Matrix2d::Identity())),
    Emrys::additiveNoise(makeNoise())
);
#endif

#if defined(AFFINE_MAP_WITH_POINTS)  // static_assert: AffineConstants.h: takes on<Name>(H), not path<Name>
[[maybe_unused]] auto const model = Emrys::measurementModel(
    Emrys::affine(Emrys::path<Position>, Emrys::on<Velocity>(Eigen::Matrix2d::Identity())),
    Emrys::additiveNoise(makeNoise())
);
#endif

#if defined(AFFINE_MAP_EACH_OFFSET)  // static_assert: AffineConstants.h: take no offset() yet
[[maybe_unused]] auto const model = Emrys::measurementModel(
    Emrys::affine(Emrys::onEach<Fixes>(Eigen::Matrix2d::Identity()), Emrys::offset(Eigen::Vector2d::Zero())),
    Emrys::additiveNoise(makeNoise())
);
#endif

#if defined(AFFINE_MAP_SELECTED_OFFSET)  // static_assert: AffineConstants.h: take no offset() yet
[[maybe_unused]] auto const model = Emrys::measurementModel(
    Emrys::affine(
        Emrys::on(Emrys::path<Fixes>[1], Eigen::Matrix2d::Identity()),
        Emrys::offset(Eigen::Vector2d::Zero())
    ),
    Emrys::additiveNoise(makeNoise())
);
#endif

#if defined(PROCESS_WITHOUT_A_MAP)  // static_assert: ProcessModel.h: or affine() of its matrices with its named
[[maybe_unused]] auto const model = Emrys::processModel(Emrys::additiveNoise(makeNoise()));
#endif

#if defined(PROCESS_MAP_WITHOUT_WRITES)  // static_assert: ProcessModel.h: names the blocks its affine() gives
[[maybe_unused]] auto const model = Emrys::processModel(
    Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
    Emrys::additiveNoise(makeNoise())
);
#endif

#if defined(TRANSFORM_MAP_ARGUMENT_AFTER)  // static_assert: Transform.h: takes the rest of its named arguments before
[[maybe_unused]] auto const transformed = Emrys::transform(
    methods::unscented(),
    Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
    makePosition(),
    Emrys::additiveNoise(makeNoise())
);
#endif

#if defined(POINT_JACOBIAN_NOT_READ)  // static_assert: PointOutput.h: jacobian<Name>(y) names a block of the
[[maybe_unused]] auto const pointUpdate = updatedBy(
    Emrys::measurementModel(
        [](auto const & inSpace, auto const &, auto const & x, auto & y) {
            Emrys::value(y) = Emrys::block<Position>(inSpace, x);
            Emrys::jacobian<Velocity>(y).setZero();
        },
        Emrys::writesJacobians(),
        Emrys::reads(Emrys::path<Position>),
        Emrys::additiveNoise(makeNoise())
    )
);
#endif

#if defined(POINT_WANTS_NOT_READ)  // static_assert: PointOutput.h: wantsJacobian<Name>(y) names a block of the
[[maybe_unused]] auto const pointUpdate = updatedBy(
    Emrys::measurementModel(
        [](auto const & inSpace, auto const &, auto const & x, auto & y) {
            Emrys::value(y) = Emrys::block<Position>(inSpace, x);
            [[maybe_unused]] bool const wanted = Emrys::wantsJacobian<Velocity>(y);
        },
        Emrys::writesJacobians(),
        Emrys::reads(Emrys::path<Position>),
        Emrys::additiveNoise(makeNoise())
    )
);
#endif

#if defined(MEASUREMENT_CALL_WITHOUT_FUNCTION)  // static_assert: MeasurementModel.h: say how a model's function is
[[maybe_unused]] auto const model = Emrys::measurementModel(
    Emrys::affine(Eigen::Matrix<double, 2, 4>{Eigen::Matrix<double, 2, 4>::Zero()}),
    Emrys::batched(),
    Emrys::additiveNoise(makeNoise())
);
#endif

#if defined(PROCESS_CALL_WITHOUT_FUNCTION)  // static_assert: ProcessModel.h: say how a model's function is called
[[maybe_unused]] auto const model =
    Emrys::processModel(Emrys::affine(Eigen::Matrix4d{Eigen::Matrix4d::Identity()}), Emrys::writesJacobians());
#endif

#if defined(POINT_WITHOUT_OUTPUT_SPACE)  // static_assert: PointOutput.h: whose space the model names before the call
[[maybe_unused]] auto const transformed = Emrys::transform(
    methods::linearized(),
    [](auto const & inSpace, auto const &, auto const & x, auto & y) {
        Emrys::value(y) = Emrys::block<Position>(inSpace, x);
    },
    Emrys::writesJacobians(),
    Emrys::reads(Emrys::path<Position>),
    makePosition()
);
#endif

#if defined(SHARED_BY_PATH)  // static_assert: NamedArguments.h: shared(path<Name>) names an input of the model by the
[[maybe_unused]] auto const item = Emrys::shared(Emrys::path<Fixes, Fix>);
#endif

#if defined(OU_CASCADE_SIZE)  // static_assert: ProcessModel.h: the blocks of an Ornstein-Uhlenbeck cascade have one
                              // size
[[maybe_unused]] constexpr auto size = sizeof(Emrys::OuCascade<double, Emrys::internal::RevertsToZero, Speed, Offset>);
#endif

#if defined(OU_CASCADE_NOT_LINEAR)  // static_assert: ProcessModel.h: cascade are linear spaces
[[maybe_unused]] constexpr auto size = sizeof(Emrys::OuCascade<double, Emrys::internal::RevertsToZero, Heading, Speed>);
#endif

#if defined(OU_CASCADE_SAME_TAG)  // static_assert: ProcessModel.h: cascade end in different tags
[[maybe_unused]] constexpr auto size = sizeof(Emrys::OuCascade<double, Emrys::TagPath<Speed>, Speed>);
#endif

#if defined(OU_CASCADE_ONE_ITEM)  // static_assert: ProcessModel.h: takes two items at least
[[maybe_unused]] auto const cascade =
    Emrys::ouCascade(Emrys::OuProcess<Speed>{Emrys::TimeConstant{1.0}, Emrys::StationaryVariance{1.0}});
#endif

#if defined(OU_CASCADE_LAYER)  // static_assert: ProcessModel.h: each item of an Ornstein-Uhlenbeck cascade but the last
[[maybe_unused]] auto const cascade = Emrys::ouCascade(Emrys::RandomWalk<Speed>{1.0}, Emrys::path<Offset>);
#endif

#if defined(OU_CASCADE_BOTTOM)  // static_assert: ProcessModel.h: the last item of an Ornstein-Uhlenbeck cascade is
[[maybe_unused]] auto const cascade = Emrys::ouCascade(
    Emrys::OuProcess<Speed>{Emrys::TimeConstant{1.0}, Emrys::StationaryVariance{1.0}},
    Emrys::Zero<Offset>{1.0}
);
#endif

#if defined(OU_CASCADE_SCALAR)  // static_assert: ProcessModel.h: take one scalar
[[maybe_unused]] auto const cascade = Emrys::ouCascade(
    Emrys::OuProcess<Speed>{Emrys::TimeConstant{1.0}, Emrys::StationaryVariance{1.0}},
    Emrys::OuProcess<Velocity, float>{Emrys::TimeConstant{1.0f}, Emrys::StationaryVariance{1.0f}}
);
#endif

#if defined(DAMPED_OSCILLATOR_NOT_LINEAR)  // static_assert: ProcessModel.h: damped oscillator are linear spaces
[[maybe_unused]] constexpr auto size = sizeof(Emrys::DampedOscillator<Heading, Speed>);
#endif

#if defined(DAMPED_OSCILLATOR_SIZE)  // static_assert: ProcessModel.h: rate of a damped oscillator have one size
[[maybe_unused]] constexpr auto size = sizeof(Emrys::DampedOscillator<Speed, Velocity>);
#endif

#if defined(DAMPED_OSCILLATOR_SAME_TAG)  // static_assert: ProcessModel.h: damped oscillator end in different tags
[[maybe_unused]] constexpr auto size = sizeof(Emrys::DampedOscillator<Position, Emrys::TagPath<Speed, Position>>);
#endif

#if defined(OU_CASCADE_SOME_UNPLACED)  // static_assert: ProcessModel.h: all name their blocks, or none does
[[maybe_unused]] auto const cascade = Emrys::ouCascade(
    Emrys::OuProcess<>{Emrys::TimeConstant{1.0}, Emrys::StationaryVariance{1.0}},
    Emrys::RandomWalk<Speed>{1.0}
);
#endif

#if defined(COLORED_NOISE_SIZE)  // static_assert: ColoredNoise.h: blocks of a fixed, positive number of coordinates
struct Empty : Emrys::ColoredNoiseStates<0, Emrys::OuProcess<>>
{};

[[maybe_unused]] constexpr auto size = sizeof(Empty);
#endif

#if defined(COLORED_NOISE_KIND)  // static_assert: ColoredNoise.h: each kind of a ColoredNoiseStates is a model written
struct Placed : Emrys::ColoredNoiseStates<1, Emrys::OuProcess<Speed>>
{};

[[maybe_unused]] constexpr auto size = sizeof(Placed);
#endif

#if defined(COLORED_NOISE_PIECES)  // static_assert: ColoredNoise.h: a ColoredNoise takes one piece of each kind
struct Wandering : Emrys::ColoredNoiseStates<1, Emrys::OuProcess<>>
{};

[[maybe_unused]] auto const noise = Emrys::ColoredNoise<Wandering>{Emrys::RandomWalk<>{1.0}};
#endif

#if defined(COLORED_NOISE_NOT_STATES)  // static_assert: ColoredNoise.h: block whose tag derives from ColoredNoiseStates
[[maybe_unused]] constexpr auto size = sizeof(Emrys::ColoredNoise<Speed>);
#endif

#if defined(COLORED_NOISE_NOT_STATIONARY)  // static_assert: ColoredNoise.h: to have a stationary covariance
struct Walking : Emrys::ColoredNoiseStates<1, Emrys::RandomWalk<>>
{};

[[maybe_unused]] auto const prior = Emrys::ColoredNoise<Walking>{Emrys::RandomWalk<>{1.0}}.stationary();
#endif

#if defined(WEIGHTED_NOT_A_PIECE)  // static_assert: ColoredNoise.h: weighted() takes a piece of a ColoredNoise
[[maybe_unused]] auto const piece =
    Emrys::weighted(Emrys::OuProcess<Speed>{Emrys::TimeConstant{1.0}, Emrys::StationaryVariance{1.0}}, 1.0);
#endif

#if defined(WEIGHTED_COUNT)  // static_assert: ColoredNoise.h: weighted() gives one weight per state of its piece
[[maybe_unused]] auto const piece =
    Emrys::weighted(Emrys::OuProcess<>{Emrys::TimeConstant{1.0}, Emrys::StationaryVariance{1.0}}, 1.0, 0.5);
#endif

#if defined(ZERO_QUATERNION)  // static_assert: ProcessModel.h: the block of a Zero model must have differences
[[maybe_unused]] constexpr auto size = sizeof(Emrys::Zero<Attitude>);
#endif

// A process model's function of the position alone, the identity.
[[maybe_unused]] auto const holdPosition = []<typename T>(auto const & inSpace, auto const &, auto const & x, auto) {
    return Eigen::Matrix<T, 2, 1>{Emrys::block<Position>(inSpace, x)};
};

#if defined(PROCESS_MODEL_WITHOUT_READS)  // static_assert: ProcessModel.h: a process model that writes blocks with
[[maybe_unused]] auto const model = Emrys::processModel(holdPosition, Emrys::writes(Emrys::path<Position>));
#endif

#if defined(PROCESS_MODEL_WITHOUT_WRITES)  // static_assert: ProcessModel.h: a process model that reads blocks with
[[maybe_unused]] auto const model = Emrys::processModel(holdPosition, Emrys::reads(Emrys::path<Position>));
#endif

#if defined(PROCESS_MODEL_AFFINE_WITHOUT_READS)  // static_assert: ProcessModel.h: affine() names items of reads()
[[maybe_unused]] auto const model = Emrys::processModel(
    [](auto const & x, auto) {
        return x.eval();
    },
    Emrys::affine(Emrys::path<Position>)
);
#endif

#if defined(MATRIX_PROCESS_MODEL_WITH_READS)  // static_assert: ProcessModel.h: a matrix process model is over the whole
[[maybe_unused]] auto const model = Emrys::processModel(
    Emrys::affine(Eigen::Matrix2d{Eigen::Matrix2d::Identity()}),
    Emrys::reads(Emrys::path<Position>),
    Emrys::writes(Emrys::path<Position>)
);
#endif

#if defined(MATRIX_PROCESS_MODEL_NOT_SQUARE)  // static_assert: ProcessModel.h: a matrix process model's matrix is
                                              // square
[[maybe_unused]] auto const propagated = Emrys::propagate(
    makeInitial(),
    Emrys::fixedStep(
        Emrys::processModel(Emrys::affine(Eigen::Matrix<double, 2, 4>{Eigen::Matrix<double, 2, 4>::Zero()})),
        1.0
    )
);
#endif

#if defined(MATRIX_PROCESS_MODEL_OF_A_QUATERNION)  // static_assert: ProcessModel.h: a matrix process model moves a
                                                   // state
[[maybe_unused]] auto const propagated = Emrys::propagate(
    Emrys::GaussianParams<Attitude>{Eigen::Vector4d{1.0, 0.0, 0.0, 0.0}, Eigen::Matrix3d::Identity()},
    Emrys::fixedStep(Emrys::processModel(Emrys::affine(Eigen::Matrix4d{Eigen::Matrix4d::Identity()})), 1.0)
);
#endif

#if defined(LINEAR_DERIVATIVE_OF_A_QUATERNION)  // static_assert: ProcessModel.h: linearTimeDerivative(A) moves a
                                                // state
[[maybe_unused]] auto const propagatedLinearDerivative = Emrys::propagate(
    Emrys::methods::linearized(),
    Emrys::GaussianParams<Attitude>{Eigen::Vector4d{1.0, 0.0, 0.0, 0.0}, Eigen::Matrix3d::Identity()},
    Emrys::processModel(Emrys::linearTimeDerivative(Eigen::Matrix4d{Eigen::Matrix4d::Zero()})),
    1.0
);
#endif

#if defined(ON_WHOLE_STATE_MODEL)  // static_assert: ResolvedReads.h: a model without reads() and writes() reads and
[[maybe_unused]] auto const placed = Emrys::on<Position>(makeWholeStep());
#endif

#if defined(ON_EACH_WHOLE_STATE_MODEL)  // static_assert: ResolvedReads.h: a model without reads() and writes() reads
[[maybe_unused]] auto const placed = Emrys::onEach<Position>(makeWholeStep());
#endif

#if defined(COMPOSE_WHOLE_STATE_MODELS)  // static_assert: ResolvedReads.h: a model without reads() and writes() reads
[[maybe_unused]] auto const composed = Emrys::blockwise(makeWholeFix(), makeFixModel());
#endif

#if defined(ON_EACH_SELECTED_WRITES)  // static_assert: Placement.h: the model's writes() select no repetitions
[[maybe_unused]] auto const placed = Emrys::onEach<Fixes>(Emrys::processModel(
    []<typename T>(auto const & x, auto) {
        return Eigen::Matrix<T, 2, 1>{x};
    },
    Emrys::reads(Emrys::path<Fixes>[1]),
    Emrys::writes(Emrys::path<Fixes>[1])
));
#endif

#if defined(ON_RENAMED_SELECTION)  // static_assert: Placement.h: on<Path>(model, on<Name>(path<Tag>)) renames
[[maybe_unused]] auto const placed = Emrys::on<Position>(makeFixOfOne(), Emrys::on<Offset>(Emrys::path<Fix>));
#endif

#if defined(EACH_RENAMED_SELECTION)  // static_assert: Placement.h: onEach<Path>(model, on<Name>(path<Tag>)) renames
[[maybe_unused]] auto const placed = Emrys::onEach<Fixes>(
    Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x, auto) {
            return Eigen::Matrix<T, 2, 1>{Emrys::block<Fix>(inSpace, x) + Emrys::block<Offset>(inSpace, x)};
        },
        Emrys::reads(Emrys::path<Fix>, Emrys::on<Offset>(Emrys::path<Fixes>[1])),
        Emrys::writes(Emrys::path<Fix>)
    ),
    Emrys::on<Position>(Emrys::path<Offset>)
);
#endif

#if defined(SELECTED_INPUT)  // static_assert: ResolvedReads.h: a selected item of reads() names a block of the state
[[maybe_unused]] auto const updated =
    Emrys::update(makeInitial(), Emrys::observe(Emrys::methods::linearized(), makeFixOfOne(), Eigen::Vector2d::Zero()));
#endif

#if defined(COMPOSE_A_BLOCK_AND_A_SELECTION_OF_IT)  // static_assert: ProcessModel.h: model read a block and
[[maybe_unused]] auto const composed = Emrys::blockwise(
    makeStepFromFixes<Offset>(Emrys::path<Fixes>),
    makeStepFromFixes<Position>(Emrys::path<Fixes>[Eigen::seqN(0, 2)])
);
#endif

#if defined(FUNCTION_IN_NO_FORM)  // static_assert: Methods.h: a model's function takes h(x), h(inSpace, x), or
                                  // h(inSpace, outSpace, x)
[[maybe_unused]] auto const updated = Emrys::update(
    makeInitial(),
    Emrys::observe(
        Emrys::methods::linearized(),
        Emrys::measurementModel(
            [](auto const &, auto const &, auto const &, auto const &) {
                return Eigen::Vector2d{Eigen::Vector2d::Zero()};
            },
            Emrys::additiveNoise(makeNoise())
        ),
        Eigen::Vector2d::Zero()
    )
);
#endif

#if defined(PROCESS_MODEL_LOG_LIKELIHOOD)  // static_assert: ProcessModel.h: logLikelihood(g) is a measurement model's
[[maybe_unused]] auto const model = Emrys::processModel(
    holdPosition,
    Emrys::reads(Emrys::path<Position>),
    Emrys::writes(Emrys::path<Position>),
    Emrys::logLikelihood(laplace)
);
#endif

#if defined(PROCESS_MODEL_SAMPLE)  // static_assert: ProcessModel.h: sample(g) is a measurement model's
[[maybe_unused]] auto const model = Emrys::processModel(
    holdPosition,
    Emrys::reads(Emrys::path<Position>),
    Emrys::writes(Emrys::path<Position>),
    Emrys::sample(drawPosition)
);
#endif

#if defined(MEASUREMENT_FUNCTION_SAMPLE)  // static_assert: MeasurementModel.h: so sample(g) is for a model
[[maybe_unused]] auto const model =
    Emrys::measurementModel(positionOf, Emrys::reads(Emrys::path<Position>), Emrys::sample(drawPosition));
#endif

#if defined(PROCESS_MODEL_OUTPUT_SPACE)  // static_assert: ProcessModel.h: a process model's output is the blocks of the
[[maybe_unused]] auto const model = Emrys::processModel(
    holdPosition,
    Emrys::reads(Emrys::path<Position>),
    Emrys::writes(Emrys::path<Position>),
    Emrys::outputSpace(Position{})
);
#endif

#if defined(PROCESS_MODEL_BOTH_NOISES)  // static_assert: ProcessModel.h: a process model's noise is continuousNoise()
[[maybe_unused]] auto const model = Emrys::processModel(
    holdPosition,
    Emrys::reads(Emrys::path<Position>),
    Emrys::writes(Emrys::path<Position>),
    Emrys::continuousNoise(0.1),
    Emrys::additiveNoise(makeNoise())
);
#endif

#if defined(PROCESS_MODEL_MIXTURE_NOISE)  // static_assert: ProcessModel.h: a process model's additive noise is one
// Over fixedStep(), since additiveNoise() holds a process model to one step.
[[maybe_unused]] auto const propagated = Emrys::propagate(
    Emrys::GaussianParams<Emrys::Composite<Position>>{Eigen::Vector2d::Zero(), Eigen::Matrix2d::Identity()},
    Emrys::fixedStep(
        Emrys::processModel(
            holdPosition,
            Emrys::reads(Emrys::path<Position>),
            Emrys::writes(Emrys::path<Position>),
            Emrys::additiveNoise(makeMixtureNoise())
        ),
        1.0
    )
);
#endif

#if defined(CONTINUOUS_NOISE_ON_EACH)  // static_assert: ProcessModel.h: continuousNoise() takes no onEach<Path>(q)
[[maybe_unused]] auto const propagated = Emrys::propagate(
    Emrys::methods::linearized(),
    Emrys::GaussianParams<Emrys::Composite<Position>>{Eigen::Vector2d::Zero(), Eigen::Matrix2d::Identity()},
    Emrys::processModel(
        holdPosition,
        Emrys::reads(Emrys::path<Position>),
        Emrys::writes(Emrys::path<Position>),
        Emrys::continuousNoise(Emrys::onEach<Position>(0.1))
    ),
    1.0
);
#endif

#if defined(COMPOSE_NOTHING)  // static_assert: ProcessModel.h: a blockwise model needs a process model
[[maybe_unused]] constexpr auto size = sizeof(Emrys::Blockwise<>);
#endif

#if defined(COMPOSE_WRITES_TWICE)  // static_assert: ProcessModel.h: two parts of a blockwise model write the same block
[[maybe_unused]] auto const model = Emrys::blockwise(Emrys::RandomWalk<Position>{0.1}, Emrys::Constant<Position>{});
#endif

#if defined(COMPOSE_TWO_SCALARS)  // static_assert: ProcessModel.h: the parts of a blockwise model must have one scalar
[[maybe_unused]] auto const model =
    Emrys::blockwise(Emrys::RandomWalk<Position>{0.1}, Emrys::RandomWalk<Velocity, float>{0.1f});
#endif

#if defined(COMPOSE_NESTED_TWO_SCALARS)  // static_assert: ProcessModel.h: the parts of a blockwise model must have one
[[maybe_unused]] auto const model = Emrys::blockwise(
    Emrys::blockwise(Emrys::Constant<Position>{}, Emrys::RandomWalk<Velocity, float>{0.1f}),
    Emrys::RandomWalk<Speed>{0.1}
);
#endif

#if defined(COMPOSITION_ARGUMENT_MISSING)  // static_assert: ProcessModel.h: the blockwise model was not given this
                                           // named
[[maybe_unused]] auto const & noise = Emrys::blockwise(Emrys::Constant<Position>{}, Emrys::Constant<Velocity>{})
                                          .namedArgument<Emrys::internal::NamedArgumentKind::continuousNoise>();
#endif

#if defined(FIXED_STEP_NOT_A_MODEL)  // static_assert: ProcessModel.h: a fixed-step model is a process model taken
[[maybe_unused]] constexpr auto size = sizeof(Emrys::FixedStepModel<State, int>);
#endif

#if defined(FIXED_STEP_BOUND_TO_DYNAMIC_SPACE)  // static_assert: ProcessModel.h: binds to a fixed-size state space
[[maybe_unused]] auto const model = Emrys::processModel(
    Emrys::affine(Eigen::MatrixXd::Identity(4, 4)),
    Emrys::additiveNoise(Eigen::MatrixXd::Identity(4, 4))
);
[[maybe_unused]] Emrys::FixedStepModel<Emrys::Linear<Eigen::Dynamic>, std::remove_cvref_t<decltype(model)>> const
    bound = Emrys::fixedStep(model, 1.0);
#endif

#if defined(FIXED_STEP_NOISE_NOT_HELD)  // static_assert: ProcessModel.h: the model holds no process noise to read
[[maybe_unused]] void
readNoise()
{
    makeFixed().noise();
}
#endif

#if defined(FIXED_STEP_TRANSITION_NOT_HELD)  // static_assert: ProcessModel.h: the model holds no transition to read
[[maybe_unused]] void
readTransition()
{
    makeFixed().transition();
}
#endif

#if defined(FIXED_STEP_CACHES_OVER_DYNAMIC_SPACE)  // static_assert: ProcessModel.h: has no space to compute a cache
[[maybe_unused]] auto const model = Emrys::processModel(
    Emrys::affine(Eigen::MatrixXd::Identity(4, 4)),
    Emrys::additiveNoise(Eigen::MatrixXd::Identity(4, 4))
);
[[maybe_unused]] auto const bare = Emrys::FixedStepModel{model, Emrys::Linear<Eigen::Dynamic>{4}, 1.0};
[[maybe_unused]] Emrys::FixedStepModel<
    Emrys::Linear<Eigen::Dynamic>,
    std::remove_cvref_t<decltype(model)>,
    methods::Linearized,
    double,
    Emrys::StepCaches::Noise> const held = bare;
#endif

#if defined(FIXED_STEP_OTHER_SPACE)  // static_assert: ProcessModel.h: the model must be over the prior's space
[[maybe_unused]] auto const propagated = Emrys::propagate(
    Emrys::GaussianParams<Swapped>{Swapped{}, Eigen::Vector4d::Zero(), Eigen::Matrix4d::Identity()},
    makeFixed()
);
#endif

#if defined(FIXED_STEP_OTHER_SCALAR)  // static_assert: ProcessModel.h: the model's scalar must be the prior's
[[maybe_unused]] auto const propagated = Emrys::propagate(
    Emrys::GaussianParams<State, float>{State{}, Eigen::Vector4f::Zero(), Eigen::Matrix4f::Identity()},
    makeFixed()
);
#endif

#if defined(SQUARE_ROOT_FIXED_STEP_OTHER_SPACE)  // static_assert: FormSteps.h: the model must be over the state's space
[[maybe_unused]] void
squareRootOtherSpace()
{
    auto filter = Emrys::SqrtKalmanFilter{
        makeFixed(),
        Emrys::SqrtGaussianParams<Swapped>{Swapped{}, Eigen::Vector4d::Zero(), Eigen::Matrix4d::Identity()}
    };
    [[maybe_unused]] auto const propagated = filter.propagate();
}
#endif

#if defined(SQUARE_ROOT_FIXED_STEP_OTHER_SCALAR)  // static_assert: FormSteps.h: the model's scalar must be the state's
[[maybe_unused]] void
squareRootOtherScalar()
{
    auto filter = Emrys::SqrtKalmanFilter{
        makeFixed(),
        Emrys::SqrtGaussianParams<State, float>{State{}, Eigen::Vector4f::Zero(), Eigen::Matrix4f::Identity()}
    };
    [[maybe_unused]] auto const propagated = filter.propagate();
}
#endif

#if defined(UD_FIXED_STEP_OTHER_SPACE)  // static_assert: UdSteps.h: the model must be over the state's space
[[maybe_unused]] void
udOtherSpace()
{
    auto filter = Emrys::UdKalmanFilter{makeFixed(), Emrys::UdGaussianParams<Swapped>{Swapped{}}};
    [[maybe_unused]] auto const propagated = filter.propagate();
}
#endif

#if defined(UD_FIXED_STEP_OTHER_SCALAR)  // static_assert: UdSteps.h: the model's scalar must be the state's
[[maybe_unused]] void
udOtherScalar()
{
    auto filter = Emrys::UdKalmanFilter{makeFixed(), Emrys::UdGaussianParams<State, float>{State{}}};
    [[maybe_unused]] auto const propagated = filter.propagate();
}
#endif

#if defined(SWITCHING_FIXED_AND_NOT)  // static_assert: SwitchingModel.h: a switching model's process models are all
[[maybe_unused]] auto const switching = Emrys::SwitchingModel{
    Emrys::MarkovChain<Maneuver>::persistent(0.9),
    Emrys::byMode<Maneuver>(Emrys::when<Cruise>(makeFixed()), Emrys::when<Turn>(makeModel()))
};
#endif

#if defined(SWITCHING_PER_STEP_CHAIN)  // static_assert: SwitchingModel.h: a MarkovChain moves the mode one step
// A MarkovChain moves the mode one step of the chain whatever the time step that moves the models.
[[maybe_unused]] auto const switching = Emrys::SwitchingModel{
    Emrys::MarkovChain<Maneuver>::persistent(0.9),
    Emrys::byMode<Maneuver>(Emrys::when<Cruise>(makeModel()), Emrys::when<Turn>(makeModel()))
};
#endif

#if defined(SWITCHING_AXIS_MISSING)  // static_assert: SwitchingModel.h: a process model by mode axis, byMode<Axis>(),
                                     // chooses
[[maybe_unused]] auto const switching = Emrys::SwitchingModel{
    Emrys::ContinuousTimeMarkovChain<Maneuver>::persistent(0.1),
    Emrys::byMode<Sensor>(Emrys::when<Inlier>(makeModel()), Emrys::when<Outlier>(makeModel()))
};
#endif

#if defined(SWITCHING_SAME_AXIS_TWICE)  // static_assert: SwitchingModel.h: a process model chosen by a mode axis
                                        // chooses
[[maybe_unused]] auto const switching = Emrys::SwitchingModel{
    Emrys::ContinuousTimeMarkovChain<Maneuver>::persistent(0.1),
    Emrys::byMode<Maneuver>(
        Emrys::when<Cruise>(Emrys::byMode<Maneuver>(Emrys::when<Cruise>(makeModel()), Emrys::when<Turn>(makeModel()))),
        Emrys::when<Turn>(makeModel())
    )
};
#endif

#if defined(SWITCHING_WEIGHTED)  // static_assert: SwitchingModel.h: a process model per value of a mode axis takes no
                                 // weight
[[maybe_unused]] auto const switching = Emrys::SwitchingModel{
    Emrys::ContinuousTimeMarkovChain<Maneuver>::persistent(0.1),
    Emrys::byMode<Maneuver>(Emrys::when<Cruise>(makeModel()).weight(0.5), Emrys::when<Turn>(makeModel()).weight(0.5))
};
#endif

#if defined(WITH_METHOD_FIXED_STEP)  // static_assert: SwitchingModel.h: a fixed-step model carries its own method
// A fixed-step model takes its method from fixedStep() or its constructor, not from withMethod().
[[maybe_unused]] auto const model = Emrys::withMethod(makeFixed(), methods::unscented());
#endif

// Consistency monitors.

#if defined(NIS_WINDOW_EMPTY)  // static_assert: Consistency.h: a window holds at least one statistic
[[maybe_unused]] auto const monitor = Emrys::NisMonitor<0>{};
#endif

#if defined(NIS_WINDOW_BOUND)  // static_assert: Consistency.h: a window's bound is positive, and a fixed window is its
[[maybe_unused]] auto const monitor = Emrys::NisMonitor<5, 6>{};
#endif

#if defined(NIS_CUMULATIVE_BOUND)  // static_assert: Consistency.h: a cumulative window has no bound
[[maybe_unused]] auto const monitor = Emrys::NisMonitor<Emrys::Cumulative, 5>{};
#endif

#if defined(NEES_CUMULATIVE_BOUND)  // static_assert: Consistency.h: a cumulative window has no bound
[[maybe_unused]] auto const monitor = Emrys::NeesMonitor<Emrys::Cumulative, 5>{};
#endif

#if defined(WHITENESS_NO_LAGS)  // static_assert: Consistency.h: a whiteness test runs over at least one lag
[[maybe_unused]] auto const monitor = Emrys::WhitenessMonitor<Emrys::Linear<2>, 0>{};
#endif

// Measurement models and their observations.

#if defined(OBSERVATION_OF_NO_MODEL)  // static_assert: MeasurementModel.h: an observation is of a model
[[maybe_unused]] constexpr auto size = sizeof(Emrys::Observed<Emrys::methods::Linearized, int, Eigen::Vector2d>);
#endif

#if defined(MODEL_AFFINE_WITHOUT_READS)  // static_assert: MeasurementModel.h: affine() names items of reads()
[[maybe_unused]] auto const model =
    Emrys::measurementModel(readPosition, Emrys::affine(Emrys::path<Position>), Emrys::additiveNoise(makeNoise()));
#endif

#if defined(MODEL_CONTINUOUS_NOISE)  // static_assert: MeasurementModel.h: continuousNoise() is a process model's
[[maybe_unused]] auto const model =
    Emrys::measurementModel(positionOf, Emrys::reads(Emrys::path<Position>), Emrys::continuousNoise(0.1));
#endif

#if defined(NOISE_COVARIANCE_SIZE)  // static_assert: NamedArguments.h: additiveNoise(R) is over the output's
[[maybe_unused]] auto const updated = Emrys::update(
    makeInitial(),
    Emrys::observe(
        Emrys::methods::linearized(),
        Emrys::measurementModel(
            positionOf,
            Emrys::reads(Emrys::path<Position>),
            Emrys::additiveNoise(Eigen::Matrix3d{Eigen::Matrix3d::Identity()})
        ),
        Eigen::Vector2d::Zero()
    )
);
#endif

#if defined(NOISE_COVARIANCE_ON_EACH_UNREPEATED)  // static_assert: NamedArguments.h: onEach<Path>(R) in additiveNoise()
[[maybe_unused]] auto const updated = Emrys::update(
    makeInitial(),
    Emrys::observe(
        Emrys::methods::linearized(),
        Emrys::measurementModel(
            Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d{Eigen::Matrix2d::Identity()})),
            Emrys::additiveNoise(Emrys::onEach<>(Eigen::Matrix2d{Eigen::Matrix2d::Identity()}))
        ),
        Eigen::Vector2d::Zero()
    )
);
#endif

#if defined(LIKELIHOOD_MODEL_WITHOUT_G)  // static_assert: MeasurementModel.h: a measurement model without a function is
[[maybe_unused]] auto const model = Emrys::measurementModel(Emrys::reads(Emrys::path<Position>));
#endif

#if defined(LIKELIHOOD_MODEL_WITH_NOISE)  // static_assert: MeasurementModel.h: a measurement model known by its
[[maybe_unused]] auto const model = Emrys::measurementModel(
    Emrys::reads(Emrys::path<Position>),
    Emrys::logLikelihood(laplace),
    Emrys::additiveNoise(makeNoise())
);
#endif

#if defined(ARGUMENT_NOT_AN_INPUT)  // static_assert: MeasurementModel.h: an argument after the observation is an
[[maybe_unused]] auto const fix =
    Emrys::observe(Emrys::methods::linearized(), makeFixModel(), Eigen::Vector2d::Zero(), 3);
#endif

#if defined(INPUT_UNTAGGED)  // static_assert: MeasurementModel.h: an uncertain input is named by the tag of its space
[[maybe_unused]] auto const fix =
    Emrys::observe(Emrys::methods::linearized(), makeFixModel(), Eigen::Vector2d::Zero(), makeNoise());
#endif

#if defined(FORM_TWICE)  // static_assert: MeasurementModel.h: give the covariance update form once
[[maybe_unused]] auto const fix = Emrys::observe(
    Emrys::methods::linearized(),
    makeFixModel(),
    Eigen::Vector2d::Zero(),
    Emrys::updates::joseph(),
    Emrys::updates::symmetric()
);
#endif

#if defined(REPAIR_TWICE)  // static_assert: MeasurementModel.h: give the repair of the innovation covariance once
[[maybe_unused]] auto const fix = Emrys::observe(
    Emrys::methods::linearized(),
    makeFixModel(),
    Eigen::Vector2d::Zero(),
    Emrys::roots::ridge(),
    Emrys::roots::ridge()
);
#endif

#if defined(INPUT_TAG_TWICE)  // static_assert: MeasurementModel.h: two inputs of the call have one tag
[[maybe_unused]] auto const fix = Emrys::observe(
    Emrys::methods::linearized(),
    makeOffsetModel(),
    Eigen::Vector2d::Zero(),
    makeOffset(),
    Emrys::sure<Offset>(Eigen::Vector2d::Zero())
);
#endif

#if defined(KALMAN_UPDATE_WITHOUT_METHOD)  // static_assert: Measurement.h: a Kalman update pushes the prior through the
[[maybe_unused]] auto const updated =
    Emrys::update(makeInitial(), Emrys::observe(makeFixModel(), Eigen::Vector2d::Zero()));
#endif

#if defined(KALMAN_UPDATE_OF_LIKELIHOOD_MODEL)  // static_assert: Measurement.h: a Kalman update needs the model's
[[maybe_unused]] auto const updated = Emrys::update(
    makeInitial(),
    Emrys::observe(Emrys::methods::linearized(), makeLikelihoodModel(), Eigen::Vector2d::Zero())
);
#endif

#if defined(SQUARE_ROOT_UPDATE_WITHOUT_METHOD)  // static_assert: FormSteps.h: a Kalman update pushes the prior through
[[maybe_unused]] void
squareRootWithoutMethod()
{
    auto filter = Emrys::SqrtKalmanFilter{
        makeModel(),
        Emrys::SqrtGaussianParams<State>{State{}, Eigen::Vector4d::Zero(), Eigen::Matrix4d::Identity()}
    };
    [[maybe_unused]] auto const updated = filter.update(Emrys::observe(makeFixModel(), Eigen::Vector2d::Zero()));
}
#endif

#if defined(UD_UPDATE_WITHOUT_METHOD)  // static_assert: UdSteps.h: a Kalman update pushes the prior through
[[maybe_unused]] void
udWithoutMethod()
{
    auto filter = Emrys::UdKalmanFilter{makeModel(), Emrys::UdGaussianParams<State>{State{}}};
    [[maybe_unused]] auto const updated = filter.update(Emrys::observe(makeFixModel(), Eigen::Vector2d::Zero()));
}
#endif

#if defined(SQUARE_ROOT_PROPAGATE_ITERATED)  // static_assert: Transform.h: Iterated is a measurement update's method
[[maybe_unused]] void
squareRootPropagateIterated()
{
    auto state = Emrys::SqrtGaussianParams<State>{State{}, Eigen::Vector4d::Zero(), Eigen::Matrix4d::Identity()};
    [[maybe_unused]] auto const propagated =
        Emrys::internal::propagateInPlace(methods::iterated(), state, makeModel(), 1.0);
}
#endif

#if defined(READS_NO_STATE_BLOCK)  // static_assert: ResolvedReads.h: a model reads at least one block of the state
[[maybe_unused]] auto const updated = Emrys::update(
    makeInitial(),
    Emrys::observe(
        Emrys::methods::linearized(),
        Emrys::measurementModel(
            []<typename T>(auto const & inSpace, auto const &, auto const & x) {
                return Eigen::Matrix<T, 2, 1>{Emrys::block<Offset>(inSpace, x)};
            },
            Emrys::reads(Emrys::path<Offset>)
        ),
        Eigen::Vector2d::Zero(),
        makeOffset()
    )
);
#endif

#if defined(READS_PATH_NOT_IN_STATE)  // static_assert: ResolvedReads.h: an item of reads() that names no block of
[[maybe_unused]] auto const updated = Emrys::update(
    makeInitial(),
    Emrys::observe(
        Emrys::methods::linearized(),
        Emrys::measurementModel(positionOf, Emrys::reads(Emrys::path<Position>, Emrys::path<Maneuver, Heading>)),
        Eigen::Vector2d::Zero()
    )
);
#endif

#if defined(READS_INPUT_NOT_GIVEN)  // static_assert: ResolvedReads.h: the model reads an input that the state lacks
[[maybe_unused]] auto const updated = Emrys::update(
    makeInitial(),
    Emrys::observe(Emrys::methods::linearized(), makeOffsetModel(), Eigen::Vector2d::Zero())
);
#endif

#if defined(INPUT_NOT_READ)  // static_assert: ResolvedReads.h: the call was given an input the model does not read
[[maybe_unused]] auto const updated = Emrys::update(
    makeInitial(),
    Emrys::observe(Emrys::methods::linearized(), makeFixModel(), Eigen::Vector2d::Zero(), makeOffset())
);
#endif

#if defined(FUNCTION_RETURNS_MATRIX)  // static_assert: MeasurementReads.h: a measurement model's function returns a
[[maybe_unused]] auto const updated = Emrys::update(
    makeInitial(),
    Emrys::observe(
        Emrys::methods::unscented(),
        Emrys::measurementModel(
            []<typename T>(auto const & inSpace, auto const &, auto const & x) {
                auto const p = Emrys::block<Position>(inSpace, x);
                return Eigen::Matrix<T, 2, 2>{p * p.transpose()};
            },
            Emrys::reads(Emrys::path<Position>)
        ),
        Eigen::Vector2d::Zero()
    )
);
#endif

// A function that returns a scalar as an expression of automatic-differentiation scalars, which refers
// to the function's own temporaries, is refused: it returns T{...}, its input's scalar, or a vector.
#if defined(FUNCTION_RETURNS_EXPRESSION)  // static_assert: TransformArgs.h: a function that returns a scalar returns
[[maybe_unused]] auto const updated = Emrys::update(
    makeInitial(),
    Emrys::observe(
        Emrys::methods::linearized(),
        Emrys::measurementModel(
            [](auto const & inSpace, auto const &, auto const & x) {
                return Emrys::block<Position>(inSpace, x).norm() + Emrys::block<Position>(inSpace, x)(0);
            },
            Emrys::reads(Emrys::path<Position>),
            Emrys::additiveNoise(
                Emrys::GaussianParams<Emrys::Linear<1>>{
                    Eigen::Matrix<double, 1, 1>::Zero(),
                    Eigen::Matrix<double, 1, 1>::Identity()
                }
            )
        ),
        Eigen::Matrix<double, 1, 1>::Zero()
    )
);
#endif

#if defined(FUNCTION_RETURNS_DYNAMIC_ROWS)  // static_assert: MeasurementReads.h: a function that returns a vector of
[[maybe_unused]] auto const updated = Emrys::update(
    makeInitial(),
    Emrys::observe(
        Emrys::methods::unscented(),
        Emrys::measurementModel(
            []<typename T>(auto const & inSpace, auto const &, auto const & x) {
                return Eigen::Matrix<T, Eigen::Dynamic, 1>{Emrys::block<Position>(inSpace, x)};
            },
            Emrys::reads(Emrys::path<Position>)
        ),
        Eigen::Vector2d::Zero()
    )
);
#endif

#if defined(LIKELIHOOD_WITHOUT_NOISE)  // static_assert: Likelihood.h: a measurement model with no additive noise has
[[maybe_unused]] auto const weights = Emrys::logLikelihoods(
    Emrys::observe(Emrys::measurementModel(positionOf, Emrys::reads(Emrys::path<Position>)), Eigen::Vector2d::Zero()),
    State{},
    Eigen::Matrix4d::Zero()
);
#endif

#if defined(LIKELIHOOD_INPUT_NOT_AFFINE)  // static_assert: Likelihood.h: the likelihood at a point of noise that
[[maybe_unused]] auto const weights = Emrys::logLikelihoods(
    Emrys::observe(
        Emrys::measurementModel(
            offsetPosition,
            Emrys::reads(Emrys::path<Position>, Emrys::path<Offset>),
            Emrys::additiveNoise(makeNoise())
        ),
        Eigen::Vector2d::Zero(),
        makeOffset()
    ),
    State{},
    Eigen::Matrix4d::Zero()
);
#endif

#if defined(SIMULATE_LIKELIHOOD_MODEL)  // static_assert: Simulation.h: a measurement model known by its likelihood
[[maybe_unused]] void
simulateLikelihoodModel()
{
    auto rng = std::mt19937_64{1};
    [[maybe_unused]] auto const drawn = Emrys::simulate(State{}, Eigen::Vector4d::Zero(), makeLikelihoodModel(), rng);
}
#endif

#if defined(SQUARE_ROOT_MIXTURE_NOISE)  // static_assert: FormSteps.h: a square-root or information form takes
[[maybe_unused]] void
squareRootMixtureNoise()
{
    auto filter = Emrys::SqrtKalmanFilter{
        makeModel(),
        Emrys::SqrtGaussianParams<State>{State{}, Eigen::Vector4d::Zero(), Eigen::Matrix4d::Identity()}
    };
    auto const fix = Emrys::observe(
        Emrys::methods::linearized(),
        Emrys::measurementModel(
            positionOf,
            Emrys::reads(Emrys::path<Position>),
            Emrys::additiveNoise(makeMixtureNoise())
        ),
        Eigen::Vector2d::Zero()
    );
    [[maybe_unused]] auto const updated = filter.update(fix);
}
#endif

#if defined(SQUARE_ROOT_REPAIR)  // static_assert: FormSteps.h: repairing the innovation covariance is the covariance
[[maybe_unused]] void
squareRootRepair()
{
    auto filter = Emrys::SqrtKalmanFilter{
        makeModel(),
        Emrys::SqrtGaussianParams<State>{State{}, Eigen::Vector4d::Zero(), Eigen::Matrix4d::Identity()}
    };
    auto const fix =
        Emrys::observe(Emrys::methods::linearized(), makeFixModel(), Eigen::Vector2d::Zero(), Emrys::roots::ridge());
    [[maybe_unused]] auto const updated = filter.update(fix);
}
#endif

#if defined(UD_REPAIR)  // static_assert: UdSteps.h: repairing the innovation covariance is the covariance
[[maybe_unused]] void
udRepair()
{
    auto filter = Emrys::UdKalmanFilter{makeModel(), Emrys::UdGaussianParams<State>{State{}}};
    auto const fix =
        Emrys::observe(Emrys::methods::linearized(), makeFixModel(), Eigen::Vector2d::Zero(), Emrys::roots::ridge());
    [[maybe_unused]] auto const updated = filter.update(fix);
}
#endif

#if defined(COVARIANCE_CARLSON)  // static_assert: Condition.h: updates::carlson() is the square-root form's
[[maybe_unused]] void
covarianceCarlson()
{
    auto filter = Emrys::KalmanFilter{
        makeModel(),
        Emrys::GaussianParams<State>{State{}, Eigen::Vector4d::Zero(), Eigen::Matrix4d::Identity()}
    };
    auto const fix = Emrys::observe(
        Emrys::methods::linearized(),
        makeFixModel(),
        Eigen::Vector2d::Zero(),
        Emrys::updates::carlson()
    );
    [[maybe_unused]] auto const updated = filter.update(fix);
}
#endif

#if defined(UD_CARLSON)  // static_assert: Condition.h: updates::carlson() is the square-root form's
[[maybe_unused]] void
udCarlson()
{
    auto filter = Emrys::UdKalmanFilter{makeModel(), Emrys::UdGaussianParams<State>{State{}}};
    auto const fix = Emrys::observe(
        Emrys::methods::linearized(),
        makeFixModel(),
        Eigen::Vector2d::Zero(),
        Emrys::updates::carlson()
    );
    [[maybe_unused]] auto const updated = filter.update(fix);
}
#endif

#if defined(INFO_CARLSON)  // static_assert: Condition.h: updates::carlson() is the square-root form's
[[maybe_unused]] void
infoCarlson()
{
    auto filter = Emrys::InfoFilter{
        makeModel(),
        Emrys::toInfo(Emrys::GaussianParams<State>{State{}, Eigen::Vector4d::Zero(), Eigen::Matrix4d::Identity()})
            .value()
    };
    auto const fix = Emrys::observe(
        Emrys::methods::linearized(),
        makeFixModel(),
        Eigen::Vector2d::Zero(),
        Emrys::updates::carlson()
    );
    [[maybe_unused]] auto const updated = filter.update(fix);
}
#endif

#if defined(SQRT_INFO_CARLSON)  // static_assert: Condition.h: updates::carlson() is the square-root form's
[[maybe_unused]] void
sqrtInfoCarlson()
{
    auto filter = Emrys::SqrtInfoFilter{
        makeModel(),
        Emrys::toSqrtInfo(Emrys::GaussianParams<State>{State{}, Eigen::Vector4d::Zero(), Eigen::Matrix4d::Identity()})
            .value()
    };
    auto const fix = Emrys::observe(
        Emrys::methods::linearized(),
        makeFixModel(),
        Eigen::Vector2d::Zero(),
        Emrys::updates::carlson()
    );
    [[maybe_unused]] auto const updated = filter.update(fix);
}
#endif

#if defined(LINEAR_MODEL_PLUS)  // static_assert: MeasurementModel.h: a linear measurement model reads blocks with no
[[maybe_unused]] auto const linearUpdate = Emrys::update(
    Emrys::GaussianParams<Attitude>{Attitude{}, Eigen::Vector4d{0.0, 0.0, 0.0, 1.0}, Eigen::Matrix3d::Identity()},
    Emrys::observe(
        Emrys::methods::linearized(),
        Emrys::measurementModel(
            Emrys::affine(Emrys::on<Attitude>(Eigen::Matrix<double, 2, 4>{Eigen::Matrix<double, 2, 4>::Zero()})),
            Emrys::additiveNoise(makeNoise())
        ),
        Eigen::Vector2d::Zero()
    )
);
#endif

#if defined(LINEAR_MODEL_COLUMNS)  // static_assert: MeasurementModel.h: a linear measurement model's matrix must have
[[maybe_unused]] auto const linearUpdate = Emrys::update(
    makeInitial(),
    Emrys::observe(
        Emrys::methods::linearized(),
        Emrys::measurementModel(
            Emrys::affine(Eigen::Matrix<double, 2, 3>{Eigen::Matrix<double, 2, 3>::Zero()}),
            Emrys::additiveNoise(makeNoise())
        ),
        Eigen::Vector2d::Zero()
    )
);
#endif

// What measurementModel() checks before the model meets a state ([sensors]): the
// count of a function's parameters where its type gives it, and the noise's rows against an output
// space known without the state. None of these cases updates anything.

#if defined(MODEL_FUNCTION_ARITY)  // static_assert: MeasurementModel.h: a measurement model's function takes one to
                                   // three arguments
[[maybe_unused]] auto const model = Emrys::measurementModel(
    [](Eigen::Vector2d const & x, double, double, double) {
        return x;
    },
    Emrys::reads(Emrys::path<Position>),
    Emrys::additiveNoise(makeNoise())
);
#endif

#if defined(MODEL_NOISE_SIZE_WRITES)  // static_assert: MeasurementModel.h: a measurement model's additive noise has a
                                      // row for each difference coordinate of the output space
[[maybe_unused]] auto const model = Emrys::measurementModel(
    positionOf,
    Emrys::reads(Emrys::path<Position>),
    Emrys::writes(Emrys::path<Fix>),
    Emrys::additiveNoise(Emrys::GaussianParams<Emrys::Linear<3>>{Eigen::Vector3d::Zero(), Eigen::Matrix3d::Identity()})
);
#endif

#if defined(MODEL_NOISE_SIZE_PLACED)  // static_assert: MeasurementModel.h: a measurement model's additive noise has a
                                      // row for each difference coordinate of the output space
[[maybe_unused]] auto const model = Emrys::measurementModel(
    positionOf,
    Emrys::reads(Emrys::path<Position>),
    Emrys::writes(Emrys::path<Fix>),
    Emrys::additiveNoise(Emrys::on<Fix>(Eigen::Matrix3d::Identity()))
);
#endif

#if defined(MODEL_NOISE_SIZE_EACH)  // static_assert: MeasurementModel.h: a measurement model's additive noise has a
                                    // row for each difference coordinate of the output space
[[maybe_unused]] auto const model = Emrys::measurementModel(
    positionOf,
    Emrys::reads(Emrys::path<Position>),
    Emrys::writes(Emrys::path<Fixes>),
    Emrys::additiveNoise(Emrys::onEach<Fixes>(Eigen::Matrix3d::Identity()))
);
#endif

#if defined(MODEL_NOISE_SIZE_MATRIX)  // static_assert: MeasurementModel.h: a measurement model's additive noise has a
                                      // row for each difference coordinate of the output space
[[maybe_unused]] auto const model = Emrys::measurementModel(
    Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
    Emrys::additiveNoise(Emrys::GaussianParams<Emrys::Linear<3>>{Eigen::Vector3d::Zero(), Eigen::Matrix3d::Identity()})
);
#endif

// A generic function in no form whose output space comes from its result fails at the update with
// callForm()'s message, not with one about the output space (Q10).
#if defined(FUNCTION_IN_NO_FORM_INFERRED)  // static_assert: Methods.h: a model's function takes h(x), h(inSpace, x), or
                                           // h(inSpace, outSpace, x)
[[maybe_unused]] auto const updated = Emrys::update(
    makeInitial(),
    Emrys::observe(
        Emrys::methods::unscented(),
        Emrys::measurementModel(
            [](auto const &, auto const &, auto const &, auto const &) {
                return Eigen::Vector2d{Eigen::Vector2d::Zero()};
            },
            Emrys::reads(Emrys::path<Position>)
        ),
        Eigen::Vector2d::Zero()
    )
);
#endif

// The posterior Cramer-Rao bound.

#if defined(BOUND_UNCERTAIN_INPUT)  // static_assert: CramerRao.h: noise that the transition density of the bound
[[maybe_unused]] void
boundUncertainInput()
{
    auto bound = Emrys::PosteriorCramerRaoBound<State>::create(makeInitial()).value();
    Eigen::Matrix<double, 4, 3> const truths = Eigen::Matrix<double, 4, 3>::Zero();
    [[maybe_unused]] auto const propagated = bound.propagate(makeModel(), truths, 1.0, makeNoise());
}
#endif

#if defined(BOUND_UNCERTAIN_MEASUREMENT_INPUT)  // static_assert: CramerRao.h: noise that the measurement density
[[maybe_unused]] void
boundUncertainMeasurementInput()
{
    auto bound = Emrys::PosteriorCramerRaoBound<State>::create(makeInitial()).value();
    Eigen::Matrix<double, 4, 3> const truths = Eigen::Matrix<double, 4, 3>::Zero();
    [[maybe_unused]] auto const updated = bound.update(truths, makeOffsetModel(), makeOffset());
}
#endif

#if defined(BOUND_MIXTURE_NOISE)  // static_assert: CramerRao.h: the bound takes a measurement model with additive
[[maybe_unused]] void
boundMixtureNoise()
{
    auto bound = Emrys::PosteriorCramerRaoBound<State>::create(makeInitial()).value();
    Eigen::Matrix<double, 4, 3> const truths = Eigen::Matrix<double, 4, 3>::Zero();
    [[maybe_unused]] auto const updated = bound.update(
        truths,
        Emrys::measurementModel(
            positionOf,
            Emrys::reads(Emrys::path<Position>),
            Emrys::additiveNoise(makeMixtureNoise())
        )
    );
}
#endif

// Measurement spaces computed from the state's space.

struct Landmark : Emrys::Linear<2>
{};

struct Landmarks : Emrys::Repeated<Landmark, 4>
{
    using Repeated::Repeated;
};

struct Ranges : Emrys::Repeated<Emrys::Linear<1>, 4>
{
    using Repeated::Repeated;
};

using Map = Emrys::Composite<Position, Landmarks>;

[[maybe_unused]] Emrys::GaussianParams<Map>
makeMap()
{
    auto const space = Map{Position{}, Landmarks{Landmark{}, 1}};
    return {space, Eigen::Vector4d::Zero(), Eigen::Matrix4d::Identity()};
}

#if defined(COUNT_FROM_FIXED_MEASUREMENT)  // static_assert: MeasurementModel.h: CountFrom's measurement space must have
[[maybe_unused]] constexpr auto size = sizeof(Emrys::CountFrom<Landmarks, Emrys::Linear<2>>);
#endif

#if defined(COUNT_FROM_FIXED_BLOCK)  // static_assert: MeasurementModel.h: CountFrom's block of the state must have
[[maybe_unused]] auto const ranges = Emrys::CountFrom<Position, Ranges>{}(Map{});
#endif

#if defined(COUNT_FROM_SMALLER_MEASUREMENT)  // static_assert: MeasurementModel.h: must hold a block per repetition
[[maybe_unused]] auto const ranges = Emrys::CountFrom<Landmarks, Emrys::Repeated<Emrys::Linear<1>, 2>>{}(Map{});
#endif

// Linear models by their columns in affine().

// Updates makeMap() by a model with the columns placed, one measurement of makeNoise() per landmark.
template <typename... Placed>
[[maybe_unused]] void
updateByColumns(Placed... placed)
{
    auto const relative =
        Emrys::measurementModel(Emrys::affine(placed...), Emrys::additiveNoise(Emrys::onEach<>(makeNoise())));
    [[maybe_unused]] auto const updated =
        Emrys::update(makeMap(), Emrys::observe(Emrys::methods::linearized(), relative, Eigen::Vector2d::Zero()));
}

#if defined(COLUMNS_ROWS)  // static_assert: MeasurementModel.h: every block of a model's columns has the rows of one
[[maybe_unused]] auto const model = Emrys::measurementModel(
    Emrys::affine(
        Emrys::on<Position>(Eigen::Matrix2d::Identity()),
        Emrys::on<Velocity>(Eigen::Matrix<double, 3, 2>{Eigen::Matrix<double, 3, 2>::Zero()})
    ),
    Emrys::additiveNoise(makeNoise())
);
#endif

// The same, into the output space given.
template <typename Space, typename... Placed>
[[maybe_unused]] void
updateByColumnsInto(Space const & space, Placed... placed)
{
    auto const relative = Emrys::measurementModel(
        Emrys::affine(placed...),
        Emrys::outputSpace(space),
        Emrys::additiveNoise(Emrys::onEach<>(makeNoise()))
    );
    [[maybe_unused]] auto const updated =
        Emrys::update(makeMap(), Emrys::observe(Emrys::methods::linearized(), relative, Eigen::Vector2d::Zero()));
}

#if defined(COLUMNS_EACH_FIXED_BLOCK)  // static_assert: MeasurementModel.h: repeats over a resizable block of the state
[[maybe_unused]] auto const run = (updateByColumns(Emrys::onEach<Position>(Eigen::Matrix2d::Identity())), 0);
#endif

#if defined(COLUMNS_EACH_FIXED_BLOCK_INTO)  // static_assert: MeasurementModel.h: a model's onEach<Path>() names a
                                            // repeated
[[maybe_unused]] auto const run =
    (updateByColumnsInto(
         Emrys::Repeated<Emrys::Linear<2>, 4>{Emrys::Linear<2>{}, 1},
         Emrys::onEach<Position>(Eigen::Matrix2d::Identity())
     ),
     0);
#endif

#if defined(COLUMNS_EACH_COLUMNS)  // static_assert: MeasurementModel.h: a model's onEach<Path>() matrix has a column
[[maybe_unused]] auto const run = (updateByColumns(Emrys::onEach<Landmarks>(Eigen::Matrix<double, 2, 3>::Zero())), 0);
#endif

#if defined(COLUMNS_DYNAMIC_ROWS)  // static_assert: MeasurementModel.h: a model whose columns repeat infers its
[[maybe_unused]] auto const model = Emrys::measurementModel(
    Emrys::affine(Emrys::onEach<Landmarks>(Eigen::MatrixXd::Identity(2, 2))),
    Emrys::additiveNoise(makeNoise())
);
#endif

#if defined(COLUMNS_WITH_READS)  // static_assert: MeasurementModel.h: reads the blocks its affine() names
[[maybe_unused]] auto const model = Emrys::measurementModel(
    Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
    Emrys::reads(Emrys::path<Position>),
    Emrys::additiveNoise(makeNoise())
);
#endif

// A model that misses a block of the state, and marks of temporaries, which would dangle.

#if defined(MODEL_MISSES_A_BLOCK)  // static_assert: ProcessModel.h: the process model must write every coordinate of
[[maybe_unused]] void
modelMissesABlock()
{
    using Wider = Emrys::Composite<Position, Velocity, Speed>;
    auto const prior = Emrys::GaussianParams<Wider>{
        Wider{},
        Eigen::Matrix<double, 5, 1>::Zero(),
        Eigen::Matrix<double, 5, 5>::Identity()
    };
    [[maybe_unused]] auto const propagated = Emrys::propagate(Emrys::methods::linearized(), prior, makeModel(), 1.0);
}
#endif

#if defined(GIVEN_OF_TEMPORARY)  // deleted: Measurement.h: given(Space const & space, Value const && value)
[[maybe_unused]] auto const mark = Emrys::given<Position>(State{}, Eigen::Vector2d{});
#endif

#if defined(WITH_CROSS_OF_TEMPORARY)  // deleted: Transform.h: withCross(Input const && input)
[[maybe_unused]] auto const mark = Emrys::withCross(makeNoise());
#endif

// Second differences (decisions.md [splitting-hooks]).

#if defined(SECOND_DIFFERENCES_OF_TEMPORARY)  // deleted: Transform.h: withSecondDifferences(Input const && input)
[[maybe_unused]] auto const mark = Emrys::withSecondDifferences(makeNoise());
#endif

#if defined(SECOND_DIFFERENCES_CUBATURE)  // static_assert: Transform.h: withSecondDifferences() needs a rule with a
                                          // center
[[maybe_unused]] void
secondDifferencesByCubature()
{
    auto const x = makeNoise();
    [[maybe_unused]] auto const y =
        Emrys::transform(methods::cubature(), readPosition, Emrys::withSecondDifferences(x));
}
#endif

#if defined(SECOND_DIFFERENCES_SIMPLEX)  // static_assert: Transform.h: cubature() has no center and
                                         // sphericalSimplex() no pairs
[[maybe_unused]] void
secondDifferencesBySimplex()
{
    auto const x = makeNoise();
    [[maybe_unused]] auto const y =
        Emrys::transform(methods::sphericalSimplex(), readPosition, Emrys::withSecondDifferences(x));
}
#endif

#if defined(SECOND_DIFFERENCES_EVEN_GAUSS_HERMITE)  // static_assert: Transform.h: gaussHermite() of an odd order
[[maybe_unused]] void
secondDifferencesByEvenGaussHermite()
{
    auto const x = makeNoise();
    [[maybe_unused]] auto const y =
        Emrys::transform(methods::gaussHermite<4>(), readPosition, Emrys::withSecondDifferences(x));
}
#endif

#if defined(SECOND_DIFFERENCES_FACTORED_CUBATURE)  // static_assert: Transform.h: or a point set that declares
                                                   // axisPairs(n, j)
[[maybe_unused]] void
secondDifferencesByFactoredCubature()
{
    auto const position = Emrys::GaussianParams<Position>{Eigen::Vector2d::Zero(), Eigen::Matrix2d::Identity()};
    auto const offset = makeOffset();
    // Affine in the offset, so the points spread over the position alone, by the factored transform.
    auto const model = Emrys::measurementModel(
        sum,
        Emrys::reads(Emrys::path<Position>, Emrys::path<Offset>),
        Emrys::affine(Emrys::path<Offset>)
    );
    [[maybe_unused]] auto const y =
        Emrys::transform(methods::cubature(), model, Emrys::withSecondDifferences(position), offset);
}
#endif

#if defined(SECOND_DIFFERENCES_LINEARIZED)  // static_assert: TransformArgs.h: linearized() and secondOrder() expand
                                            // the function at the mean
[[maybe_unused]] void
secondDifferencesLinearized()
{
    auto const x = makeNoise();
    [[maybe_unused]] auto const y =
        Emrys::transform(methods::linearized(), readPosition, Emrys::withSecondDifferences(x));
}
#endif

#if defined(SECOND_DIFFERENCES_SECOND_ORDER)  // static_assert: TransformArgs.h: linearized() and secondOrder() expand
                                              // the function at the mean
[[maybe_unused]] void
secondDifferencesSecondOrder()
{
    auto const x = makeNoise();
    [[maybe_unused]] auto const y =
        Emrys::transform(methods::secondOrder(), readPosition, Emrys::withSecondDifferences(x));
}
#endif

#if defined(SECOND_DIFFERENCES_ABOUT)  // static_assert: Transform.h: linearizedAbout() takes no input marked by
                                       // withSecondDifferences()
[[maybe_unused]] void
secondDifferencesAbout()
{
    auto const x = makeNoise();
    auto const reference = makeNoise();
    [[maybe_unused]] auto const y = Emrys::transform(
        methods::unscented(),
        readPosition,
        Emrys::linearizedAbout(reference, Emrys::withSecondDifferences(x))
    );
}
#endif

#if defined(MIXED_SECOND_DIFFERENCES_UNFACTORED)  // static_assert: Linearization.h: mixedSecondDifferences() is kept
                                                  // by a transform whose model declares affine()
[[maybe_unused]] void
mixedWithoutAffine()
{
    auto const x = makeNoise();
    auto const y = Emrys::transform(methods::unscented(), readPosition, Emrys::withSecondDifferences(x));
    y.mixedSecondDifferences();
}
#endif

// The Hessians of hessians() and writesHessians() ([splitting-hooks]).

#if defined(HESSIANS_NOT_GENERIC)  // static_assert: Hessians.h: hessians() differentiates f twice automatically
[[maybe_unused]] auto const expansion = Emrys::hessians(
    [](Eigen::Vector2d const & x) {
        return x;
    },
    makeNoise()
);
#endif

#if defined(SECOND_ORDER_NOT_GENERIC)  // static_assert: Transform.h: methods::secondOrder() differentiates f twice
[[maybe_unused]] auto const moved = Emrys::transform(
    Emrys::methods::secondOrder(),
    [](Eigen::Vector2d const & x) {
        return x;
    },
    makeNoise()
);
#endif

#if defined(SECOND_ORDER_SOURCE)  // static_assert: Methods.h: a second-order method's source of Hessians is
[[maybe_unused]] constexpr auto size = sizeof(Emrys::methods::SecondOrder<int>);
#endif

#if defined(DIVIDED_DIFFERENCE_ORDER)  // static_assert: Methods.h: a divided-difference method is of order 1
[[maybe_unused]] constexpr auto size = sizeof(Emrys::methods::DividedDifference<3>);
#endif

#if defined(DIVIDED_DIFFERENCE_INTERVAL)  // static_assert: Methods.h: a divided-difference method's squared interval
[[maybe_unused]] constexpr auto size = sizeof(Emrys::methods::DividedDifference<2, 0.5>);
#endif

#if defined(ITERATED_DIVIDED_DIFFERENCE)  // static_assert: Methods.h: DividedDifference none the library takes
[[maybe_unused]] constexpr auto size = sizeof(Emrys::methods::Iterated<Emrys::methods::DividedDifference<1>>);
#endif

#if defined(HESSIANS_MARKED)  // static_assert: Hessians.h: hessians() takes its inputs unmarked
[[maybe_unused]] void
hessiansOfMarked()
{
    auto const x = makeNoise();
    [[maybe_unused]] auto const expansion = Emrys::hessians(readPosition, Emrys::withCross(x));
}
#endif

#if defined(HESSIANS_LIKELIHOOD_MODEL)  // static_assert: Hessians.h: no function for hessians() to differentiate
[[maybe_unused]] auto const expansion = Emrys::hessians(makeLikelihoodModel(), makePosition());
#endif

#if defined(HESSIANS_ARGUMENT_AFTER_INPUT)  // static_assert: Hessians.h: hessians() takes its named arguments before
[[maybe_unused]] auto const expansion = Emrys::hessians(readPosition, makeNoise(), Emrys::outputSpace(Position{}));
#endif

#if defined(HESSIANS_PROCESS_MODEL)  // static_assert: Hessians.h: hessians() expands a measurement model or a function
[[maybe_unused]] auto const expansion = Emrys::hessians(makeModel(), makeInitial());
#endif

#if defined(HESSIANS_MODEL_WITH_ARGUMENTS)  // static_assert: Hessians.h: hessians() of a model takes the model's own
[[maybe_unused]] auto const expansion = Emrys::hessians(makeFixModel(), Emrys::outputSpace(Position{}), makePosition());
#endif

#if defined(HESSIAN_WITHOUT_WRITES_HESSIANS)  // static_assert: PointOutput.h: hessian(y, k) writes a Hessian into the
                                              // output of a function given writesHessians()
[[maybe_unused]] void
hessianWithoutMark()
{
    auto const model = Emrys::measurementModel(
        [](auto const &, auto const &, auto const & x, auto & y) {
            Emrys::value(y) = x;
            if (Emrys::wantsJacobians(y))
            {
                Emrys::jacobian(y).setIdentity();
            }
            if (Emrys::wantsHessians(y))
            {
                Emrys::hessian(y, 0).setZero();
            }
        },
        Emrys::writesJacobians(),
        Emrys::outputSpace(Emrys::Linear<2>{})
    );
    [[maybe_unused]] auto const y = Emrys::transform(methods::linearized(), model, makeNoise());
}
#endif

#if defined(WRITES_HESSIANS_BATCHED)  // static_assert: NamedArguments.h: writesHessians() is for a function at a point
[[maybe_unused]] auto const model = Emrys::measurementModel(
    [](auto const &, auto const &, auto const &, auto &) {},
    Emrys::batched(),
    Emrys::writesHessians(),
    Emrys::reads(Emrys::path<Position>),
    Emrys::additiveNoise(makeNoise())
);
#endif

#if defined(WRITES_HESSIANS_AFFINE_CONSTANT)  // static_assert: MeasurementModel.h: constant terms in affine() would
                                              // add to
[[maybe_unused]] auto const model = Emrys::measurementModel(
    [](auto const &, auto const &, auto const &, auto &) {},
    Emrys::writesHessians(),
    Emrys::reads(Emrys::path<Position>),
    Emrys::affine(Emrys::on<Velocity>(Eigen::Matrix2d::Identity())),
    Emrys::additiveNoise(makeNoise())
);
#endif

// Steps linearized about a reference.

#if defined(LINEARIZED_ABOUT_TEMPORARY)  // deleted: Transform.h: linearizedAbout(Distribution const && distribution)
[[maybe_unused]] auto const about = Emrys::linearizedAbout(makeNoise());
#endif

#if defined(LINEARIZED_ABOUT_TWICE)  // static_assert: MeasurementModel.h: give the linearizedAbout() reference once
[[maybe_unused]] void
linearizedAboutTwice()
{
    auto const about = makeInitial();
    [[maybe_unused]] auto const fix = Emrys::observe(
        Emrys::methods::linearized(),
        makeFixModel(),
        Eigen::Vector2d::Zero(),
        Emrys::linearizedAbout(about),
        Emrys::linearizedAbout(about)
    );
}
#endif

#if defined(PROPAGATE_REFERENCE_TWICE)  // static_assert: ProcessModel.h: give a propagation's linearizedAbout()
                                        // reference once
[[maybe_unused]] auto const propagated = Emrys::propagate(
    Emrys::methods::linearized(),
    makeInitial(),
    makeModel(),
    1.0,
    Emrys::linearizedAbout(makeInitial().mean()),
    Emrys::linearizedAbout(makeInitial().mean())
);
#endif

#if defined(LINEARIZED_ABOUT_MATRIX)  // static_assert: Transform.h: a point to linearize at is a column vector
[[maybe_unused]] auto const about = Emrys::linearizedAbout(Eigen::Matrix2d{Eigen::Matrix2d::Identity()});
#endif

#if defined(LINEARIZED_ABOUT_KNOWN)  // static_assert: Transform.h: linearizedAbout(reference, input) marks an uncertain
                                     // input
auto const reference = makePosition();
auto const known = Emrys::sure<Position>(Eigen::Vector2d{Eigen::Vector2d::Zero()});
[[maybe_unused]] auto const moved = Emrys::transform(
    Emrys::methods::linearized(),
    sum,
    Emrys::reads(Emrys::path<Position>, Emrys::path<Offset>),
    Emrys::linearizedAbout(reference, known),
    makeOffset()
);
#endif

#if defined(INPUT_OF_TEMPORARY)  // deleted: Transform.h: linearizedAbout(R const & reference, In const && input)
auto const reference = makePosition();
[[maybe_unused]] auto const about = Emrys::linearizedAbout(reference, makePosition());
#endif

#if defined(REFERENCE_OF_TEMPORARY)  // deleted: Transform.h: linearizedAbout(D const && reference, In const & input)
auto const position = makePosition();
[[maybe_unused]] auto const about = Emrys::linearizedAbout(makePosition(), position);
#endif

#if defined(LINEARIZED_INPUT_CROSS_TWICE)  // static_assert: Transform.h: withCross() marks an input once
auto const reference = makePosition();
[[maybe_unused]] auto const about = Emrys::withCross(Emrys::linearizedAbout(reference, Emrys::withCross(reference)));
#endif

#if defined(LINEARIZED_INPUT_TWICE)  // static_assert: Transform.h: transform() linearizes one input about a reference
auto const reference = makePosition();
auto const offset = makeOffset();
[[maybe_unused]] auto const moved = Emrys::transform(
    Emrys::methods::linearized(),
    sum,
    Emrys::reads(Emrys::path<Position>, Emrys::path<Offset>),
    Emrys::linearizedAbout(reference, reference),
    Emrys::linearizedAbout(offset, offset)
);
#endif

#if defined(TRANSFORM_BARE_REFERENCE)  // static_assert: Transform.h: transform() takes linearizedAbout(reference,
                                       // input)
auto const reference = makePosition();
[[maybe_unused]] auto const moved = Emrys::transform(
    Emrys::methods::linearized(),
    sum,
    Emrys::reads(Emrys::path<Position>, Emrys::path<Offset>),
    Emrys::linearizedAbout(reference),
    reference,
    makeOffset()
);
#endif

#if defined(LINEARIZED_ABOUT_OTHER_CROSS)  // static_assert: Transform.h: withCross() may mark only the input that
                                           // linearizedAbout(reference, input) marks
auto const reference = makePosition();
auto const other = makeOffset();
[[maybe_unused]] auto const moved = Emrys::transform(
    Emrys::methods::linearized(),
    sum,
    Emrys::reads(Emrys::path<Position>, Emrys::path<Offset>),
    Emrys::linearizedAbout(reference, reference),
    withCross(other)
);
#endif

#if defined(LINEARIZED_ABOUT_ITERATED)  // static_assert: Transform.h: an Iterated update chooses its own points
[[maybe_unused]] auto const updated = Emrys::update(
    makeInitial(),
    makeFix(Emrys::methods::iterated()),
    Emrys::linearizedAbout(Eigen::Vector4d{Eigen::Vector4d::Zero()})
);
#endif

#if defined(LINEARIZED_ABOUT_OTHER_SPACE)  // static_assert: Transform.h: linearizedAbout() takes a point or a
                                           // distribution
auto const reference = makeNoise();
[[maybe_unused]] auto const updated =
    Emrys::update(makeInitial(), makeFix(Emrys::methods::linearized()), Emrys::linearizedAbout(reference));
#endif

#if defined(LINEARIZED_ABOUT_POINT_FOR_SIGMA_POINTS)  // static_assert: Transform.h: a sigma-point method linearizes
                                                      // over
[[maybe_unused]] auto const updated = Emrys::update(
    makeInitial(),
    makeFix(Emrys::methods::cubature()),
    Emrys::linearizedAbout(Eigen::Vector4d{Eigen::Vector4d::Zero()})
);
#endif

#if defined(LINEARIZED_ABOUT_POINT_FOR_SECOND_ORDER)  // static_assert: Transform.h: a second-order method takes its
                                                      // moments over one
[[maybe_unused]] auto const updatedSecondOrder = Emrys::update(
    makeInitial(),
    makeFix(Emrys::methods::secondOrder()),
    Emrys::linearizedAbout(Eigen::Vector4d{Eigen::Vector4d::Zero()})
);
#endif

#if defined(SPREAD_NOT_A_RULE)  // static_assert: Methods.h: spread() takes a sigma-point rule
[[maybe_unused]] auto const spreadLinearized = methods::spread(methods::linearized(), Emrys::roots::principal());
#endif

#if defined(SPREAD_DIVIDED_DIFFERENCE)  // static_assert: Methods.h: whose points lie along the input's own root
[[maybe_unused]] auto const spreadDifferences =
    methods::spread(methods::dividedDifference<2>(), Emrys::roots::principal());
#endif

#if defined(SPREAD_NOT_AXES)  // static_assert: Methods.h: spread() takes axes
[[maybe_unused]] auto const spreadByRidge = methods::spread(methods::cubature(), Emrys::roots::ridge());
#endif

#if defined(TRANSFORM_AXES_CAN_FAIL)  // static_assert: Methods.h: a transform returns no std::expected
[[maybe_unused]] auto const failingAxes = Emrys::transform(
    methods::spread(methods::cubature(), Emrys::roots::cholesky()),
    [](Eigen::Vector2d const & p) {
        return p;
    },
    Emrys::GaussianParams<Position>{Eigen::Vector2d::Zero(), Eigen::Matrix2d::Identity()}
);
#endif

#if defined(UPDATE_AXES_CAN_FAIL_AFFINE)  // static_assert: MeasurementReads.h: an update spreads by axes that can fail
                                          // only
[[maybe_unused]] auto const failingAxes = Emrys::update(
    makeInitial(),
    Emrys::observe(
        methods::spread(methods::cubature(), Emrys::roots::cholesky()),
        Emrys::measurementModel(
            positionOf,
            Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
            Emrys::affine(Emrys::path<Velocity>),
            Emrys::additiveNoise(makeNoise())
        ),
        Eigen::Vector2d::Zero()
    )
);
#endif

// The named arguments of a model (NamedArguments.h) and the marks on a step's arguments.

struct Ownship : Emrys::Composite<Position, Velocity>
{};

struct Target : Emrys::Composite<Position, Velocity>
{};

#if defined(COMPOSE_SHARED_NAME)  // static_assert: ProcessModel.h: two parts of a blockwise model read different blocks
[[maybe_unused]] auto const model = Emrys::blockwise(
    Emrys::RandomWalk<Emrys::TagPath<Ownship, Position>>{0.1},
    Emrys::RandomWalk<Emrys::TagPath<Target, Position>>{0.1}
);
#endif

#if defined(READS_NOT_A_PATH)  // static_assert: NamedArguments.h: reads() takes paths, path<Tags...> or a tag's value
[[maybe_unused]] auto const r = Emrys::reads(3);
#endif

#if defined(READS_SELECTION_WITHOUT_A_TAG)  // static_assert: NamedArguments.h: the repetitions this item of reads()
// One repetition of a block that repeats a library space, which has no tag to be read under.
struct Untagged : Emrys::Repeated<Emrys::Linear<2>, 4>
{};

[[maybe_unused]] auto const selected = Emrys::reads(Emrys::path<Untagged>[1]);
#endif

#if defined(READS_SHARED_NAME)  // static_assert: NamedArguments.h: two items of reads() share a name
[[maybe_unused]] auto const r = Emrys::reads(Emrys::path<Ownship, Position>, Emrys::path<Target, Position>);
#endif

#if defined(WRITES_NOTHING)  // static_assert: NamedArguments.h: writes() names at least one block
[[maybe_unused]] auto const w = Emrys::writes();
#endif

#if defined(WRITES_A_BLOCK_TWICE)  // static_assert: NamedArguments.h: writes() names each block once
[[maybe_unused]] auto const w = Emrys::writes(Emrys::path<Position>, Position{});
#endif

#if defined(WRITES_SOMETHING_ELSE)  // static_assert: NamedArguments.h: writes() takes paths, path<Tags...> or a tag's
[[maybe_unused]] auto const w = Emrys::writes(Emrys::path<Position>, 3);
#endif

#if defined(WRITES_SELECTION_WITHOUT_A_TAG)  // static_assert: NamedArguments.h: this item of writes() selects have a
struct Bare : Emrys::Repeated<Emrys::Linear<2>, 4>
{};

[[maybe_unused]] auto const w = Emrys::writes(Emrys::path<Bare>[1]);
#endif

#if defined(WRITES_TWO_ITEMS_UNDER_ONE_NAME)  // static_assert: NamedArguments.h: two items of writes() share a name
[[maybe_unused]] auto const w = Emrys::writes(Emrys::path<Fixes>[0], Emrys::path<Fixes>[1]);
#endif

#if defined(MEASUREMENT_WRITES_A_SELECTION)  // static_assert: MeasurementModel.h: a measurement model's writes() names
[[maybe_unused]] auto const m =
    Emrys::measurementModel(positionOf, Emrys::reads(Emrys::path<Position>), Emrys::writes(Emrys::path<Fixes>[1]));
#endif

#if defined(AFFINE_IN_A_PATH)  // static_assert: NamedArguments.h: affine() names an input of the model by the one tag
[[maybe_unused]] auto const a = Emrys::affine(Emrys::path<Ownship, Position>);
#endif

#if defined(AFFINE_IN_AN_INPUT_TWICE)  // static_assert: NamedArguments.h: affine() names each input once
[[maybe_unused]] auto const a = Emrys::affine(Position{}, Emrys::path<Position>);
#endif

#if defined(ADDITIVE_NOISE_NOTHING)  // static_assert: NamedArguments.h: additiveNoise() takes a distribution, or parts
[[maybe_unused]] auto const n = Emrys::additiveNoise();
#endif

#if defined(ADDITIVE_NOISE_UNPLACED_BESIDE_PLACED)  // static_assert: NamedArguments.h: additiveNoise() with no
                                                    // covers
[[maybe_unused]] auto const n = Emrys::additiveNoise(makeNoise(), Emrys::on<Position>(makeNoise()));
#endif

#if defined(ADDITIVE_NOISE_PLACED_MIXTURE)  // static_assert: NamedArguments.h: a mixture is additive noise over the
[[maybe_unused]] auto const n = Emrys::additiveNoise(Emrys::on<Position>(makeMixtureNoise()));
#endif

#if defined(CONTINUOUS_NOISE_NOTHING)  // static_assert: NamedArguments.h: continuousNoise() takes a spectral density
[[maybe_unused]] auto const q = Emrys::continuousNoise();
#endif

#if defined(CONTINUOUS_NOISE_UNPLACED_BESIDE_PLACED)  // static_assert: NamedArguments.h: continuousNoise() with no
[[maybe_unused]] auto const q = Emrys::continuousNoise(0.1, Emrys::on<Position>(0.2));
#endif

#if defined(OUTPUT_SPACE_OF_OTHER)  // static_assert: NamedArguments.h: a model's outputSpace() function takes
[[maybe_unused]] auto const space = Emrys::outputSpace([](int) {
                                        return Pose{};
                                    }).in(State{});
#endif

#if defined(OUTPUT_SPACE_RETURNS_NO_SPACE)  // static_assert: NamedArguments.h: a model's outputSpace() function returns
[[maybe_unused]] auto const space = Emrys::outputSpace([](State const &) {
                                        return 1;
                                    }).in(State{});
#endif

#if defined(NOT_A_NAMED_ARGUMENT)  // static_assert: NamedArguments.h: a model takes its function and then its named
[[maybe_unused]] constexpr auto size = sizeof(Emrys::internal::NamedArgumentSet<int>);
#endif

#if defined(NAMED_ARGUMENT_TWICE)  // static_assert: NamedArguments.h: a model takes each named argument at most once
[[maybe_unused]] constexpr auto size =
    sizeof(Emrys::internal::NamedArgumentSet<decltype(Emrys::writes(Position{})), decltype(Emrys::writes(Velocity{}))>);
#endif

#if defined(NAMED_ARGUMENT_MISSING)  // static_assert: NamedArguments.h: the model was not given this named argument
[[maybe_unused]] auto const & missing = Emrys::internal::NamedArgumentSet<decltype(Emrys::writes(Position{}))>::get<
    Emrys::internal::NamedArgumentKind::reads>(std::tuple{Emrys::writes(Position{})});
#endif

#if defined(READ_NAME_OF_ANOTHER_LEAF)  // static_assert: NamedArguments.h: a name given by on<Name>() in reads() must
[[maybe_unused]] constexpr bool checked =
    Emrys::internal::checkReadNames<decltype(Emrys::reads(Emrys::on<Heading>(Emrys::path<Position>))), State>();
#endif

#if defined(SURE_UNTAGGED)  // static_assert: NamedArguments.h: a sure input is named by a tag
[[maybe_unused]] auto const g = Emrys::sure<Emrys::Linear<2>>(Eigen::Vector2d::Zero());
#endif

#if defined(SURE_MATRIX)  // static_assert: NamedArguments.h: a sure input is a column vector
[[maybe_unused]] auto const g = Emrys::sure<Position>(Eigen::Matrix2d::Identity());
#endif

#if defined(SURE_ROWS)  // static_assert: NamedArguments.h: a sure input's rows do not match its space's dimension
[[maybe_unused]] auto const g = Emrys::sure<Position>(Eigen::Vector3d::Zero());
#endif

// Placement and blockwise model (Placement.h).
struct Vehicle : Emrys::Composite<Position, Velocity>
{};

struct Other : Vehicle
{};

struct Fleet : Emrys::Repeated<Vehicle, 4>
{
    using Repeated::Repeated;
};

struct Force : Emrys::Linear<2>
{};

struct Forces : Emrys::Repeated<Force, 4>
{
    using Repeated::Repeated;
};

struct Range : Emrys::Linear<1>
{};

struct Bearing : Emrys::Linear<1>
{};

struct Many : Emrys::Linear<Eigen::Dynamic, 4>
{};

struct OwnPosition : Emrys::Linear<2>
{};

struct OtherPosition : Emrys::Linear<2>
{};

// A vehicle pushed by a force it reads as an input.
[[maybe_unused]] auto
pushed()
{
    return Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double dt) {
            auto y = Emrys::zeros<T>(outSpace);
            Emrys::block<Position>(outSpace, y) =
                Emrys::block<Position>(inSpace, x) + dt * Emrys::block<Force>(inSpace, x);
            Emrys::block<Velocity>(outSpace, y) = Emrys::block<Velocity>(inSpace, x);
            return y;
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>, Emrys::path<Force>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>)
    );
}

// A measurement of one scalar block from the position.
template <typename Out>
[[maybe_unused]] auto
scalarOf(auto... namedArguments)
{
    return Emrys::measurementModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x) {
            return T{Emrys::block<Position>(inSpace, x).norm()};
        },
        Emrys::reads(Emrys::path<Position>),
        Emrys::writes(Emrys::path<Out>),
        namedArguments...
    );
}

#if defined(ON_RENAME_NOT_A_RENAME)  // static_assert: Placement.h: on<Path>(model, renames...) renames an input
[[maybe_unused]] auto const model = Emrys::on<Ownship>(pushed(), 3);
#endif

#if defined(ON_RENAME_NOT_AN_INPUT)  // static_assert: Placement.h: a rename in on<Path>(model, on<Name>(path<Tag>))
[[maybe_unused]] auto const model = Emrys::on<Ownship>(pushed(), Emrys::on<OwnPosition>(Emrys::path<Position>));
#endif

#if defined(ON_RENAME_OTHER_LEAF)  // static_assert: Placement.h: a renamed input has the same leaf beneath it
[[maybe_unused]] auto const model = Emrys::on<Ownship>(pushed(), Emrys::on<Speed>(Emrys::path<Force>));
#endif

#if defined(ON_WRITES_OUTSIDE)  // static_assert: Placement.h: on<Path>(model) places a model whose writes() are
[[maybe_unused]] auto const model = Emrys::on<Ownship>(Emrys::RandomWalk<Speed>{0.1});
#endif

#if defined(EACH_NOT_REPEATED)  // static_assert: Placement.h: onEach<Path>(model) places a model on a repeated block
[[maybe_unused]] auto const model = Emrys::onEach<Ownship>(pushed());
#endif

#if defined(EACH_RENAME_NOT_A_RENAME)  // static_assert: Placement.h: onEach<Path>(model, renames...) renames an
[[maybe_unused]] auto const model = Emrys::onEach<Fleet>(pushed(), 3);
#endif

#if defined(EACH_RENAME_NOT_AN_INPUT)  // static_assert: Placement.h: a rename in onEach<Path>(model, on<Name>(path
[[maybe_unused]] auto const model = Emrys::onEach<Fleet>(pushed(), Emrys::on<Forces>(Emrys::path<Position>));
#endif

#if defined(EACH_REPEATED_LEAF)  // static_assert: Placement.h: an input renamed to a Repeated tag repeats the leaf
[[maybe_unused]] auto const model = Emrys::onEach<Fleet>(pushed(), Emrys::on<Fleet>(Emrys::path<Force>));
#endif

#if defined(EACH_RESIZABLE_INPUT)  // static_assert: Placement.h: onEach<Path>(model) repeats a model whose input and
[[maybe_unused]] auto const model = Emrys::onEach<Fleet>(Emrys::processModel(
    []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double) {
        auto y = Emrys::zeros<T>(outSpace);
        Emrys::block<Position>(outSpace, y) =
            Emrys::block<Position>(inSpace, x) + Emrys::block<Many>(inSpace, x).template head<2>();
        Emrys::block<Velocity>(outSpace, y) = Emrys::block<Velocity>(inSpace, x);
        return y;
    },
    Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>, Emrys::path<Many>),
    Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>)
));
#endif

// An input that is not Gaussian is drawn only by a particle filter's propagation [sampled-inputs]: a
// propagation that carries a Gaussian, and a measurement, refuse it.

#if defined(PROPAGATE_SAMPLED_INPUT)  // static_assert: ProcessModel.h: an input that is not Gaussian, such as a
[[maybe_unused]] void
propagatesASampledInput()
{
    auto force = Emrys::GaussianMixtureParams<Force>{Force{}};
    force.add(0.0, Eigen::Vector2d::Zero(), Eigen::Matrix2d::Identity());
    auto const density = force.toDensity().value();
    [[maybe_unused]] auto const propagated =
        Emrys::propagate(Emrys::methods::linearized(), makeInitial(), pushed(), 1.0, density);
}
#endif

#if defined(MEASUREMENT_SAMPLED_INPUT)  // static_assert: MeasurementReads.h: an input that is not Gaussian, such as a
[[maybe_unused]] void
observesASampledInput()
{
    auto offset = Emrys::GaussianMixtureParams<Offset>{Offset{}};
    offset.add(0.0, Eigen::Vector2d::Zero(), Eigen::Matrix2d::Identity());
    auto const density = offset.toDensity().value();
    [[maybe_unused]] auto const updated = Emrys::update(
        makeInitial(),
        Emrys::observe(Emrys::methods::linearized(), makeOffsetModel(), Eigen::Vector2d::Zero(), density)
    );
}
#endif

// A transition density is that of a discrete-time model's own noise about its step, so it takes sure
// inputs alone and refuses a model in continuous time [transition-density].

#if defined(TRANSITION_DENSITY_UNCERTAIN_INPUT)  // static_assert: TransitionDensity.h: an uncertain input passes
[[maybe_unused]] void
takesTheDensityOfAnUncertainInput()
{
    auto const force = Emrys::GaussianParams<Force>{Eigen::Vector2d::Zero(), Eigen::Matrix2d::Identity()};
    static_cast<void>(Emrys::transitionDensity(State{}, pushed(), 1.0, force));
}
#endif

#if defined(TRANSITION_DENSITY_CONTINUOUS_TIME)  // static_assert: TransitionDensity.h: a model in continuous time
[[maybe_unused]] void
takesTheDensityOfATimeDerivative()
{
    auto const drift = Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x) {
            auto rate = Emrys::zeros<T>(outSpace);
            Emrys::block<Position>(outSpace, rate) = Emrys::block<Velocity>(inSpace, x);
            return rate;
        },
        Emrys::returnsTimeDerivative(),
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>)
    );
    static_cast<void>(Emrys::transitionDensity(State{}, drift, 1.0));
}
#endif

// A transition density's resolved model refers to its own space and call, so a density is copied
// and not assigned.

#if defined(TRANSITION_DENSITY_ASSIGNED)  // deleted: TransitionDensity.h: operator=(TransitionDensity const &)
[[maybe_unused]] void
assignsATransitionDensity()
{
    auto const model = Emrys::ConstantVelocity<Position, Velocity>{0.1};
    auto const first = Emrys::transitionDensity(State{}, model, 0.5).value();
    auto second = Emrys::transitionDensity(State{}, model, 1.0).value();
    second = first;
}
#endif

#if defined(EACH_PARTIAL_WRITES)  // static_assert: Placement.h: onEach<Path>(model) places a model that writes every
[[maybe_unused]] auto const model = Emrys::onEach<Fleet>(Emrys::RandomWalk<Position>{0.1});
#endif

// Placement on repetitions by a path value (Placement.h).
#if defined(ON_REPETITION_OF_A_SEQUENCE)  // static_assert: Placement.h: places a model on one repetition; onEach
[[maybe_unused]] auto const model = Emrys::on(Emrys::path<Fleet>[Eigen::seqN(0, 2)], pushed());
#endif

#if defined(ON_REPETITION_MEASUREMENT_OF_A_SEQUENCE)  // static_assert: Placement.h: a measurement of several is a
[[maybe_unused]] auto const model = Emrys::on(Emrys::path<Fleet>[Eigen::seqN(0, 2)], scalarOf<Range>());
#endif

#if defined(GIVEN_SELECTED_TEMP)  // deleted: Measurement.h: given(Space const &, Value const &&, Selection const &)
[[maybe_unused]] auto const repetitionMark = Emrys::given<Fleet>(Emrys::Composite<Fleet>{}, Eigen::Vector4d{}, 1);
#endif

// The built-in process models take blocks outside every repeated block, so a path into each repetition is
// refused; on(path<Fleet>[k], model) and onEach() place one on repetitions.
[[maybe_unused]] Emrys::GaussianParams<Emrys::Composite<Fleet>>
makeFleetPrior()
{
    return {Emrys::Composite<Fleet>{Fleet{Vehicle{}, 2}}, Eigen::VectorXd::Zero(8), Eigen::MatrixXd::Identity(8, 8)};
}

using FleetPosition = Emrys::TagPath<Fleet, Position>;

#if defined(RANDOM_WALK_INSIDE_REPETITIONS)  // static_assert: TagPath.h: this path continues inside a repeated block
[[maybe_unused]] auto const propagated = Emrys::propagate(
    Emrys::methods::linearized(),
    makeFleetPrior(),
    Emrys::blockwise(Emrys::RandomWalk<FleetPosition>{0.1}, Emrys::RandomWalk<Emrys::TagPath<Fleet, Velocity>>{0.1}),
    1.0
);
#endif

#if defined(KINEMATIC_INSIDE_REPETITIONS)  // static_assert: TagPath.h: this path continues inside a repeated block
[[maybe_unused]] auto const propagated = Emrys::propagate(
    Emrys::methods::linearized(),
    makeFleetPrior(),
    Emrys::ConstantVelocity<FleetPosition, Emrys::TagPath<Fleet, Velocity>>{0.1},
    1.0
);
#endif

#if defined(ORNSTEIN_UHLENBECK_INSIDE_REPETITIONS)  // static_assert: TagPath.h: this path continues inside a
[[maybe_unused]] auto const propagated = Emrys::propagate(
    Emrys::methods::linearized(),
    makeFleetPrior(),
    Emrys::blockwise(
        Emrys::OuProcess<FleetPosition>{Emrys::TimeConstant{1.0}, Emrys::StationaryVariance{1.0}},
        Emrys::Constant<Emrys::TagPath<Fleet, Velocity>>{}
    ),
    1.0
);
#endif

#if defined(ZERO_INSIDE_REPETITIONS)  // static_assert: TagPath.h: this path continues inside a repeated block
[[maybe_unused]] auto const propagated = Emrys::propagate(
    Emrys::methods::linearized(),
    makeFleetPrior(),
    Emrys::blockwise(Emrys::Zero<FleetPosition>{1.0}, Emrys::Constant<Emrys::TagPath<Fleet, Velocity>>{}),
    1.0
);
#endif

#if defined(ON_EACH_OF_ONE_REPETITION)  // static_assert: Placement.h: places a model on each of several repetitions
[[maybe_unused]] auto const model = Emrys::onEach(Emrys::path<Fleet>[1], pushed());
#endif

#if defined(ON_EACH_INSIDE_A_REPETITION)  // static_assert: Placement.h: so the path ends at it
[[maybe_unused]] auto const model = Emrys::onEach(
    Emrys::path<Fleet, Position>[Eigen::seqN(0, 2)],
    Emrys::RandomWalk<Position> {
        0.1
    }
);
#endif

#if defined(COMPOSE_WRITES_ONE_NAME)  // static_assert: ProcessModel.h: two parts of a blockwise model write blocks
                                      // under
[[maybe_unused]] auto const model = Emrys::blockwise(
    Emrys::processModel(
        [](auto const &, auto const &, auto const & x, double) {
            return x.eval();
        },
        Emrys::reads(Emrys::on<OwnPosition>(Emrys::path<Ownship, Position>)),
        Emrys::writes(Emrys::path<Ownship, Position>)
    ),
    Emrys::processModel(
        [](auto const &, auto const &, auto const & x, double) {
            return x.eval();
        },
        Emrys::reads(Emrys::on<OtherPosition>(Emrys::path<Other, Position>)),
        Emrys::writes(Emrys::path<Other, Position>)
    )
);
#endif

#if defined(COMPOSE_MEASUREMENT_NO_WRITES)  // static_assert: Placement.h: blockwise() takes measurement models that
[[maybe_unused]] auto const model = Emrys::blockwise(
    Emrys::measurementModel(Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity()))),
    scalarOf<Range>()
);
#endif

#if defined(COMPOSE_LIKELIHOOD_ALONE)  // static_assert: Placement.h: blockwise() takes measurement models with a
[[maybe_unused]] auto const model = Emrys::blockwise(
    Emrys::measurementModel(
        Emrys::reads(Emrys::path<Position>),
        Emrys::writes(Emrys::path<Bearing>),
        Emrys::logLikelihood([](auto const &, auto const &, auto const &) {
            return 0.0;
        })
    ),
    scalarOf<Range>()
);
#endif

#if defined(COMPOSE_OUTPUT_SPACE)  // static_assert: Placement.h: blockwise() takes measurement models whose output
[[maybe_unused]] auto const model =
    Emrys::blockwise(scalarOf<Range>(Emrys::outputSpace(Emrys::Composite<Range>{})), scalarOf<Bearing>());
#endif

#if defined(COMPOSE_SOME_LIKELIHOODS)  // static_assert: Placement.h: in a blockwise model of measurement models, every
[[maybe_unused]] auto const model = Emrys::blockwise(
    scalarOf<Range>(Emrys::logLikelihood([](auto const &, auto const &, auto const &) {
        return 0.0;
    })),
    scalarOf<Bearing>()
);
#endif

#if defined(COMPOSE_WHOLE_NOISE)  // static_assert: Placement.h: a part of a blockwise model whose additiveNoise()
                                  // covers
[[maybe_unused]] auto const model = Emrys::blockwise(
    Emrys::measurementModel(
        [](auto const & inSpace, auto const &, auto const & x) {
            return Emrys::block<Position>(inSpace, x).eval();
        },
        Emrys::reads(Emrys::path<Position>),
        Emrys::writes(Emrys::path<Range>, Emrys::path<Bearing>),
        Emrys::additiveNoise(
            Emrys::GaussianParams<Emrys::Linear<2>>{Eigen::Vector2d::Zero(), Eigen::Matrix2d::Identity()}
        )
    ),
    scalarOf<Speed>()
);
#endif

// The log-likelihoods at two states of a batched measurement function, given writesJacobians() where
// Writes, whose body writes y as write does.
template <bool Writes, typename Write>
[[maybe_unused]] auto
batchedLikelihoods(Write write)
{
    auto const function = [write](auto const &, auto const &, auto const &, auto & y) {
        Emrys::values(y).setZero();
        write(y);
    };
    auto const noise = Emrys::additiveNoise(
        Emrys::GaussianParams<Emrys::Linear<1>>{Eigen::Vector<double, 1>{0.0}, Eigen::Matrix<double, 1, 1>{1.0}}
    );
    auto const model = [&] {
        if constexpr (Writes)
        {
            return Emrys::measurementModel(
                function,
                Emrys::batched(),
                Emrys::writesJacobians(),
                Emrys::reads(Emrys::path<Position>),
                noise
            );
        }
        else
        {
            return Emrys::measurementModel(function, Emrys::batched(), Emrys::reads(Emrys::path<Position>), noise);
        }
    }();
    auto const measurement = observe(model, Eigen::Matrix<double, 1, 1>{1.0});
    return Emrys::logLikelihoods<State>(measurement, Eigen::Matrix<double, 4, 2>::Zero());
}

#if defined(BATCHED_JACOBIAN_WITHOUT_MARK)  // static_assert: Batched.h: a batched function writes Jacobians only
[[maybe_unused]] auto const values = batchedLikelihoods<false>([](auto & y) {
    Emrys::jacobian<Position>(y, 0).setZero();
});
#endif

#if defined(BATCHED_WHOLE_WITHOUT_MARK)  // static_assert: Batched.h: has a whole Jacobian to write only where
[[maybe_unused]] auto const values = batchedLikelihoods<false>([](auto & y) {
    Emrys::jacobian(y, 0).setZero();
});
#endif

#if defined(BATCHED_JACOBIAN_NOT_READ)  // static_assert: Batched.h: a batched function writes a Jacobian only for a
[[maybe_unused]] auto const values = batchedLikelihoods<true>([](auto & y) {
    Emrys::jacobian<Velocity>(y, 0).setZero();
});
#endif

#if defined(BATCHED_NOT_GENERIC)  // static_assert: Batched.h: a batched function whose Jacobian a method uses is
struct BatchOffset : Emrys::Linear<1>
{};

// The likelihood at a state widens the noise by the offset's covariance through the function's
// Jacobian in it, which a batched function that takes X as a reference to a matrix of doubles can't give.
[[maybe_unused]] auto const values = Emrys::logLikelihoods<State>(
    observe(
        Emrys::measurementModel(
            [](auto const &, auto const &, Eigen::Ref<Eigen::MatrixXd const> x, auto & y) {
                Emrys::values(y) = x.topRows(1);
            },
            Emrys::batched(),
            Emrys::reads(Emrys::path<Position>, Emrys::path<BatchOffset>),
            Emrys::additiveNoise(
                Emrys::GaussianParams<Emrys::Linear<1>>{
                    Eigen::Matrix<double, 1, 1>{0.0},
                    Eigen::Matrix<double, 1, 1>{1.0}
                }
            ),
            Emrys::affine(Emrys::path<BatchOffset>)
        ),
        Eigen::Matrix<double, 1, 1>{1.0},
        Emrys::GaussianParams<BatchOffset>{Eigen::Matrix<double, 1, 1>{0.0}, Eigen::Matrix<double, 1, 1>{1.0}}
    ),
    Eigen::Matrix<double, 4, 2>::Zero()
);
#endif

#if defined(BATCHED_WHOLE_PER_COLUMN_SHARED)  // static_assert: Batched.h: writes its whole Jacobian per column
[[maybe_unused]] auto const values = batchedLikelihoods<true>([](auto & y) {
    Emrys::jacobian(y).setZero();
});
#endif

#if defined(BATCHED_WITHOUT_OUTPUT_SPACE)  // static_assert: Batched.h: a batched function returns nothing to size its
[[maybe_unused]] auto const updated = Emrys::update(
    Emrys::GaussianParams<State>{State{}, Eigen::Vector4d::Zero(), Eigen::Matrix4d::Identity()},
    observe(
        methods::linearized(),
        Emrys::measurementModel(
            [](auto const &, auto const &, auto const &, auto &) {},
            Emrys::batched(),
            Emrys::reads(Emrys::path<Position>)
        ),
        Eigen::Vector2d::Zero()
    )
);
#endif

// The consider update [consider-states].

#if defined(CONSIDER_NOTHING)  // static_assert: NamedArguments.h: consider() names at least one block of the state
[[maybe_unused]] auto const considered = Emrys::consider();
#endif

#if defined(CONSIDER_TWICE)  // static_assert: NamedArguments.h: consider() names each block once
[[maybe_unused]] auto const considered = Emrys::consider(Emrys::path<Velocity>, Velocity{});
#endif

#if defined(CONSIDER_TWO_ARGUMENTS)  // static_assert: MeasurementModel.h: give the blocks to consider in one consider()
[[maybe_unused]] auto const fix = Emrys::observe(
    methods::linearized(),
    makeFixModel(),
    Eigen::Vector2d::Zero(),
    Emrys::consider(Emrys::path<Velocity>),
    Emrys::consider(Emrys::path<Position>)
);
#endif

#if defined(CONSIDER_NO_BLOCK)  // static_assert: MeasurementReads.h: a path of consider() names no block of the state
[[maybe_unused]] auto const updated = Emrys::update(
    makeInitial(),
    Emrys::observe(methods::linearized(), makeFixModel(), Eigen::Vector2d::Zero(), Emrys::consider(Emrys::path<Speed>))
);
#endif

#if defined(CONSIDER_NESTED_BLOCKS)  // static_assert: MeasurementReads.h: a block of consider() lies in another it
                                     // names
[[maybe_unused]] void
considerNestedBlocks()
{
    using Nested = Emrys::Composite<State, Speed>;
    auto const prior = Emrys::GaussianParams<Nested>{
        Nested{},
        Eigen::Matrix<double, 5, 1>::Zero(),
        Eigen::Matrix<double, 5, 5>::Identity()
    };
    [[maybe_unused]] auto const updated = Emrys::update(
        prior,
        Emrys::observe(
            methods::linearized(),
            makeFixModel(),
            Eigen::Vector2d::Zero(),
            Emrys::consider(Emrys::path<State>, Emrys::path<State, Velocity>)
        )
    );
}
#endif

#if defined(INFORMATION_CONSIDER)  // static_assert: FormSteps.h: a consider() update is the covariance and
[[maybe_unused]] void
informationConsider()
{
    auto filter = Emrys::InfoFilter{
        makeModel(),
        Emrys::toInfo(Emrys::GaussianParams<State>{State{}, Eigen::Vector4d::Zero(), Eigen::Matrix4d::Identity()})
            .value()
    };
    auto const fix = Emrys::observe(
        Emrys::methods::linearized(),
        makeFixModel(),
        Eigen::Vector2d::Zero(),
        Emrys::consider(Emrys::path<Velocity>)
    );
    [[maybe_unused]] auto const updated = filter.update(fix);
}
#endif

#if defined(SQUARE_ROOT_INFORMATION_CONSIDER)  // static_assert: FormSteps.h: a consider() update is the covariance
[[maybe_unused]] void
squareRootInformationConsider()
{
    auto filter = Emrys::SqrtInfoFilter{
        makeModel(),
        Emrys::toSqrtInfo(Emrys::GaussianParams<State>{State{}, Eigen::Vector4d::Zero(), Eigen::Matrix4d::Identity()})
            .value()
    };
    auto const fix = Emrys::observe(
        Emrys::methods::linearized(),
        makeFixModel(),
        Eigen::Vector2d::Zero(),
        Emrys::consider(Emrys::path<Velocity>)
    );
    [[maybe_unused]] auto const updated = filter.update(fix);
}
#endif

#if defined(LIKELIHOOD_CONSIDER)  // static_assert: Likelihood.h: consider() is a Kalman update's
[[maybe_unused]] auto const weights = Emrys::logLikelihoods(
    Emrys::observe(makeLikelihoodModel(), Eigen::Vector2d::Zero(), Emrys::consider(Emrys::path<Velocity>)),
    State{},
    Eigen::Matrix4d::Zero()
);
#endif

#if defined(GIVEN_BLOCK_CONSIDER)  // static_assert: Measurement.h: consider() names blocks of the rest
[[maybe_unused]] void
givenBlockConsider()
{
    auto const position = Eigen::Vector2d::Zero().eval();
    auto const velocity = Emrys::GaussianParams<Velocity>{Eigen::Vector2d::Zero(), Eigen::Matrix2d::Identity()};
    auto const velocityOf = Emrys::measurementModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x) {
            return Eigen::Matrix<T, 2, 1>{Emrys::block<Position>(inSpace, x) + Emrys::block<Velocity>(inSpace, x)};
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::additiveNoise(makeNoise())
    );
    [[maybe_unused]] auto const updated = Emrys::update(
        velocity,
        Emrys::observe(
            methods::linearized(),
            velocityOf,
            Eigen::Vector2d::Zero(),
            Emrys::consider(Emrys::path<Position>)
        ),
        Emrys::given<Position>(State{}, position)
    );
}
#endif

// Parts by mode axis [by-mode].

#if defined(BY_MODE_WITHOUT_ALTERNATIVES)  // static_assert: ByMode.h: byMode() needs an alternative
[[maybe_unused]] auto const parts = Emrys::byMode<Maneuver>();
#endif

#if defined(BY_MODE_UNLABELED)  // static_assert: ByMode.h: the axis's values have names: label each alternative
[[maybe_unused]] auto const parts = Emrys::byMode<Maneuver>(1.0, 2.0);
#endif

#if defined(BY_MODE_FOREIGN_VALUE)  // static_assert: ByMode.h: an alternative names a value that the axis does not have
[[maybe_unused]] auto const parts = Emrys::byMode<Maneuver>(Emrys::when<Cruise>(1.0), Emrys::when<Inlier>(2.0));
#endif

#if defined(BY_MODE_VALUE_TWICE)  // static_assert: ByMode.h: two alternatives name the same value of the axis
[[maybe_unused]] auto const parts = Emrys::byMode<Maneuver>(Emrys::when<Cruise>(1.0), Emrys::when<Cruise>(2.0));
#endif

#if defined(BY_MODE_OTHERWISE_TWICE)  // static_assert: ByMode.h: give otherwise() once
[[maybe_unused]] auto const parts = Emrys::byMode<Maneuver>(Emrys::otherwise(1.0), Emrys::otherwise(2.0));
#endif

#if defined(BY_MODE_VALUE_MISSING)  // static_assert: ByMode.h: an alternative is missing
[[maybe_unused]] auto const parts = Emrys::byMode<Maneuver>(Emrys::when<Cruise>(1.0));
#endif

#if defined(BY_MODE_OTHERWISE_UNUSED)  // static_assert: ByMode.h: otherwise() serves no value
[[maybe_unused]] auto const parts =
    Emrys::byMode<Maneuver>(Emrys::when<Cruise>(1.0), Emrys::when<Turn>(2.0), Emrys::otherwise(3.0));
#endif

#if defined(BY_MODE_POSITIONAL_LABELED)  // static_assert: ByMode.h: the axis's values have no names, so the
                                         // alternatives
struct Cells : Emrys::Finite<2>
{};

[[maybe_unused]] auto const parts = Emrys::byMode<Cells>(Emrys::when<Cruise>(1.0), Emrys::when<Turn>(2.0));
#endif

#if defined(BY_MODE_POSITIONAL_COUNT)  // static_assert: ByMode.h: give one alternative per value of the axis
struct Cells : Emrys::Finite<2>
{};

[[maybe_unused]] auto const parts = Emrys::byMode<Cells>(1.0, 2.0, 3.0);
#endif

#if defined(BY_MODE_SOME_WEIGHTS)  // static_assert: ByMode.h: give every alternative a weight, or none
[[maybe_unused]] auto const parts =
    Emrys::byMode<Maneuver>(Emrys::when<Cruise>(1.0).weight(0.5), Emrys::when<Turn>(2.0));
#endif

#if defined(BY_MODE_NOISE_TYPES)  // static_assert: NamedArguments.h: additiveNoise(byMode<Axis>(...)) takes one
                                  // GaussianParams type
[[maybe_unused]] auto const noise =
    Emrys::additiveNoise(Emrys::byMode<Sensor>(Emrys::when<Inlier>(makeNoise()), Emrys::when<Outlier>(makeOffset())));
#endif

#if defined(BY_MODE_NOISE_NOT_NOISE)  // static_assert: NamedArguments.h: additiveNoise(byMode<Axis>(...)) takes for
                                      // each value
[[maybe_unused]] auto const noise =
    Emrys::additiveNoise(Emrys::byMode<Sensor>(Emrys::when<Inlier>(1.0), Emrys::when<Outlier>(100.0)));
#endif

#if defined(BY_MODE_NOISE_ROWS)  // static_assert: NamedArguments.h: each value's noise of
                                 // additiveNoise(byMode<Axis>(...)) has
[[maybe_unused]] auto const fix = Emrys::measurementModel(
    [](auto const & x) {
        return x.template head<2>().eval();
    },
    Emrys::additiveNoise(
        Emrys::byMode<Sensor>(
            Emrys::when<Inlier>(Eigen::Matrix2d::Identity().eval()),
            Emrys::when<Outlier>(Emrys::Variance{Eigen::Vector3d::Ones()})
        )
    )
);
#endif

#if defined(BY_MODE_NOISE_UNSIZED)  // static_assert: NamedArguments.h: a Variance or a StandardDeviation of a scalar
                                    // sizes no noise
[[maybe_unused]] auto const fix = Emrys::measurementModel(
    [](auto const & x) {
        return x.template head<2>().eval();
    },
    Emrys::additiveNoise(
        Emrys::byMode<Sensor>(
            Emrys::when<Inlier>(Emrys::StandardDeviation{1.0}),
            Emrys::when<Outlier>(Emrys::StandardDeviation{10.0})
        )
    )
);
#endif

#if defined(BY_MODE_NOISE_PROCESS)  // static_assert: ProcessModel.h: additiveNoise(byMode<Axis>(...)) is a measurement
                                    // model's noise
[[maybe_unused]] auto const step = Emrys::processModel(
    [](auto const & x, auto) {
        return x.eval();
    },
    Emrys::additiveNoise(
        Emrys::byMode<Sensor>(
            Emrys::when<Inlier>(Emrys::StandardDeviation{1.0}),
            Emrys::when<Outlier>(Emrys::StandardDeviation{10.0})
        )
    )
);
#endif

#if defined(BY_MODE_NOISE_UNWEIGHTED)  // static_assert: MeasurementReads.h: a filter without the noise's mode axis
                                       // reads
[[maybe_unused]] auto const updated = Emrys::update(
    makeInitial(),
    Emrys::observe(
        Emrys::methods::linearized(),
        Emrys::measurementModel(
            [](auto const & x) {
                return x.template head<2>().eval();
            },
            Emrys::additiveNoise(
                Emrys::byMode<Sensor>(Emrys::when<Inlier>(makeNoise()), Emrys::when<Outlier>(makeNoise()))
            )
        ),
        Eigen::Vector2d::Zero()
    )
);
#endif


// The split by nonlinearity of NonlinearSplit.h ([splitting-hooks]).

#if defined(SPLIT_NOT_A_MODEL)  // static_assert: NonlinearSplit.h: a split by nonlinearity takes the measurement model
[[maybe_unused]] auto const split = Emrys::upkeep::splitByNonlinearity(readPosition, 1.0, 4);
#endif

#if defined(SPLIT_WITHOUT_NOISE)  // static_assert: NonlinearSplit.h: so the model declares additiveNoise() of one
[[maybe_unused]] auto const split = Emrys::upkeep::splitByNonlinearity(
    Emrys::measurementModel(
        []<typename T>(auto const & x) {
            return Eigen::Matrix<T, 1, 1>{x(0)};
        },
        Emrys::outputSpace(Emrys::Linear<1>{})
    ),
    1.0,
    4
);
#endif

#if defined(SPLIT_SOURCE)  // static_assert: NonlinearSplit.h: a split by nonlinearity reads the Hessians from
[[maybe_unused]] auto const split = Emrys::upkeep::splitByNonlinearity(
    Emrys::measurementModel(readPosition, Emrys::additiveNoise(Eigen::Matrix2d{Eigen::Matrix2d::Identity()})),
    1.0,
    4,
    Emrys::splits::binomial(),
    3
);
#endif

#if defined(SPLIT_NOT_UNIVARIATE)  // static_assert: NonlinearSplit.h: a univariate split gives split.logWeight(m, k)
[[maybe_unused]] auto const split = Emrys::upkeep::splitByNonlinearity(
    Emrys::measurementModel(readPosition, Emrys::additiveNoise(Eigen::Matrix2d{Eigen::Matrix2d::Identity()})),
    1.0,
    4,
    3
);
#endif

#if defined(SPLIT_VECTOR_MEASUREMENT)  // static_assert: NonlinearSplit.h: a split by nonlinearity measures one scalar
[[maybe_unused]] auto const choice = Emrys::chooseSplit(
    makeNoise(),
    Emrys::measurementModel(readPosition, Emrys::additiveNoise(Eigen::Matrix2d{Eigen::Matrix2d::Identity()})),
    1.0,
    4
);
#endif

#if defined(SPLIT_MIXTURE_NOISE)  // static_assert: NonlinearSplit.h: so the noise is one Gaussian
[[maybe_unused]] void
splitMixtureNoise()
{
    auto noise = Emrys::GaussianMixtureParams<Emrys::Linear<1>>{Emrys::Linear<1>{}};
    noise.add(0.0, Eigen::Matrix<double, 1, 1>::Zero().eval(), Eigen::Matrix<double, 1, 1>::Identity().eval());
    auto const model = Emrys::measurementModel(
        []<typename T>(auto const & x) {
            return Eigen::Matrix<T, 1, 1>{x(0) * x(1)};
        },
        Emrys::additiveNoise(noise)
    );
    [[maybe_unused]] auto const choice = Emrys::chooseSplit(makeNoise(), model, 1.0, 4);
}
#endif

#if defined(SPLIT_COUNTS_MATRIX)  // static_assert: NonlinearSplit.h: splitCounts() takes a vector of curvatures
[[maybe_unused]] auto const splitCountsMatrix = Emrys::splitCounts(Eigen::Matrix2d::Identity(), 1.0, 4);
#endif

#if defined(INCREMENT_WRITES_UNREAD)  // static_assert: NamedArguments.h: returnsIncrement() reads each block
[[maybe_unused]] auto const incrementWritesUnread = Emrys::processModel(
    []<typename T>(auto const & inSpace, auto const &, auto const & x, double dt) {
        Emrys::DifferenceVector<Position, T> const moved = T(dt) * Emrys::block<Velocity>(inSpace, x);
        return moved;
    },
    Emrys::returnsIncrement(),
    Emrys::reads(Emrys::path<Velocity>),
    Emrys::writes(Emrys::path<Position>)
);
#endif

#if defined(INCREMENT_AFFINE_NONLINEAR)  // static_assert: NamedArguments.h: given returnsIncrement() is for blocks
[[maybe_unused]] auto const incrementAffineNonlinear = Emrys::processModel(
    []<typename T>(auto const & inSpace, auto const &, auto const & x, double dt) {
        Emrys::DifferenceVector<Heading, T> const turn = T(dt) * Emrys::block<Speed>(inSpace, x);
        return turn;
    },
    Emrys::returnsIncrement(),
    Emrys::reads(Emrys::path<Heading>, Emrys::path<Speed>),
    Emrys::writes(Emrys::path<Heading>),
    Emrys::affine(Emrys::path<Speed>)
);
#endif

#if defined(INCREMENT_WRONG_SIZE)  // static_assert: IncrementBlocks.h: returns a vector in the differences
[[maybe_unused]] void
incrementWrongSize()
{
    // The attitude's increment has three coordinates, not the four of its value.
    auto const model = Emrys::processModel(
        []<typename T>(auto const &, auto const &, auto const & x, double) {
            return Eigen::Matrix<T, 4, 1>{x.template head<4>()};
        },
        Emrys::returnsIncrement(),
        Emrys::reads(Emrys::path<Attitude>),
        Emrys::writes(Emrys::path<Attitude>)
    );
    using Oriented = Emrys::Composite<Attitude>;
    auto const x = Emrys::ValueVector<Oriented>{0.0, 0.0, 0.0, 1.0};
    [[maybe_unused]] auto const moved = Emrys::propagate(Oriented{}, x, model, 0.1);
}
#endif

#if defined(INCREMENT_HESSIANS_NONLINEAR)  // static_assert: Increments.h: and writesHessians() writes only blocks
[[maybe_unused]] void
incrementHessiansNonlinear()
{
    // The heading wraps, so its plus() is not linear.
    auto const model = Emrys::processModel(
        [](auto const & inSpace, auto const &, auto const & x, double dt, auto & y) {
            Emrys::value(y) = Eigen::Vector2d{dt * Emrys::block<Speed>(inSpace, x)(0), 0.0};
            if (Emrys::wantsJacobians(y))
            {
                Emrys::jacobian(y) = Eigen::Matrix2d{{0.0, dt}, {0.0, 0.0}};
            }
            if (Emrys::wantsHessians(y))
            {
                Emrys::hessian(y, 0).setZero();
                Emrys::hessian(y, 1).setZero();
            }
        },
        Emrys::returnsIncrement(),
        Emrys::writesHessians(),
        Emrys::reads(Emrys::path<Heading>, Emrys::path<Speed>),
        Emrys::writes(Emrys::path<Heading>, Emrys::path<Speed>)
    );
    using Course = Emrys::Composite<Heading, Speed>;
    auto const prior = Emrys::GaussianParams<Course>{Eigen::Vector2d{0.5, 1.0}, Eigen::Matrix2d::Identity()};
    [[maybe_unused]] auto const moved = Emrys::propagate(methods::secondOrder(), prior, model, 0.1);
}
#endif

#if defined(DERIVATIVE_WRITES_UNREAD)  // static_assert: NamedArguments.h: returnsTimeDerivative() reads each block
[[maybe_unused]] auto const derivativeWritesUnread = Emrys::processModel(
    []<typename T>(auto const & inSpace, auto const &, auto const & x) {
        Emrys::DifferenceVector<Position, T> const rate = Emrys::block<Velocity>(inSpace, x);
        return rate;
    },
    Emrys::returnsTimeDerivative(),
    Emrys::reads(Emrys::path<Velocity>),
    Emrys::writes(Emrys::path<Position>)
);
#endif

#if defined(DERIVATIVE_AND_INCREMENT)  // static_assert: NamedArguments.h: returnsIncrement(), or a time derivative
[[maybe_unused]] auto const derivativeAndIncrement = Emrys::processModel(
    []<typename T>(auto const & inSpace, auto const &, auto const & x) {
        Emrys::DifferenceVector<Position, T> const rate = Emrys::block<Velocity>(inSpace, x);
        return rate;
    },
    Emrys::returnsTimeDerivative(),
    Emrys::returnsIncrement(),
    Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
    Emrys::writes(Emrys::path<Position>)
);
#endif

#if defined(DERIVATIVE_AFFINE)  // static_assert: NamedArguments.h: names the tags of the noise its function reads
[[maybe_unused]] auto const derivativeAffine = Emrys::processModel(
    []<typename T>(auto const & inSpace, auto const &, auto const & x) {
        Emrys::DifferenceVector<Position, T> const rate = Emrys::block<Velocity>(inSpace, x);
        return rate;
    },
    Emrys::returnsTimeDerivative(),
    Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
    Emrys::writes(Emrys::path<Position>),
    Emrys::affine(Emrys::path<Velocity>)
);
#endif

#if defined(DERIVATIVE_NOISE_NOT_AFFINE)  // static_assert: NamedArguments.h: is affine in the noise
struct Push : Emrys::Linear<1>
{};

[[maybe_unused]] auto const derivativeNoiseNotAffine = Emrys::processModel(
    []<typename T>(auto const & inSpace, auto const &, auto const & x) {
        Emrys::DifferenceVector<Velocity, T> const rate = Emrys::block<Push>(inSpace, x);
        return rate;
    },
    Emrys::returnsTimeDerivative(),
    Emrys::reads(Emrys::path<Velocity>, Emrys::path<Push>),
    Emrys::writes(Emrys::path<Velocity>),
    Emrys::continuousNoise(Emrys::on<Push>(0.1))
);
#endif

#if defined(DERIVATIVE_NOISE_UNREAD)  // static_assert: NamedArguments.h: tag: name it in reads()
struct Push : Emrys::Linear<1>
{};

[[maybe_unused]] auto const derivativeNoiseUnread = Emrys::processModel(
    []<typename T>(auto const & inSpace, auto const &, auto const & x) {
        Emrys::DifferenceVector<Velocity, T> const rate = Emrys::block<Velocity>(inSpace, x);
        return rate;
    },
    Emrys::returnsTimeDerivative(),
    Emrys::reads(Emrys::path<Velocity>),
    Emrys::writes(Emrys::path<Velocity>),
    Emrys::affine(Emrys::path<Push>),
    Emrys::continuousNoise(Emrys::on<Push>(0.1))
);
#endif

#if defined(DERIVATIVE_NOISE_NOT_LINEAR)  // static_assert: NamedArguments.h: is a fixed-size Linear block
struct Push : Emrys::Linear<Eigen::Dynamic, 2>
{};

[[maybe_unused]] auto const derivativeNoiseNotLinear = Emrys::processModel(
    []<typename T>(auto const & inSpace, auto const &, auto const & x) {
        Emrys::DifferenceVector<Velocity, T> const rate = Emrys::block<Velocity>(inSpace, x);
        return rate;
    },
    Emrys::returnsTimeDerivative(),
    Emrys::reads(Emrys::path<Velocity>, Emrys::path<Push>),
    Emrys::writes(Emrys::path<Velocity>),
    Emrys::affine(Emrys::path<Push>),
    Emrys::continuousNoise(Emrys::on<Push>(0.1))
);
#endif

#if defined(DERIVATIVE_NOISE_IN_STATE)  // static_assert: ProcessModel.h: reads by tag is in no state
[[maybe_unused]] void
derivativeNoiseInState()
{
    // The model reads Velocity as its noise and writes Position; the state holds a block named Velocity.
    auto const model = Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x) {
            auto d = Emrys::zeroDifferences<T>(outSpace);
            Emrys::diffBlock<Position>(outSpace, d) = Emrys::block<Velocity>(inSpace, x);
            return d;
        },
        Emrys::returnsTimeDerivative(),
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::writes(Emrys::path<Position>),
        Emrys::affine(Emrys::path<Velocity>),
        Emrys::continuousNoise(Emrys::on<Velocity>(0.1))
    );
    using Moving = Emrys::Composite<Position, Velocity>;
    auto const x = Emrys::ValueVector<Moving>::Zero().eval();
    [[maybe_unused]] auto const moved = Emrys::propagate(Moving{}, x, model, 0.1);
}
#endif

#if defined(DERIVATIVE_FIXED_STEP)  // static_assert: ProcessModel.h: propagate the model itself
[[maybe_unused]] void
derivativeFixedStep()
{
    auto const model = Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x) {
            auto d = Emrys::zeroDifferences<T>(outSpace);
            Emrys::diffBlock<Velocity>(outSpace, d) = -Emrys::block<Velocity>(inSpace, x);
            return d;
        },
        Emrys::returnsTimeDerivative(),
        Emrys::reads(Emrys::path<Velocity>),
        Emrys::writes(Emrys::path<Velocity>),
        Emrys::continuousNoise(Emrys::on<Velocity>(0.1))
    );
    [[maybe_unused]] auto const fixed = Emrys::fixedStep(model, 0.1);
}
#endif

// A continuous-time model: the velocity decays, with white noise on it.
#define CONTINUOUS_DECAY                                                                   \
    Emrys::processModel(                                                                   \
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x) {      \
            auto d = Emrys::zeroDifferences<T>(outSpace);                                  \
            Emrys::diffBlock<Velocity>(outSpace, d) = -Emrys::block<Velocity>(inSpace, x); \
            return d;                                                                      \
        },                                                                                 \
        Emrys::returnsTimeDerivative(),                                                    \
        Emrys::reads(Emrys::path<Velocity>),                                               \
        Emrys::writes(Emrys::path<Velocity>),                                              \
        Emrys::continuousNoise(Emrys::on<Velocity>(0.1))                                   \
    )

#if defined(DERIVATIVE_IN_BLOCKWISE)  // static_assert: ProcessModel.h: takes only as a step: give it as discretized
[[maybe_unused]] auto const derivativeInBlockwise = Emrys::blockwise(Emrys::on<Velocity>(CONTINUOUS_DECAY));
#endif

#if defined(DERIVATIVE_BESIDE_STEP)  // static_assert: ProcessModel.h: beside Constant parts alone
// A blockwise model holds the blocks of its Constant parts over a continuous-time part's integration; another step's
// blocks would move at the step's end alone.
[[maybe_unused]] auto const derivativeBesideStep = Emrys::blockwise(CONTINUOUS_DECAY, Emrys::RandomWalk<Position>{0.1});
#endif

#if defined(DERIVATIVE_MOMENTS_ABOUT)  // static_assert: ProcessModel.h: of a Gaussian's covariance form
[[maybe_unused]] void
derivativeMomentsAbout()
{
    // A linearizedAbout() reference linearizes the step, which the moment equations do not take.
    using Moving = Emrys::Composite<Velocity>;
    auto const prior = Emrys::GaussianParams<Moving>{Eigen::Vector2d::Zero(), Eigen::Matrix2d::Identity()};
    [[maybe_unused]] auto const moved =
        Emrys::propagate(Emrys::methods::unscented(), prior, CONTINUOUS_DECAY, 0.1, Emrys::linearizedAbout(prior));
}
#endif

#if defined(DERIVATIVE_MOMENTS_INPUT)  // static_assert: ProcessModel.h: take no uncertain input of the call
[[maybe_unused]] void
derivativeMomentsInput()
{
    auto const model = Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x) {
            auto d = Emrys::zeroDifferences<T>(outSpace);
            Emrys::diffBlock<Velocity>(outSpace, d) = Emrys::block<Offset>(inSpace, x);
            return d;
        },
        Emrys::returnsTimeDerivative(),
        Emrys::reads(Emrys::path<Velocity>, Emrys::path<Offset>),
        Emrys::writes(Emrys::path<Velocity>)
    );
    auto const prior = Emrys::GaussianParams<State>{State{}, Eigen::Vector4d::Zero(), Eigen::Matrix4d::Identity()};
    auto const offset = Emrys::GaussianParams<Offset>{Eigen::Vector2d::Zero(), Eigen::Matrix2d::Identity()};
    [[maybe_unused]] auto const moved = Emrys::propagate(Emrys::methods::unscented(), prior, model, 0.1, offset);
}
#endif

#if defined(DERIVATIVE_MOMENTS_ITERATED)  // static_assert: ProcessModel.h: and propagates no model
[[maybe_unused]] void
derivativeMomentsIterated()
{
    auto const prior = Emrys::GaussianParams<State>{State{}, Eigen::Vector4d::Zero(), Eigen::Matrix4d::Identity()};
    [[maybe_unused]] auto const moved = Emrys::propagate(Emrys::methods::iterated(), prior, CONTINUOUS_DECAY, 0.1);
}
#endif

#if defined(DISCRETIZED_TWICE)  // static_assert: ProcessModel.h: discretized() takes a model given
                                // returnsTimeDerivative
[[maybe_unused]] auto const discretizedTwice = Emrys::discretized(Emrys::discretized(CONTINUOUS_DECAY));
#endif

#if defined(LINEAR_DERIVATIVE_PLACED_NOISE)  // static_assert: ProcessModel.h: over L's columns, with no block
[[maybe_unused]] void
linearDerivativePlacedNoise()
{
    auto const model = Emrys::processModel(
        Emrys::linearTimeDerivative(Eigen::Matrix4d::Zero(), Eigen::Vector4d::UnitX()),
        Emrys::continuousNoise(Emrys::on<Velocity>(1.0))
    );
    auto const prior = Emrys::GaussianParams<State>{State{}, Eigen::Vector4d::Zero(), Eigen::Matrix4d::Identity()};
    [[maybe_unused]] auto const moved = Emrys::propagate(Emrys::methods::linearized(), prior, model, 0.1);
}
#endif

#if defined(LINEAR_DERIVATIVE_READS)  // static_assert: ProcessModel.h: it takes no reads(), writes(), or
                                      // additiveNoise()
[[maybe_unused]] auto const linearDerivativeReads = Emrys::processModel(
    Emrys::linearTimeDerivative(Eigen::Matrix4d::Zero()),
    Emrys::additiveNoise(Eigen::Matrix4d::Identity())
);
#endif

#if defined(DERIVATIVE_ONE_Q)  // static_assert: ProcessModel.h: which takes one Q for every state, does not take it
[[maybe_unused]] void
derivativeOneQ()
{
    // The bound adds one Q for every truth.
    using Moving = Emrys::Composite<Velocity>;
    auto const prior = Emrys::GaussianParams<Moving>{Eigen::Vector2d::Zero(), Eigen::Matrix2d::Identity()};
    auto bound = Emrys::PosteriorCramerRaoBound<Moving>::create(prior).value();
    Eigen::Matrix<double, 2, 3> const truths = Eigen::Matrix<double, 2, 3>::Zero();
    [[maybe_unused]] auto const moved = bound.propagate(Emrys::discretized(CONTINUOUS_DECAY), truths, 0.1);
}
#endif

#if defined(DERIVATIVE_PARTICLE_STEP)  // static_assert: ParticleFilter.h: and one factor of its noise for every
                                       // particle
[[maybe_unused]] void
derivativeParticleStep()
{
    using Moving = Emrys::Composite<Velocity>;
    std::mt19937 rng{1};
    auto filter = Emrys::ParticleFilter{
        CONTINUOUS_DECAY,
        Emrys::ParticleSet<Moving>{Moving{}, Eigen::Matrix<double, 2, Eigen::Dynamic>::Zero(2, 10)}
    };
    auto const fix = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Velocity>(Eigen::Matrix2d::Identity())),
        Emrys::additiveNoise(
            Emrys::GaussianParams<Emrys::Linear<2>>{Eigen::Vector2d::Zero(), Eigen::Matrix2d::Identity()}
        )
    );
    [[maybe_unused]] auto const stepped = filter.step(0.1, Emrys::observe(fix, Eigen::Vector2d::Zero()), rng);
}
#endif

#if defined(DERIVATIVE_NOISE_SELECTED)  // static_assert: NamedArguments.h: reads white noise by tag reads whole blocks
struct Push : Emrys::Linear<1>
{};

struct Bump : Emrys::Linear<1>
{};

struct Bumps : Emrys::Repeated<Bump, 3>
{
    using Repeated::Repeated;
};

[[maybe_unused]] auto const derivativeNoiseSelected = Emrys::processModel(
    []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x) {
        auto d = Emrys::zeroDifferences<T>(outSpace);
        d(0) = Emrys::block<Push>(inSpace, x)(0);
        return d;
    },
    Emrys::returnsTimeDerivative(),
    Emrys::reads(Emrys::path<Bumps>[0], Emrys::path<Push>),
    Emrys::writes(Emrys::path<Bumps>[0]),
    Emrys::affine(Emrys::path<Push>),
    Emrys::continuousNoise(Emrys::on<Push>(0.1))
);
#endif

#if defined(DERIVATIVE_DRAW_INPUT)  // static_assert: ProcessModel.h: a draw of a model given returnsTimeDerivative()
                                    // takes
[[maybe_unused]] void
derivativeDrawInput()
{
    auto const model = Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x) {
            auto d = Emrys::zeroDifferences<T>(outSpace);
            Emrys::diffBlock<Velocity>(outSpace, d) = Emrys::block<Offset>(inSpace, x);
            return d;
        },
        Emrys::returnsTimeDerivative(),
        Emrys::reads(Emrys::path<Velocity>, Emrys::path<Offset>),
        Emrys::writes(Emrys::path<Velocity>)
    );
    using Moving = Emrys::Composite<Velocity>;
    std::mt19937 rng{1};
    auto const offset = Emrys::GaussianParams<Offset>{Eigen::Vector2d::Zero(), Eigen::Matrix2d::Identity()};
    [[maybe_unused]] auto const drawn =
        Emrys::simulate(Moving{}, Eigen::Vector2d{Eigen::Vector2d::Zero()}, model, 0.1, rng, offset);
}
#endif

#if defined(DERIVATIVE_BATCHED)  // static_assert: NamedArguments.h: batched() is not built for it yet
[[maybe_unused]] auto const derivativeBatched = Emrys::processModel(
    [](auto const & inSpace, auto const &, auto const & x, auto & y) {
        Emrys::values(y) = Emrys::block<Velocity>(inSpace, x);
    },
    Emrys::returnsTimeDerivative(),
    Emrys::batched(),
    Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
    Emrys::writes(Emrys::path<Position>)
);
#endif

#if defined(DERIVATIVE_HESSIANS)  // static_assert: NamedArguments.h: the Hessians of its integrated step
[[maybe_unused]] auto const derivativeHessians = Emrys::processModel(
    [](auto const & inSpace, auto const &, auto const & x, auto & y) {
        Emrys::value(y) = Emrys::block<Velocity>(inSpace, x);
    },
    Emrys::returnsTimeDerivative(),
    Emrys::writesHessians(),
    Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
    Emrys::writes(Emrys::path<Position>)
);
#endif

#if defined(DERIVATIVE_WRONG_SIZE)  // static_assert: TimeDerivatives.h: returns a vector in the differences
[[maybe_unused]] void
derivativeWrongSize()
{
    // The attitude's derivative has three coordinates, not the four of its value.
    auto const model = Emrys::processModel(
        []<typename T>(auto const &, auto const &, auto const & x) {
            return Eigen::Matrix<T, 4, 1>{x.template head<4>()};
        },
        Emrys::returnsTimeDerivative(),
        Emrys::reads(Emrys::path<Attitude>),
        Emrys::writes(Emrys::path<Attitude>)
    );
    using Oriented = Emrys::Composite<Attitude>;
    auto const x = Emrys::ValueVector<Oriented>{0.0, 0.0, 0.0, 1.0};
    [[maybe_unused]] auto const moved = Emrys::propagate(Oriented{}, x, model, 0.1);
}
#endif

#if defined(MEASUREMENT_RETURNS_TIME_DERIVATIVE)  // static_assert: MeasurementModel.h: returnsTimeDerivative() is a
                                                  // process model's
[[maybe_unused]] auto const measurementReturnsTimeDerivative = Emrys::measurementModel(
    []<typename T>(auto const & inSpace, auto const &, auto const & x) {
        return Eigen::Matrix<T, 2, 1>{Emrys::block<Position>(inSpace, x)};
    },
    Emrys::returnsTimeDerivative(),
    Emrys::reads(Emrys::path<Position>),
    Emrys::additiveNoise(Eigen::Matrix2d::Identity())
);
#endif

#if defined(MEASUREMENT_RETURNS_INCREMENT)  // static_assert: MeasurementModel.h: returnsIncrement() is a process
                                            // model's
[[maybe_unused]] auto const measurementReturnsIncrement = Emrys::measurementModel(
    []<typename T>(auto const & inSpace, auto const &, auto const & x) {
        return Eigen::Matrix<T, 2, 1>{Emrys::block<Position>(inSpace, x)};
    },
    Emrys::returnsIncrement(),
    Emrys::reads(Emrys::path<Position>),
    Emrys::additiveNoise(Eigen::Matrix2d::Identity())
);
#endif

struct Planar : Emrys::PoseGroup<Heading, Position, Velocity>
{};

#if defined(DERIVATIVE_FRAMED_NOISE)  // static_assert: ProcessModel.h: in the other frame than its group's is not built
struct WorldAttitude : Emrys::UnitQuaternion<Emrys::frames::Parent>
{};

struct WorldVelocity : Emrys::Linear<3>
{};

struct WorldPosition : Emrys::Linear<3>
{};

struct World : Emrys::PoseGroup<WorldAttitude, WorldVelocity, WorldPosition, Emrys::frames::Parent>
{};

[[maybe_unused]] void
derivativeFramedNoise()
{
    // The attitude's noise is placed in the body's frame, which turns with the attitude in the world's group.
    auto const model = Emrys::processModel(
        []<typename T>(auto const &, auto const & outSpace, auto const &) {
            return Emrys::zeroDifferences<T>(outSpace);
        },
        Emrys::returnsTimeDerivative(),
        Emrys::reads(Emrys::path<World>),
        Emrys::writes(Emrys::path<World>),
        Emrys::continuousNoise(Emrys::on<WorldAttitude>(Emrys::localFrame(0.1)))
    );
    using Moving = Emrys::Composite<World>;
    auto const prior = Emrys::GaussianParams<Moving>{
        Emrys::ValueVector<Moving>{Emrys::ValueVector<Moving>::Zero()},
        Emrys::DifferenceMatrix<Moving>::Identity()
    };
    [[maybe_unused]] auto const moved = Emrys::propagate(Emrys::methods::linearized(), prior, model, 0.1);
}
#endif

/** Predicts from a prior over \a S by a model that holds its state, with the additive noise \a noise. */
template <typename S, typename Noise>
[[maybe_unused]] void
holdWith(Noise noise)
{
    auto const hold = Emrys::processModel(
        [](auto const & x, double) {
            return x.eval();
        },
        Emrys::additiveNoise(std::move(noise))
    );
    auto const prior = Emrys::GaussianParams<S>{Emrys::ValueVector<S>::Zero(), Emrys::DifferenceMatrix<S>::Identity()};
    [[maybe_unused]] auto const predicted = Emrys::propagate(prior, Emrys::fixedStep(hold, 1.0));
}

struct Mark : Emrys::Linear<2>
{};

struct Marks : Emrys::Repeated<Mark, 3>
{
    using Repeated::Repeated;
};

struct Marked : Emrys::PoseGroup<Heading, Position, Marks>
{
    using PoseGroup::PoseGroup;
};

/** Updates a prior over Marked by a mark seen from the pose, with the weight \a weight on the marks. */
template <typename Weight>
[[maybe_unused]] void
seeMarksWith(Weight weight)
{
    auto const seen = Emrys::observedInLocal<Marked>(
        Eigen::Vector2d{Eigen::Vector2d::Zero()},
        Emrys::on<Position>(1.0),
        weight,
        Emrys::outputSpace(Mark{}),
        Emrys::additiveNoise(Eigen::Matrix2d::Identity())
    );
    auto const space = Marked{Heading{}, Position{}, Marks{Mark{}, 2}};
    Eigen::Index const n = Emrys::valueDimension(space);
    Eigen::Index const d = Emrys::differenceDimension(space);
    auto const prior = Emrys::GaussianParams<Marked>{
        space,
        Emrys::ValueVector<Marked>{Emrys::ValueVector<Marked>::Zero(n)},
        Emrys::DifferenceMatrix<Marked>{Emrys::DifferenceMatrix<Marked>::Identity(d, d)}
    };
    [[maybe_unused]] auto const posterior = Emrys::update(prior, Emrys::observe(seen, Eigen::Vector2d{1.0, 2.0}));
}

#if defined(WEIGHT_ON_A_WHOLE_REPEATED_VECTOR)  // static_assert: GroupModels.h: names one of its elements
[[maybe_unused]] void
weightOnAWholeRepeatedVector()
{
    seeMarksWith(Emrys::on<Marks>(-1.0));
}
#endif

#if defined(WEIGHT_ON_SEVERAL_ELEMENTS)  // static_assert: GroupModels.h: a weight on several is one on() of each
[[maybe_unused]] void
weightOnSeveralElements()
{
    seeMarksWith(Emrys::on(Emrys::path<Marks>[Eigen::seqN(0, 2)], -1.0));
}
#endif

#if defined(PLAIN_MATRIX_ON_A_POSE_VECTOR)  // static_assert: NamedArguments.h: a matrix of noise on a vector of a
[[maybe_unused]] void
plainMatrixOnAPoseVector()
{
    holdWith<Planar>(Emrys::on<Velocity>(Eigen::Matrix2d::Identity()));
}
#endif

#if defined(LOCAL_FRAME_ON_A_COMPOSITE)  // static_assert: NamedArguments.h: localFrame(Q) and parentFrame(Q) place
[[maybe_unused]] void
localFrameOnAComposite()
{
    holdWith<State>(Emrys::on<Velocity>(Emrys::localFrame(Eigen::Matrix2d::Identity())));
}
#endif

#if defined(FRAME_MARK_ON_A_SELECTION)  // static_assert: NamedArguments.h: localFrame(Q) and parentFrame(Q) are placed
[[maybe_unused]] void
frameMarkOnASelection()
{
    holdWith<Emrys::Composite<Position, Fixes>>(
        Emrys::on(Emrys::path<Fixes>[1], Emrys::localFrame(Eigen::Matrix2d::Identity()))
    );
}
#endif

#if (defined(PARTICLE_FRAME_NOISE) || defined(CRAMER_RAO_FRAME_NOISE))
/** An attitude whose differences are taken on the left, in the parent frame. */
struct WorldAttitude : Emrys::UnitQuaternion<Emrys::frames::Parent>
{};

using Turning = Emrys::Composite<WorldAttitude, Position>;

/** A model that holds the state, with noise on the attitude given in its local frame, which turns with the state. */
[[maybe_unused]] auto
holdTurning()
{
    return Emrys::processModel(
        [](auto const & x, double) {
            return x.eval();
        },
        Emrys::additiveNoise(
            Emrys::on<WorldAttitude>(Emrys::localFrame(Eigen::Matrix3d::Identity())),
            Emrys::on<Position>(Eigen::Matrix2d::Identity())
        )
    );
}

/** The identity attitude at the origin, a column for each of \a count states. */
[[maybe_unused]] Eigen::Matrix<double, 6, Eigen::Dynamic>
turningStates(Eigen::Index count)
{
    Eigen::Matrix<double, 6, Eigen::Dynamic> states = Eigen::Matrix<double, 6, Eigen::Dynamic>::Zero(6, count);
    states.row(0).setOnes();
    return states;
}
#endif

#if defined(PARTICLE_FRAME_NOISE)  // static_assert: ProcessModel.h: a filter of particles takes process noise in its
[[maybe_unused]] void
particleFrameNoise()
{
    auto rng = std::mt19937_64{1};
    auto filter = Emrys::ParticleFilter{holdTurning(), Emrys::ParticleSet<Turning>{Turning{}, turningStates(8)}};
    filter.propagate(1.0, rng);
}
#endif

#if defined(CRAMER_RAO_FRAME_NOISE)  // static_assert: CramerRao.h: the bound takes process noise in its group's frame
[[maybe_unused]] void
cramerRaoFrameNoise()
{
    auto bound = Emrys::PosteriorCramerRaoBound<Turning>{Turning{}, Eigen::Matrix<double, 5, 5>::Identity()};
    [[maybe_unused]] auto const moved = bound.propagate(holdTurning(), turningStates(1), 1.0);
}
#endif

/** A measurement of the heading's sine and cosine, over Planar. */
[[maybe_unused]] auto
headingSeen()
{
    return Emrys::measurementModel(
        [](auto const & x) {
            return x.template segment<2>(1).eval();
        },
        Emrys::outputSpace(Offset{}),
        Emrys::additiveNoise(Eigen::Matrix2d::Identity())
    );
}

/** A prior over Planar. */
[[maybe_unused]] Emrys::GaussianParams<Planar>
planarPrior()
{
    return {Emrys::ValueVector<Planar>::Zero(), Emrys::DifferenceMatrix<Planar>::Identity()};
}

/** A square-root filter over Planar that holds its state. */
[[maybe_unused]] auto
planarSqrtFilter()
{
    auto const hold = Emrys::processModel(
        [](auto const & x, double) {
            return x.eval();
        },
        Emrys::additiveNoise(Emrys::DifferenceMatrix<Planar>::Identity())
    );
    return Emrys::SqrtKalmanFilter{
        hold,
        Emrys::SqrtGaussianParams<Planar>{
            Planar{},
            Emrys::ValueVector<Planar>::Zero(),
            Emrys::DifferenceMatrix<Planar>::Identity()
        }
    };
}

#if defined(CARRY_IN_AN_INFORMATION_FORM)  // static_assert: FormSteps.h: an information form takes
[[maybe_unused]] void
carryInAnInformationForm()
{
    auto filter = Emrys::InfoFilter{planarSqrtFilter().model(), *Emrys::toInfo(planarPrior())};
    [[maybe_unused]] auto const updated = filter.update(
        Emrys::observe(methods::linearized(), headingSeen(), Eigen::Vector2d::Zero(), Emrys::carries::local())
    );
}
#endif

#if defined(CARRY_IN_A_SQUARE_ROOT_INFORMATION_FORM)  // static_assert: FormSteps.h: an information form takes
[[maybe_unused]] void
carryInASquareRootInformationForm()
{
    auto filter = Emrys::SqrtInfoFilter{planarSqrtFilter().model(), *Emrys::toSqrtInfo(planarPrior())};
    [[maybe_unused]] auto const updated = filter.update(
        Emrys::observe(methods::linearized(), headingSeen(), Eigen::Vector2d::Zero(), Emrys::carries::parent())
    );
}
#endif

#if defined(OBSERVED_IN_A_VECTOR)  // static_assert: GroupModels.h: take the path of a PoseGroup
[[maybe_unused]] void
observedInAVector()
{
    auto const seen = Emrys::observedInParent<Position>(
        Eigen::Vector2d{Eigen::Vector2d::Zero()},
        Emrys::outputSpace(Offset{}),
        Emrys::additiveNoise(Eigen::Matrix2d::Identity())
    );
    [[maybe_unused]] auto const posterior = Emrys::update(planarPrior(), Emrys::observe(seen, Eigen::Vector2d::Zero()));
}
#endif

#if defined(CARRY_GIVEN_TWICE)  // static_assert: MeasurementModel.h: give the covariance's carry once
[[maybe_unused]] void
carryGivenTwice()
{
    [[maybe_unused]] auto const posterior = Emrys::update(
        planarPrior(),
        Emrys::observe(headingSeen(), Eigen::Vector2d::Zero(), Emrys::carries::local(), Emrys::carries::parent())
    );
}
#endif

#if defined(PLACED_DISTRIBUTION_BESIDE_A_QUATERNION)  // static_assert: NamedArguments.h: is given by covariances
[[maybe_unused]] void
placedDistributionBesideAQuaternion()
{
    using Oriented = Emrys::Composite<Attitude, Offset>;
    auto const seen = Emrys::measurementModel(
        [](auto const & x) {
            return x.eval();
        },
        Emrys::outputSpace(Oriented{}),
        Emrys::additiveNoise(
            Emrys::on<Attitude>(Eigen::Matrix3d::Identity()),
            Emrys::on<Offset>(Emrys::GaussianParams<Offset>{Eigen::Vector2d::Zero(), Eigen::Matrix2d::Identity()})
        )
    );
    auto const prior = Emrys::GaussianParams<Oriented>{
        Emrys::ValueVector<Oriented>{Emrys::ValueVector<Oriented>::Zero()},
        Emrys::DifferenceMatrix<Oriented>::Identity()
    };
    [[maybe_unused]] auto const posterior =
        Emrys::update(prior, Emrys::observe(seen, Emrys::ValueVector<Oriented>{Emrys::ValueVector<Oriented>::Zero()}));
}
#endif

#if defined(UNTAGGED_POSE_READ_BY_PART)  // static_assert: PoseGroup.h: finds the pose by its tag
[[maybe_unused]] void
untaggedPoseReadByPart()
{
    using Bare = Emrys::Composite<Emrys::PoseGroup<Heading, Position>, Speed>;
    auto const seen = Emrys::measurementModel(
        []<typename T>(auto const & in, auto const & x) {
            return Eigen::Matrix<T, 2, 1>{Emrys::block<Position>(in, x)};
        },
        Emrys::reads(Emrys::path<Position>),
        Emrys::outputSpace(Offset{}),
        Emrys::additiveNoise(Eigen::Matrix2d::Identity())
    );
    auto const prior =
        Emrys::GaussianParams<Bare>{Emrys::ValueVector<Bare>::Zero(), Emrys::DifferenceMatrix<Bare>::Identity()};
    [[maybe_unused]] auto const posterior = Emrys::update(prior, Emrys::observe(seen, Eigen::Vector2d::Zero()));
}
#endif

/** A space with a plus() of its own and no group members. */
struct NotAGroup
{
    static constexpr int FixedValueDimension = 1;
    static constexpr int ValueDimensionStep = 0;
    static constexpr int MaxValueDimension = 1;

    [[nodiscard]] static constexpr Eigen::Index
    valueDimension()
    {
        return 1;
    }

    [[nodiscard]] Emrys::Linear<1>
    difference() const
    {
        return {};
    }

    template <typename X, typename D, Emrys::WritableMatrix Out>
    void
    plus(Eigen::MatrixBase<X> const & x, Eigen::MatrixBase<D> const & d, Out && out) const
    {
        out = x + d;
    }

    template <typename A, typename B, Emrys::WritableMatrix Out>
    void
    minus(Eigen::MatrixBase<A> const & a, Eigen::MatrixBase<B> const & b, Out && out) const
    {
        out = a - b;
    }

    [[maybe_unused]] friend bool
    operator==(NotAGroup const &, NotAGroup const &) = default;
};

struct Odd : NotAGroup
{};

using PlanarAndOdd = Emrys::Composite<Planar, Odd>;

#if defined(PARENT_CARRY_ON_A_NON_GROUP)  // static_assert: Reset.h: and this block of the state is not a Lie group
[[maybe_unused]] void
parentCarryOnANonGroup()
{
    auto const prior = Emrys::GaussianParams<PlanarAndOdd>{
        Emrys::ValueVector<PlanarAndOdd>::Zero(),
        Emrys::DifferenceMatrix<PlanarAndOdd>::Identity()
    };
    auto const seen = Emrys::measurementModel(
        []<typename T>(auto const & in, auto const & x) {
            return Eigen::Matrix<T, 2, 1>{Emrys::block<Position>(in, x)};
        },
        Emrys::reads(Emrys::path<Heading>, Emrys::path<Position>),
        Emrys::outputSpace(Offset{}),
        Emrys::additiveNoise(Eigen::Matrix2d::Identity())
    );
    [[maybe_unused]] auto const posterior = Emrys::update(
        prior,
        Emrys::observe(Emrys::methods::linearized(), seen, Eigen::Vector2d::Zero(), Emrys::carries::parent())
    );
}
#endif

#if defined(INSERT_BY_ITERATED)  // static_assert: Insertion.h: insert() by a model observes nothing
[[maybe_unused]] void
insertByIterated()
{
    auto state = makeMap();
    auto const placed = Emrys::measurementModel(
        []<typename T>(auto const & in, auto const & x) {
            return Eigen::Matrix<T, 2, 1>{Emrys::block<Position>(in, x)};
        },
        Emrys::reads(Emrys::path<Position>),
        Emrys::outputSpace(Landmark{})
    );
    Emrys::insert<Landmarks>(state, 0, methods::iterated(), placed);
}
#endif

// Constraints on a filter's state (Constraint.h, decisions.md [state-constraints]). Each case takes its state by
// reference, so that it constructs none.

struct Limb : Emrys::Composite<Position, Velocity>
{};

using Moving = Emrys::Composite<Position, Velocity>;
using Limbed = Emrys::Composite<Limb, Speed>;
using TurningBody = Emrys::Composite<Position, Velocity, Attitude>;
using Row2 = Eigen::RowVector2d;
using Row4 = Eigen::RowVector4d;
using OneByOne = Eigen::Matrix<double, 1, 1>;

#if defined(CONSTRAINT_OF_NO_BLOCK)  // static_assert: Constraint.h: a constraint names at least one block of the state
[[maybe_unused]] auto const none = Emrys::equality<>(Row2{1.0, 1.0}, OneByOne{0.0});
#endif

#if defined(CONSTRAINT_OF_A_BLOCK_TWICE)  // static_assert: Constraint.h: a constraint names each block once
[[maybe_unused]] auto const twice = Emrys::equality<Position, Position>(Row4{1.0, 0.0, -1.0, 0.0}, OneByOne{0.0});
#endif

#if defined(CONSTRAINT_IN_EACH_REPETITION)  // static_assert: Constraint.h: a constraint names a whole block, not a
                                            // block inside each repetition of a repeated one
[[maybe_unused]] auto const each = Emrys::equality<Emrys::TagPath<Fixes, Fix>>(Row2{1.0, 0.0}, OneByOne{0.0});
#endif

#if defined(CONSTRAINT_ON_A_PERIODIC_BLOCK)  // static_assert: Constraint.h: a constraint names only blocks whose
                                             // values form a vector space
[[maybe_unused]] auto const periodic = Emrys::equality<Heading>(OneByOne{1.0}, OneByOne{0.0});
#endif

#if defined(CONSTRAINT_ON_A_GROUP_BLOCK)  // static_assert: Constraint.h: a constraint names only blocks whose values
                                          // form a vector space
[[maybe_unused]] auto const group = Emrys::equality<Attitude>(Eigen::RowVector3d{1.0, 0.0, 0.0}, OneByOne{0.0});
#endif

#if defined(CONSTRAINT_VALUES_IN_A_ROW)  // static_assert: Constraint.h: a constraint's values are a column vector
[[maybe_unused]] auto const valuesInARow = Emrys::equality<Position>(Eigen::Matrix2d::Identity(), Row2{0.0, 0.0});
#endif

#if defined(CONSTRAINT_BOUNDS_IN_A_ROW)  // static_assert: Constraint.h: a constraint's bounds are column vectors
[[maybe_unused]] auto const boundsInARow =
    Emrys::inequality<Position>(Eigen::Matrix2d::Identity(), Row2{0.0, 0.0}, Row2{1.0, 1.0});
#endif

#if defined(CONSTRAINT_ON_A_BLOCK_NOT_IN_THE_STATE)  // static_assert: Constraint.h: a path of a constraint names no
                                                     // block of the state
[[maybe_unused]] void
constrainABlockNotInTheState(Emrys::GaussianParams<Moving> & state)
{
    [[maybe_unused]] auto const constrained =
        Emrys::constrain(state, Emrys::equality<Speed>(OneByOne{1.0}, OneByOne{0.0}));
}
#endif

#if defined(CONSTRAINT_ON_A_BLOCK_AND_ITS_PART)  // static_assert: Constraint.h: a block of a constraint lies in
                                                 // another it names
[[maybe_unused]] void
constrainABlockAndItsPart(Emrys::GaussianParams<Limbed> & state)
{
    [[maybe_unused]] auto const constrained = Emrys::constrain(
        state,
        Emrys::equality<Limb, Emrys::TagPath<Limb, Position>>(Eigen::Matrix<double, 1, 6>::Ones(), OneByOne{0.0})
    );
}
#endif

#if defined(CONSTRAINT_ON_AN_INFORMATION_FORM)  // static_assert: Constraint.h: an information form takes no
                                                // constraint
[[maybe_unused]] void
constrainAnInformationForm(Emrys::InfoGaussianParams<Moving> & state)
{
    [[maybe_unused]] auto const constrained =
        Emrys::constrain(state, Emrys::equality<Position>(Row2{1.0, 1.0}, OneByOne{0.0}));
}
#endif

#if defined(CONSTRAINT_ON_A_SQRT_INFORMATION_FORM)  // static_assert: Constraint.h: an information form takes no
                                                    // constraint
[[maybe_unused]] void
constrainASqrtInformationForm(Emrys::SqrtInfoGaussianParams<Moving> & state)
{
    [[maybe_unused]] auto const constrained =
        Emrys::constrain(state, Emrys::inequality<Position>(Row2{1.0, 1.0}, OneByOne{0.0}, OneByOne{1.0}));
}
#endif

#if defined(CONSTRAINT_ACROSS_THE_SAMPLED_BLOCK)  // static_assert: Constraint.h: a constraint on a
                                                  // Rao-Blackwellized state names blocks of its sampled
                                                  // block alone, or of the rest alone
[[maybe_unused]] void
constrainAcrossTheSampledBlock(Emrys::ParticleGaussianParams<Moving, Position> & state)
{
    [[maybe_unused]] auto const constrained =
        Emrys::constrain(state, Emrys::equality<Position, Velocity>(Row4{1.0, 0.0, -1.0, 0.0}, OneByOne{0.0}));
}
#endif

#if defined(CONSTRAINT_INEQUALITY_ON_A_SHARED_REST)  // static_assert: Constraint.h: a truncation gives each point a
                                                     // covariance of its own
[[maybe_unused]] void
constrainASharedRestByAnInequality(Emrys::ParticleGaussianParams<Moving, Position, Emrys::SharedCovariance> & state)
{
    [[maybe_unused]] auto const constrained =
        Emrys::constrain(state, Emrys::inequality<Velocity>(Row2{1.0, 0.0}, OneByOne{0.0}, OneByOne{1.0}));
}
#endif

#if defined(CONSTRAINT_ON_A_SHARED_REST_WITH_A_RESET)  // static_assert: Constraint.h: the reset after a projection
                                                       // depends on each point's step
[[maybe_unused]] void
constrainASharedRestWithAReset(Emrys::ParticleGaussianParams<TurningBody, Position, Emrys::SharedCovariance> & state)
{
    [[maybe_unused]] auto const constrained =
        Emrys::constrain(state, Emrys::equality<Velocity>(Row2{1.0, -1.0}, OneByOne{0.0}));
}
#endif

#if defined(CONSTRAINT_EQUALITY_ON_A_REGULAR_GRID)  // static_assert: Constraint.h: a regular grid's centers are
                                                    // fixed by its first center, its spacing, and its counts
using RegularGrid =
    decltype(Emrys::regularGrid<Moving, Position>(Eigen::Vector2d::Zero(), Eigen::Vector2d::Ones(), {2, 2}));

[[maybe_unused]] void
constrainTheCentersOfARegularGrid(Emrys::GridGaussianParams<RegularGrid> & state)
{
    [[maybe_unused]] auto const constrained =
        Emrys::constrain(state, Emrys::equality<Position>(Row2{1.0, -1.0}, OneByOne{0.0}));
}
#endif

// Adapted noise (decisions.md [adaptive-noise]): the fix's position with the noise given by the call, its priors, and
// the update of the fix with each.

[[maybe_unused]] auto
makeBareFix()
{
    return Emrys::measurementModel(
        positionOf,
        Emrys::reads(Emrys::path<Position>),
        Emrys::outputSpace(Emrys::Linear<2>{})
    );
}

[[maybe_unused]] auto
makeVariances()
{
    return Emrys::InverseGamma<Emrys::Linear<2>>::fromMeanAndDegreesOfFreedom(Eigen::Vector2d::Ones(), 5.0);
}

[[maybe_unused]] auto
makeWishart()
{
    return Emrys::InverseWishart<Emrys::Linear<2>>::fromMeanAndDegreesOfFreedom(Eigen::Matrix2d::Identity(), 5.0)
        .value();
}

[[maybe_unused]] auto
makeStudentTFix()
{
    return Emrys::measurementModel(
        positionOf,
        Emrys::reads(Emrys::path<Position>),
        Emrys::additiveNoise(
            Emrys::StudentT<Emrys::Linear<2>>::create(Eigen::Vector2d::Zero(), Eigen::Matrix2d::Identity(), 4.0).value()
        )
    );
}

#if defined(PRIOR_BY_VALUE)  // deleted: AdaptiveNoise.h: measurementNoise(Prior const &&, Forgetting<Scalar> = {})
[[maybe_unused]] auto const noise = Emrys::measurementNoise(makeVariances());
#endif

#if defined(MEASUREMENT_NOISE_OF_A_SCALAR)  // static_assert: AdaptiveNoise.h: measurementNoise() takes a covariance
[[maybe_unused]] auto const noise = Emrys::measurementNoise(1.0);
#endif

#if defined(PROCESS_NOISE_OF_A_SCALAR)  // static_assert: AdaptiveNoise.h: processNoise() takes a covariance over the
[[maybe_unused]] auto const noise = Emrys::processNoise(1.0);
#endif

#if defined(PROCESS_NOISE_TWICE)  // static_assert: AdaptiveNoise.h: give the step's processNoise() once
[[maybe_unused]] auto const propagated = Emrys::propagate(
    makeInitial(),
    makeFixed(),
    Emrys::processNoise(Eigen::Matrix4d::Identity().eval()),
    Emrys::processNoise(Eigen::Matrix4d::Identity().eval())
);
#endif

#if defined(PROCESS_NOISE_IN_A_MEASUREMENT)  // static_assert: MeasurementModel.h: processNoise() is a propagation's
[[maybe_unused]] auto const fix = Emrys::observe(
    methods::linearized(),
    makeFixModel(),
    Eigen::Vector2d::Zero(),
    Emrys::processNoise(Eigen::Matrix4d::Identity().eval())
);
#endif

#if defined(MEASUREMENT_NOISE_TWICE)  // static_assert: MeasurementModel.h: give the call's measurementNoise() once
[[maybe_unused]] auto const fix = Emrys::observe(
    methods::linearized(),
    makeBareFix(),
    Eigen::Vector2d::Zero(),
    Emrys::measurementNoise(Eigen::Matrix2d::Identity().eval()),
    Emrys::measurementNoise(Eigen::Matrix2d::Identity().eval())
);
#endif

#if defined(UNCERTAIN_PREDICTION_TWICE)  // static_assert: MeasurementModel.h: give uncertainPrediction() once
[[maybe_unused]] auto const fix = Emrys::observe(
    methods::variationalBayes(),
    makeBareFix(),
    Eigen::Vector2d::Zero(),
    Emrys::uncertainPrediction(),
    Emrys::uncertainPrediction()
);
#endif

#if defined(SQUARE_ROOT_PROCESS_NOISE)  // static_assert: FormSteps.h: processNoise() is the covariance form's
[[maybe_unused]] void
squareRootProcessNoise()
{
    auto filter = Emrys::SqrtKalmanFilter{
        makeModel(),
        Emrys::SqrtGaussianParams<State>{State{}, Eigen::Vector4d::Zero(), Eigen::Matrix4d::Identity()}
    };
    filter.propagate(1.0, Emrys::processNoise(Eigen::Matrix4d::Identity().eval()));
}
#endif

#if defined(UD_PROCESS_NOISE)  // static_assert: UdSteps.h: processNoise() is the covariance form's
[[maybe_unused]] void
udProcessNoise()
{
    auto filter = Emrys::UdKalmanFilter{makeModel(), Emrys::UdGaussianParams<State>{State{}}};
    filter.propagate(1.0, Emrys::processNoise(Eigen::Matrix4d::Identity().eval()));
}
#endif

#if defined(SQUARE_ROOT_MEASUREMENT_NOISE)  // static_assert: MeasurementModel.h: and StudentT noise are the covariance
[[maybe_unused]] void
squareRootMeasurementNoise()
{
    auto filter = Emrys::SqrtKalmanFilter{
        makeModel(),
        Emrys::SqrtGaussianParams<State>{State{}, Eigen::Vector4d::Zero(), Eigen::Matrix4d::Identity()}
    };
    [[maybe_unused]] auto const updated = filter.update(
        Emrys::observe(
            methods::linearized(),
            makeBareFix(),
            Eigen::Vector2d::Zero(),
            Emrys::measurementNoise(Eigen::Matrix2d::Identity().eval())
        )
    );
}
#endif

#if defined(PRIOR_BY_LINEARIZED)  // static_assert: Measurement.h: are updated by methods::variationalBayes()
[[maybe_unused]] void
adaptedPriorWithoutVariationalBayes()
{
    auto noise = makeVariances();
    [[maybe_unused]] auto const updated = Emrys::update(
        makeInitial(),
        Emrys::observe(methods::linearized(), makeBareFix(), Eigen::Vector2d::Zero(), Emrys::measurementNoise(noise))
    );
}
#endif

#if defined(M_ESTIMATOR_OF_STUDENT_T)  // static_assert: Measurement.h: mEstimator() reweights Gaussian noise
[[maybe_unused]] auto const updated = Emrys::update(
    makeInitial(),
    Emrys::observe(methods::mEstimator(Emrys::losses::huber()), makeStudentTFix(), Eigen::Vector2d::Zero())
);
#endif

#if defined(STUDENT_T_WITH_A_PRIOR)  // static_assert: Measurement.h: StudentT noise is its own model of the noise's
[[maybe_unused]] void
studentTWithAPrior()
{
    auto noise = makeVariances();
    [[maybe_unused]] auto const updated = Emrys::update(
        makeInitial(),
        Emrys::observe(
            methods::variationalBayes(),
            makeStudentTFix(),
            Eigen::Vector2d::Zero(),
            Emrys::measurementNoise(noise)
        )
    );
}
#endif

#if defined(VARIATIONAL_BAYES_OF_A_KNOWN_NOISE)  // static_assert: Measurement.h: variationalBayes() needs a noise of
[[maybe_unused]] auto const updated =
    Emrys::update(makeInitial(), Emrys::observe(methods::variationalBayes(), makeFixModel(), Eigen::Vector2d::Zero()));
#endif

#if defined(STUDENT_T_BY_SECOND_ORDER)  // static_assert: Measurement.h: StudentT noise is conditioned on by
[[maybe_unused]] auto const updated =
    Emrys::update(makeInitial(), Emrys::observe(methods::secondOrder(), makeStudentTFix(), Eigen::Vector2d::Zero()));
#endif

#if defined(MEASUREMENT_NOISE_ABOUT_A_REFERENCE)  // static_assert: Measurement.h: a linearizedAbout() reference is not
[[maybe_unused]] void
measurementNoiseAboutAReference()
{
    auto filter = Emrys::KalmanFilter{makeModel(), makeInitial()};
    [[maybe_unused]] auto const updated = filter.update(
        Emrys::observe(
            methods::linearized(),
            makeBareFix(),
            Eigen::Vector2d::Zero(),
            Emrys::measurementNoise(Eigen::Matrix2d::Identity().eval())
        ),
        Emrys::linearizedAbout(makeInitial().mean())
    );
}
#endif

#if defined(UNCERTAIN_PREDICTION_NONLINEAR)  // static_assert: Measurement.h: uncertainPrediction() is Huang2018's
[[maybe_unused]] void
uncertainPredictionNonlinear()
{
    auto noise = makeWishart();
    [[maybe_unused]] auto const updated = Emrys::update(
        makeInitial(),
        Emrys::observe(
            methods::variationalBayes(),
            makeBareFix(),
            Eigen::Vector2d::Zero(),
            Emrys::measurementNoise(noise),
            Emrys::uncertainPrediction()
        )
    );
}
#endif

#if defined(UNCERTAIN_PREDICTION_WITH_VARIANCES)  // static_assert: Measurement.h: uncertainPrediction() takes an
                                                  // InverseWishart prior of the noise
[[maybe_unused]] void
uncertainPredictionWithVariances()
{
    auto noise = makeVariances();
    auto const affineFix = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity().eval())),
        Emrys::outputSpace(Emrys::Linear<2>{})
    );
    [[maybe_unused]] auto const updated = Emrys::update(
        makeInitial(),
        Emrys::observe(
            methods::variationalBayes(),
            affineFix,
            Eigen::Vector2d::Zero(),
            Emrys::measurementNoise(noise),
            Emrys::uncertainPrediction()
        )
    );
}
#endif

#if defined(UNCERTAIN_PREDICTION_OF_A_DENSITY)  // static_assert: Measurement.h: uncertainPrediction() conditions a
                                                // Gaussian's covariance
[[maybe_unused]] void
uncertainPredictionOfADensity()
{
    auto noise = makeWishart();
    auto const affineFix = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity().eval())),
        Emrys::outputSpace(Emrys::Linear<2>{})
    );
    auto const prior = makeInitial();
    [[maybe_unused]] auto const updated = Emrys::update(
        prior.toDensity().value(),
        Emrys::observe(
            methods::variationalBayes(),
            affineFix,
            Eigen::Vector2d::Zero(),
            Emrys::measurementNoise(noise),
            Emrys::uncertainPrediction()
        )
    );
}
#endif

#if defined(VARIATIONAL_BAYES_OF_SECOND_ORDER)  // static_assert: Methods.h: variationalBayes() repeats the update of
[[maybe_unused]] auto const method = methods::variationalBayes(methods::secondOrder());
#endif

#if defined(M_ESTIMATOR_WITHOUT_A_LOSS)  // static_assert: Methods.h: mEstimator() takes a loss such as losses::huber()
[[maybe_unused]] auto const method = methods::mEstimator(1.345);
#endif

#if defined(M_ESTIMATOR_OF_SECOND_ORDER)  // static_assert: Methods.h: mEstimator() repeats the update of Linearized
[[maybe_unused]] auto const method = methods::mEstimator(Emrys::losses::huber(), methods::secondOrder());
#endif

// A state in float updated by a measurement whose parts are in the scalars given (decisions.md
// [measurement-scalars]).
template <typename MatrixScalar, typename NoiseScalar, typename ObservationScalar>
[[maybe_unused]] auto
updateInFloat()
{
    return Emrys::update(
        Emrys::GaussianParams<State, float>{Eigen::Vector4f::Zero(), Eigen::Matrix4f::Identity()},
        Emrys::observe(
            methods::linearized(),
            Emrys::measurementModel(
                Emrys::affine(Emrys::on<Position>(Eigen::Matrix<MatrixScalar, 2, 2>::Identity().eval())),
                Emrys::additiveNoise(Eigen::Matrix<NoiseScalar, 2, 2>::Identity().eval())
            ),
            Eigen::Matrix<ObservationScalar, 2, 1>::Zero().eval()
        )
    );
}

// Every part in float compiles.
[[maybe_unused]] auto
updateAllInFloat()
{
    return updateInFloat<float, float, float>();
}

#if defined(MEASUREMENT_OBSERVATION_IN_ANOTHER_SCALAR)  // static_assert: MeasurementReads.h: the observation given to
[[maybe_unused]] auto
updateMixed()
{
    return updateInFloat<float, float, double>();
}
#endif

#if defined(MEASUREMENT_NOISE_IN_ANOTHER_SCALAR)  // static_assert: MeasurementReads.h: the measurement's noise has
// By the likelihood a particle filter weights by, which evaluates the noise's density at each particle.
[[maybe_unused]] auto
updateMixed()
{
    return Emrys::logLikelihoods<State>(
        Emrys::observe(
            Emrys::measurementModel(
                Emrys::affine(Emrys::on<Position>(Eigen::Matrix2f::Identity().eval())),
                Emrys::additiveNoise(Eigen::Matrix2d::Identity().eval())
            ),
            Eigen::Vector2f::Zero().eval()
        ),
        Eigen::Matrix<float, 4, 3>::Zero().eval()
    );
}
#endif

#if defined(MEASUREMENT_INPUT_IN_ANOTHER_SCALAR)  // static_assert: MeasurementReads.h: an input of the measurement has
[[maybe_unused]] auto
updateMixed()
{
    return Emrys::update(
        Emrys::GaussianParams<State, float>{Eigen::Vector4f::Zero(), Eigen::Matrix4f::Identity()},
        Emrys::observe(
            methods::unscented(),
            Emrys::measurementModel(
                [](auto const & inSpace, auto const &, auto const & x) {
                    return (Emrys::block<Position>(inSpace, x) + Emrys::block<Offset>(inSpace, x)).eval();
                },
                Emrys::reads(Emrys::path<Position>, Emrys::path<Offset>),
                Emrys::additiveNoise(Eigen::Matrix2f::Identity().eval())
            ),
            Eigen::Vector2f::Zero().eval(),
            Emrys::sure<Offset>(Eigen::Vector2d::Zero().eval())
        )
    );
}
#endif

#if defined(MEASUREMENT_MATRIX_IN_ANOTHER_SCALAR)  // static_assert: MeasurementReads.h: a matrix or an offset in the
[[maybe_unused]] auto
updateMixed()
{
    return updateInFloat<double, float, float>();
}
#endif

}  // namespace
