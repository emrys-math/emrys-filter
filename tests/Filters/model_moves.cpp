// How many times a filter's constructor, or a function that makes a model, moves or copies the model it is given
// [moved-models]: a model of fixed-size matrices moves by copying them, so each move past the one into each object
// that holds it is a copy of the model. Headers under test: the filters' constructors in Filters/, the recursions
// they build, and in Models/ processModel(), measurementModel(), fixedStep(), FixedStepModel, withMethod(),
// when(), byMode(), SwitchingModel, on(), onEach(), and blockwise().

#include <EmrysFilter/EmrysFilter.h>

#include <gtest/gtest.h>

#include <random>
#include <utility>

using Emrys::Composite;
using Emrys::GaussianParams;
using Emrys::Linear;

namespace methods = Emrys::methods;

namespace
{

struct Position : Linear<2>
{};

struct Velocity : Linear<2>
{};

struct Cell : Linear<1>
{};

struct Slow
{};

struct Fast
{};

struct Regime : Emrys::Named<Slow, Fast>
{};

using State = Composite<Position, Velocity>;
using Vector4 = Eigen::Matrix<double, 4, 1>;
using Matrix4 = Eigen::Matrix<double, 4, 4>;

// The copies and moves of every Counted since the last reset.
struct Counts
{
    int copies = 0;
    int moves = 0;
};

Counts tally;

// A member that counts its copies and moves, as a model's function carries it.
struct Counted
{
    Counted() = default;

    Counted(Counted const &)
    {
        ++tally.copies;
    }

    Counted(Counted &&) noexcept
    {
        ++tally.moves;
    }

    Counted &
    operator=(Counted const &)
    {
        ++tally.copies;
        return *this;
    }

    Counted &
    operator=(Counted &&) noexcept
    {
        ++tally.moves;
        return *this;
    }

    ~Counted() = default;
};

// A constant-velocity model whose function carries a Counted.
auto
makeModel()
{
    return Emrys::processModel(
        [counted = Counted{}]<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double dt) {
            static_cast<void>(counted);
            auto y = Emrys::zeros<T>(outSpace);
            Emrys::block<Position>(outSpace, y) =
                Emrys::block<Position>(inSpace, x) + dt * Emrys::block<Velocity>(inSpace, x);
            Emrys::block<Velocity>(outSpace, y) = Emrys::block<Velocity>(inSpace, x);
            return y;
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::continuousNoise(Emrys::on<Velocity>(0.1))
    );
}

GaussianParams<State>
makeInitial()
{
    return {State{}, Vector4{0, 0, 1, 0.5}, Matrix4{Vector4{4, 4, 1, 1}.asDiagonal()}};
}

Emrys::HybridGaussianParams<State, Regime>
makeHybrid()
{
    return {Emrys::CategoricalParams<Regime>::fromWeights(Regime{}, Eigen::Array2d{0.5, 0.5}), makeInitial()};
}

// The counts of \a make(), less those of making the model alone: what the filter's constructor adds.
template <typename Make>
Counts
countsOf(Make const & make)
{
    tally = {};
    static_cast<void>(makeModel());
    Counts const making = tally;
    tally = {};
    auto const made = make();
    static_cast<void>(made);
    return {tally.copies - making.copies, tally.moves - making.moves};
}

struct Target : Composite<Position, Velocity>
{};

struct Targets : Emrys::Repeated<Target, 2>
{};

struct Range : Linear<1>
{};

struct Bearing : Linear<1>
{};

template <typename Out = Range>
auto
makeMeasurement()
{
    return Emrys::measurementModel(
        [counted = Counted{}]<typename T>(auto const & inSpace, auto const &, auto const & x) {
            static_cast<void>(counted);
            return T{Emrys::block<Position>(inSpace, x).norm()};
        },
        Emrys::reads(Emrys::path<Position>),
        Emrys::writes(Emrys::path<Out>),
        Emrys::additiveNoise(
            Emrys::GaussianParams<Out>{Eigen::Matrix<double, 1, 1>::Zero(), Eigen::Matrix<double, 1, 1>{0.1}}
        )
    );
}

// The counts of \a make(), less those of making \a count models with \a made alone: what \a make adds.
template <typename Make, typename Made>
Counts
countsOf(Make const & make, Made const & made, int count)
{
    tally = {};
    for (int i = 0; i < count; ++i)
    {
        static_cast<void>(made());
    }
    Counts const making = tally;
    tally = {};
    auto const result = make();
    static_cast<void>(result);
    return {tally.copies - making.copies, tally.moves - making.moves};
}

// The counts of \a make(), less those of making one measurement model alone.
template <typename Make>
Counts
measurementCountsOf(Make const & make, int count = 1)
{
    return countsOf(
        make,
        [] {
            return makeMeasurement();
        },
        count
    );
}

}  // namespace

// Each function that makes a model from a model or a function given as a temporary moves it once, into the member
// that keeps it, and never copies it.
TEST(ModelMoves, EachFactoryMovesItsModelOnce)
{
    auto const expectMoves = [](char const * name, Counts const & c) {
        EXPECT_EQ(c.copies, 0) << name;
        EXPECT_EQ(c.moves, 1) << name;
    };
    tally = {};
    static_cast<void>(makeModel());
    expectMoves("processModel", tally);
    tally = {};
    static_cast<void>(makeMeasurement());
    expectMoves("measurementModel", tally);
    expectMoves("fixedStep", countsOf([] {
                    return Emrys::fixedStep(makeModel(), 0.1);
                }));
    expectMoves("FixedStepModel", countsOf([] {
                    return Emrys::FixedStepModel{makeModel(), State{}, 0.1};
                }));
    expectMoves("withMethod", countsOf([] {
                    return Emrys::withMethod(makeModel(), methods::unscented());
                }));
    expectMoves("when", countsOf([] {
                    return Emrys::when<Slow>(makeModel());
                }));
    expectMoves("when by position", countsOf([] {
                    return Emrys::when(makeModel());
                }));
    expectMoves("blockwise", countsOf([] {
                    return Emrys::blockwise(makeModel(), Emrys::RandomWalk<Cell>{0.1});
                }));
}

// A model given with its method is held, not copied: the holder gives the model it holds, to read or to change.
TEST(ModelMoves, AModelWithItsMethodGivesTheModelItHolds)
{
    auto held = Emrys::withMethod(makeModel(), methods::unscented());
    EXPECT_EQ(&held.model(), &std::as_const(held).model());
}

// A model made from models wrapped in several objects, each of which holds the one inside it, moves once into
// each, and is never copied.
TEST(ModelMoves, EachHolderMovesTheModelOnce)
{
    auto const expectMoves = [](char const * name, Counts const & c, int moves) {
        EXPECT_EQ(c.copies, 0) << name;
        EXPECT_EQ(c.moves, moves) << name;
    };
    // The unbound step, the FixedStepModel the filter binds it to, and the filter.
    expectMoves(
        "KalmanFilter of fixedStep()",
        countsOf([] {
            return Emrys::KalmanFilter{Emrys::fixedStep(makeModel(), 0.1), makeInitial()};
        }),
        3
    );
    expectMoves(
        "SqrtKalmanFilter of fixedStep()",
        countsOf([] {
            return Emrys::SqrtKalmanFilter{Emrys::fixedStep(makeModel(), 0.1), Emrys::toSqrt(makeInitial()).value()};
        }),
        3
    );
    auto rng = std::mt19937_64{1};
    auto const initial = makeInitial();
    auto const particles = Emrys::ParticleSet<State>{Emrys::drawSamples(initial.toDensity().value(), 10, rng)};
    expectMoves(
        "ParticleFilter of fixedStep()",
        countsOf([&] {
            return Emrys::ParticleFilter{Emrys::fixedStep(makeModel(), 0.1), particles};
        }),
        3
    );
    // The FixedStepModel, which holds no cache, the FixedStepModel that holds those the form reads, and the filter.
    expectMoves(
        "KalmanFilter of a FixedStepModel",
        countsOf([] {
            return Emrys::KalmanFilter{Emrys::FixedStepModel{makeModel(), State{}, 0.1}, makeInitial()};
        }),
        3
    );
    expectMoves(
        "SqrtKalmanFilter of a FixedStepModel",
        countsOf([] {
            return Emrys::SqrtKalmanFilter{
                Emrys::FixedStepModel{makeModel(), State{}, 0.1},
                Emrys::toSqrt(makeInitial()).value()
            };
        }),
        3
    );
    // Each of two models: its alternative and the ByMode; then the switching model and the recursion.
    auto const twoModes = [] {
        return Emrys::byMode<Regime>(Emrys::when<Slow>(makeModel()), Emrys::when<Fast>(makeModel()));
    };
    expectMoves(
        "byMode()",
        countsOf(
            twoModes,
            [] {
                return makeModel();
            },
            2
        ),
        4
    );
    using Chain = Emrys::ContinuousTimeMarkovChain<Regime>;
    expectMoves(
        "ImmFilter of a byMode()",
        countsOf(
            [&] {
                return Emrys::ImmFilter{Chain{}, twoModes(), makeHybrid()};
            },
            [] {
                return makeModel();
            },
            2
        ),
        8
    );
    expectMoves(
        "ImmFilter of a byMode() with withMethod()",
        countsOf(
            [] {
                return Emrys::ImmFilter{
                    Chain{},
                    Emrys::byMode<Regime>(
                        Emrys::when<Slow>(makeModel()),
                        Emrys::when<Fast>(Emrys::withMethod(makeModel(), methods::unscented()))
                    ),
                    makeHybrid()
                };
            },
            [] {
                return makeModel();
            },
            2
        ),
        9
    );
    // The unbound step, the switching model of it, the FixedStepModel it is bound to there, and the recursion.
    expectMoves(
        "ImmFilter of fixedStep()",
        countsOf([] {
            return Emrys::ImmFilter{
                Emrys::MarkovChain<Regime>::persistent(0.9),
                Emrys::fixedStep(makeModel(), 0.1),
                makeHybrid()
            };
        }),
        4
    );
    // The placed step or function and the placed model.
    expectMoves(
        "on()",
        countsOf([] {
            return Emrys::on<Target>(makeModel());
        }),
        2
    );
    expectMoves(
        "onEach()",
        countsOf([] {
            return Emrys::onEach<Targets>(makeModel());
        }),
        2
    );
    expectMoves(
        "on() of a measurement model",
        measurementCountsOf([] {
            return Emrys::on<Target>(makeMeasurement());
        }),
        2
    );
    // Each of two models: the blockwise model's function and the blockwise model.
    expectMoves(
        "blockwise() of measurement models",
        measurementCountsOf(
            [] {
                return Emrys::blockwise(makeMeasurement(), makeMeasurement<Bearing>());
            },
            2
        ),
        4
    );
}

// Each filter built from a model made in its constructor's argument moves the model once, into the member that
// keeps it, and never copies it.
TEST(ModelMoves, EachFilterMovesItsModelOnce)
{
    auto const expectMoves = [](char const * name, Counts const & c) {
        EXPECT_EQ(c.copies, 0) << name;
        EXPECT_EQ(c.moves, 1) << name;
    };
    expectMoves("KalmanFilter", countsOf([] {
                    return Emrys::KalmanFilter{makeModel(), makeInitial()};
                }));
    expectMoves("KalmanFilter, method", countsOf([] {
                    return Emrys::KalmanFilter{makeModel(), makeInitial(), methods::unscented()};
                }));
    expectMoves("KalmanFilter, upkeep", countsOf([] {
                    return Emrys::KalmanFilter{makeModel(), makeInitial(), Emrys::upkeep::repairCovariance()};
                }));
    expectMoves("SqrtKalmanFilter", countsOf([] {
                    return Emrys::SqrtKalmanFilter{makeModel(), Emrys::toSqrt(makeInitial()).value()};
                }));
    expectMoves("UdKalmanFilter", countsOf([] {
                    return Emrys::UdKalmanFilter{makeModel(), Emrys::toUd(makeInitial()).value()};
                }));
    expectMoves("InfoFilter", countsOf([] {
                    return Emrys::InfoFilter{makeModel(), Emrys::toInfo(makeInitial()).value()};
                }));
    expectMoves("SqrtInfoFilter", countsOf([] {
                    return Emrys::SqrtInfoFilter{makeModel(), Emrys::toSqrtInfo(makeInitial()).value()};
                }));
    auto mixture = Emrys::GaussianMixtureParams<State>{State{}};
    mixture.add(0.0, Vector4{0, 0, 1, 0.5}, Matrix4::Identity());
    expectMoves("GaussianMixtureFilter", countsOf([&] {
                    return Emrys::GaussianMixtureFilter{makeModel(), mixture};
                }));
    expectMoves("MixtureFilter, upkeep", countsOf([&] {
                    return Emrys::MixtureFilter{makeModel(), mixture, Emrys::upkeep::pruneToSize(1)};
                }));
    auto rng = std::mt19937_64{1};
    auto const initial = makeInitial();
    auto const particles = Emrys::ParticleSet<State>{Emrys::drawSamples(initial.toDensity().value(), 10, rng)};
    expectMoves("ParticleFilter", countsOf([&] {
                    return Emrys::ParticleFilter{makeModel(), particles};
                }));
    auto const drawn = Emrys::drawParticleGaussian<Position>(makeInitial(), 10, rng);
    expectMoves("RbParticleFilter", countsOf([&] {
                    return Emrys::RbParticleFilter{makeModel(), drawn};
                }));
    expectMoves("RbParticleFilter, upkeep", countsOf([&] {
                    return Emrys::RbParticleFilter{makeModel(), drawn, Emrys::upkeep::resample(rng)};
                }));
    using Whole = Composite<Cell, Position, Velocity>;
    auto const grid =
        Emrys::regularGrid<Whole, Cell>(Eigen::Matrix<double, 1, 1>{0.0}, Eigen::Matrix<double, 1, 1>{1.0}, {4});
    expectMoves("RbPointMassFilter", countsOf([&] {
                    return Emrys::RbPointMassFilter{makeModel(), Emrys::GridGaussianParams{grid, makeInitial()}};
                }));
    expectMoves("RbPointMassFilter, upkeep", countsOf([&] {
                    return Emrys::RbPointMassFilter{
                        makeModel(),
                        Emrys::GridGaussianParams{grid, makeInitial()},
                        Emrys::upkeep::pruneToSize(2)
                    };
                }));
}

// A filter built from a chain and a motion moves the motion into the switching model it makes, and the
// switching model into its recursion: twice, and never a copy.
TEST(ModelMoves, ASwitchingFilterMovesItsMotionTwice)
{
    auto const expectMoves = [](char const * name, Counts const & c) {
        EXPECT_EQ(c.copies, 0) << name;
        EXPECT_EQ(c.moves, 2) << name;
    };
    using Chain = Emrys::ContinuousTimeMarkovChain<Regime>;
    expectMoves("ImmFilter", countsOf([] {
                    return Emrys::ImmFilter{Chain{}, makeModel(), makeHybrid()};
                }));
    expectMoves("ImmFilter, upkeep", countsOf([] {
                    return Emrys::ImmFilter{Chain{}, makeModel(), makeHybrid(), Emrys::upkeep::floorModes(0.01)};
                }));
    expectMoves("AmmFilter", countsOf([] {
                    return Emrys::AmmFilter{makeModel(), makeHybrid()};
                }));
    expectMoves("AmmFilter, upkeep", countsOf([] {
                    return Emrys::AmmFilter{makeModel(), makeHybrid(), Emrys::upkeep::floorModes(0.01)};
                }));
    auto prior = Emrys::MixtureParams<Emrys::HybridGaussian<State, Regime>>{State{}};
    prior.add(0.0, makeHybrid());
    expectMoves("MixtureFilter of IMMs", countsOf([&] {
                    return Emrys::MixtureFilter{Chain{}, makeModel(), prior};
                }));
    using Whole = Composite<Cell, Position, Velocity>;
    auto const grid =
        Emrys::regularGrid<Whole, Cell>(Eigen::Matrix<double, 1, 1>{0.0}, Eigen::Matrix<double, 1, 1>{1.0}, {4});
    expectMoves(
        "RbPointMassFilter",
        countsOf([&] {
            return Emrys::RbPointMassFilter{Chain{}, makeModel(), Emrys::GridGaussianParams{grid, makeHybrid()}};
        })
    );
}
