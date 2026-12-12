// How many times a filter's constructor moves or copies the process model it is given [moved-models]: a model
// of fixed-size matrices moves by copying them, so each move past the one into the filter's member is a copy
// of the model. Headers under test: the filters' constructors in Filters/, the recursions they build, and
// SwitchingModel's constructors.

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

}  // namespace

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
                    return Emrys::RbPointMassFilter{makeModel(), grid, makeInitial()};
                }));
    expectMoves("RbPointMassFilter, upkeep", countsOf([&] {
                    return Emrys::RbPointMassFilter{makeModel(), grid, makeInitial(), Emrys::upkeep::pruneToSize(2)};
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
    expectMoves("RbPointMassFilter", countsOf([&] {
                    return Emrys::RbPointMassFilter{Chain{}, makeModel(), grid, makeHybrid()};
                }));
}
