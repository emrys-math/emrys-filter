// ColoredNoise and ColoredNoiseStates against the same state built by hand: the model, its space, and its output equal
// the hand-built state of one tag per piece's block, its blockwise() of the pieces' own models, and the affine()
// columns of each block's weight, for every kind of piece but the general one and two coordinates a state, under
// propagation and update; output() of a vector is its columns; each piece is named by its position; and a cascade of
// pieces is the type OuCascadeOf names. Headers under test: Models/ColoredNoise.h, Models/ProcessModel.h. The evidence
// for [colored-noise], with colored_noise_steps.cpp and colored_noise_stationary.cpp.

#include "Models/colored_noise_problem.h"

#include <type_traits>

using namespace EmrysTest::Colored;

// The model, its space, and its output equal the hand-built state of a tag per block, the pieces' own models side by
// side, and a column per block: the propagation's mean and covariance and the update's, under a short step and a long
// one, to rounding.
TEST(ColoredNoise, IsTheHandBuiltStateModelAndOutput)
{
    auto const model = Emrys::blockwise(RandomWalk<Position>{0.05}, gyroError());
    auto const hand = handBuilt();
    auto const prior = GaussianParams<State>{State{}, priorMean(), priorCovariance()};
    auto const handPrior = GaussianParams<HandState>{HandState{}, priorMean(), priorCovariance()};
    for (double const dt : {0.05, 3.0})
    {
        auto const propagated = Emrys::propagate(methods::linearized(), prior, model, dt);
        auto const expected = Emrys::propagate(methods::linearized(), handPrior, hand, dt);
        HandMatrix const covariance = covarianceOf(propagated);
        HandMatrix const expectedCovariance = covarianceOf(expected);
        EXPECT_LT((propagated.mean() - expected.mean()).norm(), 1e-13 * expected.mean().norm()) << dt;
        EXPECT_LT((covariance - expectedCovariance).norm(), 1e-13 * expectedCovariance.norm()) << dt;

        Eigen::Matrix2d const identity = Eigen::Matrix2d::Identity();
        auto const measured = Emrys::measurementModel(
            Emrys::affine(Emrys::on<Position>(sensor), gyroError().output()),
            Emrys::additiveNoise(sensorNoise)
        );
        auto const handMeasured = Emrys::measurementModel(
            Emrys::affine(
                Emrys::on<Position>(sensor),
                Emrys::on<Walk>(identity),
                Emrys::on<Slow>(identity),
                Emrys::on<Swing>(identity),
                Emrys::on<SwingRate>(Eigen::Matrix2d{0.3 * identity}),
                Emrys::on<Top>(identity),
                Emrys::on<Middle>(Eigen::Matrix2d{0.5 * identity}),
                Emrys::on<Bottom>(Eigen::Matrix2d{0.25 * identity}),
                Emrys::on<Upper>(identity),
                Emrys::on<Held>(Eigen::Matrix2d::Zero())
            ),
            Emrys::additiveNoise(sensorNoise)
        );
        auto const reading = Eigen::Vector2d{0.4, -0.7};
        auto const updated = Emrys::update(propagated, Emrys::observe(methods::linearized(), measured, reading));
        auto const handUpdated = Emrys::update(expected, Emrys::observe(methods::linearized(), handMeasured, reading));
        ASSERT_TRUE(updated);
        ASSERT_TRUE(handUpdated);
        auto const & posterior = updated->branches[0].posterior;
        auto const & handPosterior = handUpdated->branches[0].posterior;
        EXPECT_LT((posterior.mean() - handPosterior.mean()).norm(), 1e-12 * handPosterior.mean().norm()) << dt;
        EXPECT_LT(
            (covarianceOf(posterior) - covarianceOf(handPosterior)).norm(),
            1e-12 * covarianceOf(handPosterior).norm()
        ) << dt;
    }
}

// Each piece's default output is its first state, and weighted() gives one weight per state; the output matrix is the
// weights on the identity of each state's coordinates, and output() of a vector is that matrix times it.
TEST(ColoredNoise, WeighsEachStateOfItsOutput)
{
    auto const model = gyroError();
    static_assert(decltype(model)::Dimension == 2);
    static_assert(decltype(model)::StateCount == 9);
    static_assert(GyroError::PieceCount == 5);
    Eigen::Matrix<double, 1, 9> const expected{{1.0, 1.0, 1.0, 0.3, 1.0, 0.5, 0.25, 1.0, 0.0}};
    EXPECT_EQ(model.weights(), expected);

    Eigen::Matrix<double, 2, 18> const c = model.outputMatrix();
    for (int j = 0; j < 9; ++j)
    {
        EXPECT_EQ(c.middleCols<2>(2 * j), expected(j) * Eigen::Matrix2d::Identity()) << j;
    }
    Eigen::Matrix<double, 18, 1> const states = priorMean().tail<18>();
    EXPECT_LT((model.output(states) - c * states).norm(), 1e-15);
    static_assert(std::is_same_v<decltype(model.output(Eigen::VectorXf::Zero(18))), Eigen::Vector2f>);
}

// A function that reads the block and gives its output by output(states) measures what the output's columns do: under
// Linearized, which differentiates the function, the posteriors agree to rounding.
TEST(ColoredNoise, ItsOutputOfAVectorIsItsColumns)
{
    auto const noise = gyroError();
    auto const prior = GaussianParams<State>{State{}, priorMean(), priorCovariance()};
    auto const columns = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(sensor), noise.output()),
        Emrys::additiveNoise(sensorNoise)
    );
    auto const function = Emrys::measurementModel(
        [&noise]<typename T>(auto const & inSpace, auto const & x) {
            Eigen::Matrix<T, 2, 1> result = sensor.cast<T>() * Emrys::block<Position>(inSpace, x)
                                          + noise.output(Emrys::block<GyroError>(inSpace, x));
            return result;
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<GyroError>),
        Emrys::additiveNoise(sensorNoise)
    );
    auto const reading = Eigen::Vector2d{0.4, -0.7};
    auto const a = Emrys::update(prior, Emrys::observe(methods::linearized(), columns, reading));
    auto const b = Emrys::update(prior, Emrys::observe(methods::linearized(), function, reading));
    ASSERT_TRUE(a);
    ASSERT_TRUE(b);
    EXPECT_LT((a->branches[0].posterior.mean() - b->branches[0].posterior.mean()).norm(), 1e-12);
    EXPECT_LT((covarianceOf(a->branches[0].posterior) - covarianceOf(b->branches[0].posterior)).norm(), 1e-12);
}

// Piece<K> names the block of piece K: the oscillator's value and rate, after the walk and the Ornstein-Uhlenbeck
// process, each two coordinates.
TEST(ColoredNoise, NamesEachPieceByPosition)
{
    HandVector const x = priorMean();
    using Swinging = Emrys::TagPath<GyroError, GyroError::Piece<2>>;
    Eigen::Vector4d const piece = Emrys::block<Swinging>(State{}, x);
    EXPECT_EQ(piece, x.segment<4>(6));
    using Cascading = Emrys::TagPath<GyroError, GyroError::Piece<3>>;
    EXPECT_EQ(Emrys::block<Cascading>(State{}, x).size(), 6);
}

// A cascade of items with no path is the type OuCascadeOf names, and its layers and bottom end in tags of their own.
TEST(ColoredNoise, ACascadeOfPiecesIsItsOwnKind)
{
    auto const cascade = Emrys::ouCascade(
        OuProcess<>{TimeConstant{topTime}, StationaryVariance{topVariance}},
        OuProcess<>{TimeConstant{middleTime}, StationaryVariance{middleVariance}},
        RandomWalk<>{bottomDensity}
    );
    static_assert(std::is_same_v<std::remove_const_t<decltype(cascade)>, WalkCascade>);
    EXPECT_EQ(cascade.timeConstants()[1], middleTime);
    EXPECT_EQ(cascade.spectralDensity()(0, 0), bottomDensity);
}
