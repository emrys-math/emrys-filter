// The Models/ operations whose code reads the scalar's precision, in float: PosteriorCramerRaoBound::covariance()
// tells information from rounding by a tolerance of eight epsilon per coordinate (Models/CramerRao.h), and an
// EmissionTable accepts a row that sums to one within the scalar's dummy_precision() (Models/Emission.h). The other
// operations of Models/ take their scalar from their inputs and branch on no property of it, which the float tests of
// the model's step, of the sigma-point transforms, and of the monitors show for their own code. Expected values are
// the double results, to float rounding, and the values the double table gives. A measurement model's output space,
// found by calling its function, is found in the scalar of the state it updates.

#include <EmrysFilter/Models/CramerRao.h>
#include <EmrysFilter/Models/Emission.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>

#include <gtest/gtest.h>

#include <cmath>

using Emrys::additiveNoise;
using Emrys::affine;
using Emrys::block;
using Emrys::Composite;
using Emrys::ConstantVelocity;
using Emrys::EmissionTable;
using Emrys::GaussianError;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::measurementModel;
using Emrys::Named;
using Emrys::observe;
using Emrys::on;
using Emrys::path;
using Emrys::PosteriorCramerRaoBound;
using Emrys::reads;
using Emrys::update;

namespace
{

struct Position : Linear<2>
{};

struct Velocity : Linear<2>
{};

using State = Composite<Position, Velocity>;

template <typename Scalar>
auto
positionFix()
{
    using Matrix2 = Eigen::Matrix<Scalar, 2, 2>;
    return measurementModel(
        affine(on<Position>(Matrix2::Identity().eval())),
        additiveNoise(
            GaussianParams<Linear<2>, Scalar>{
                Eigen::Matrix<Scalar, 2, 1>::Zero().eval(),
                Matrix2{{Scalar(1), Scalar(0.2)}, {Scalar(0.2), Scalar(0.8)}}
            }
        )
    );
}

struct Rain
{};

struct Dry
{};

struct Weather : Named<Rain, Dry>
{};

struct Umbrella
{};

struct NoUmbrella
{};

struct Sighting : Named<Umbrella, NoUmbrella>
{};

}  // namespace

// A bound in float, from no information, is singular after one step and one fix of the position, which leaves
// rounding of float where the velocity's information is, and has an inverse after a second, as the double bound
// does, whose covariance the float one equals to float rounding: 3e-5 relative to the double covariance's norm,
// where the worst seen is 2.6e-6, about 20 times float's epsilon, and a wrong information step is of order one.
TEST(FloatScalar, ACramerRaoBoundTellsRoundingFromInformation)
{
    using Matrix4f = Eigen::Matrix4f;
    auto const model = ConstantVelocity<Position, Velocity, float>{0.1f};
    auto const fix = positionFix<float>();
    auto bound = PosteriorCramerRaoBound<State, float>{State{}, Matrix4f::Zero().eval()};
    Eigen::Vector4f const truth = Eigen::Vector4f::Zero();
    EXPECT_EQ(bound.covariance().error(), GaussianError::Singular);
    ASSERT_TRUE(bound.propagate(model, truth, 1.0f).has_value());
    ASSERT_TRUE(bound.update(truth, fix).has_value());
    EXPECT_EQ(bound.covariance().error_or(GaussianError::NotPositiveDefinite), GaussianError::Singular);
    ASSERT_TRUE(bound.propagate(model, truth, 1.0f).has_value());
    ASSERT_TRUE(bound.update(truth, fix).has_value());
    auto const covariance = bound.covariance();
    ASSERT_TRUE(covariance.has_value());

    auto exact = PosteriorCramerRaoBound<State>{State{}, Eigen::Matrix4d::Zero().eval()};
    auto const exactModel = ConstantVelocity<Position, Velocity>{0.1};
    auto const exactFix = positionFix<double>();
    for (int k = 0; k < 2; ++k)
    {
        ASSERT_TRUE(exact.propagate(exactModel, Eigen::Vector4d::Zero().eval(), 1.0).has_value());
        ASSERT_TRUE(exact.update(Eigen::Vector4d::Zero().eval(), exactFix).has_value());
    }
    auto const expected = exact.covariance();
    ASSERT_TRUE(expected.has_value());
    EXPECT_LT((covariance->cast<double>() - *expected).norm() / expected->norm(), 3e-5);
}

// A measurement function written for float alone, whose model names no output space, gives the output space by
// what it returns, and updates a float Gaussian, with additive noise and without: the space is found by calling the
// function in the state's scalar, not in double, where its float constants would mix scalars.
TEST(FloatScalar, AFunctionWrittenForFloatAloneGivesItsOutputSpace)
{
    Eigen::Vector2f const left{-10.0f, 0.0f};
    Eigen::Vector2f const right{10.0f, 0.0f};
    auto const ranges = [left, right](auto const & inSpace, auto const &, auto const & x) {
        auto const position = block<Position>(inSpace, x);
        return Eigen::Vector2f{(position - left).norm(), (position - right).norm()};
    };
    auto const noisy =
        measurementModel(ranges, reads(path<Position>), additiveNoise(Eigen::Matrix2f::Identity().eval()));
    auto const exact = measurementModel(ranges, reads(path<Position>));
    auto const prior =
        GaussianParams<State, float>{Eigen::Vector4f{1.0f, 2.0f, 0.0f, 0.0f}, Eigen::Matrix4f::Identity().eval()};
    Eigen::Vector2f const z{11.0f, 9.0f};
    auto const byNoisy = update(prior, observe(Emrys::methods::unscented(), noisy, z));
    auto const byExact = update(prior, observe(Emrys::methods::unscented(), exact, z));
    ASSERT_TRUE(byNoisy.has_value());
    ASSERT_TRUE(byExact.has_value());
    EXPECT_EQ(byNoisy->branches.front().innovation.residual().size(), 2);
    EXPECT_EQ(byExact->branches.front().innovation.residual().size(), 2);
}

// A table of float probabilities takes rows whose sums are one to float's precision, and gives the logarithms of
// the column an observation names.
TEST(FloatScalar, AnEmissionTableOfFloatsTakesRowsThatSumToOneToFloatPrecision)
{
    Eigen::Matrix2f probabilities;
    probabilities << 0.9f, 0.1f, 0.2f, 0.8f;
    auto const table = EmissionTable<Weather, Sighting, float>::create(probabilities).value();
    auto observation = table.observe(0);
    Eigen::Array2f logLikelihoods;
    observation.logLikelihoods(Weather{}, logLikelihoods);
    EXPECT_FLOAT_EQ(logLikelihoods(0), std::log(0.9f));
    EXPECT_FLOAT_EQ(logLikelihoods(1), std::log(0.2f));
}
