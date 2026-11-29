// The Models/ operations whose code reads the scalar's precision, in float: PosteriorCramerRaoBound::covariance()
// tells information from rounding by a tolerance of eight epsilon per coordinate (Models/CramerRao.h), and an
// EmissionTable accepts a row that sums to one within the scalar's dummy_precision() (Models/Emission.h). The other
// operations of Models/ take their scalar from their inputs and branch on no property of it, which the float tests of
// the model's step, of the sigma-point transforms, and of the monitors show for their own code. Expected values are
// the double results, to float rounding, and the values the double table gives.

#include <EmrysFilter/Models/CramerRao.h>
#include <EmrysFilter/Models/Emission.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>

#include <gtest/gtest.h>

#include <cmath>

using Emrys::additiveNoise;
using Emrys::affineIn;
using Emrys::Composite;
using Emrys::ConstantVelocity;
using Emrys::EmissionTable;
using Emrys::Finite;
using Emrys::GaussianError;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::measurementModel;
using Emrys::Named;
using Emrys::on;
using Emrys::PosteriorCramerRaoBound;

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
        affineIn(on<Position>(Matrix2::Identity().eval())),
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
    ASSERT_TRUE(bound.predict(model, truth, 1.0f).has_value());
    ASSERT_TRUE(bound.update(truth, fix).has_value());
    EXPECT_EQ(bound.covariance().error_or(GaussianError::NotPositiveDefinite), GaussianError::Singular);
    ASSERT_TRUE(bound.predict(model, truth, 1.0f).has_value());
    ASSERT_TRUE(bound.update(truth, fix).has_value());
    auto const covariance = bound.covariance();
    ASSERT_TRUE(covariance.has_value());

    auto exact = PosteriorCramerRaoBound<State>{State{}, Eigen::Matrix4d::Zero().eval()};
    auto const exactModel = ConstantVelocity<Position, Velocity>{0.1};
    auto const exactFix = positionFix<double>();
    for (int k = 0; k < 2; ++k)
    {
        ASSERT_TRUE(exact.predict(exactModel, Eigen::Vector4d::Zero().eval(), 1.0).has_value());
        ASSERT_TRUE(exact.update(Eigen::Vector4d::Zero().eval(), exactFix).has_value());
    }
    auto const expected = exact.covariance();
    ASSERT_TRUE(expected.has_value());
    EXPECT_LT((covariance->cast<double>() - *expected).norm() / expected->norm(), 3e-5);
}

// A table of float probabilities takes rows whose sums are one to float's precision, and gives the logarithms of
// the column an observation names.
TEST(FloatScalar, AnEmissionTableOfFloatsTakesRowsThatSumToOneToFloatPrecision)
{
    Eigen::Matrix2f probabilities;
    probabilities << 0.9f, 0.1f, 0.2f, 0.8f;
    auto const table = EmissionTable<Weather, Sighting, float>{Weather{}, Sighting{}, probabilities};
    auto observation = table.observe(0);
    Eigen::Array2f logLikelihoods;
    observation.logLikelihoods(Weather{}, logLikelihoods);
    EXPECT_FLOAT_EQ(logLikelihoods(0), std::log(0.9f));
    EXPECT_FLOAT_EQ(logLikelihoods(1), std::log(0.2f));
}
