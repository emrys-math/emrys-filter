// Additive noise given by a Variance or a StandardDeviation, or by the arguments of a Gaussian ([zero-mean-gaussians]):
// unplaced, it is the diagonal of its variances over the output's differences; placed by on() and onEach(), on every
// repetition or on selected ones, it is the diagonal of the parts when every part is diagonal, and the zero-mean
// Gaussian of them beside a dense part; on() of a mean and a covariance places a biased part; and on an output whose
// differences have other sizes than its values, the variances go to the rows of their blocks. A measurement model
// takes the noise as it takes a covariance. Headers under test: Spaces/TagPath.h, Models/NamedArguments.h.

#include <EmrysFilter/Models/Likelihood.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/MeasurementModel.h>
#include <EmrysFilter/Spaces/TagPath.h>
#include <EmrysFilter/Spaces/UnitQuaternion.h>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <type_traits>

using Emrys::additiveNoise;
using Emrys::Composite;
using Emrys::Linear;
using Emrys::on;
using Emrys::onEach;
using Emrys::path;
using Emrys::StandardDeviation;
using Emrys::Variance;
using Emrys::internal::placeNoise;

namespace
{

struct Range : Linear<1>
{};

struct Bearing : Emrys::RadiansPi<>
{};

using RangeBearing = Composite<Range, Bearing>;

struct Fix : Linear<2>
{};

struct Fixes : Emrys::Repeated<Fix, 4>
{
    using Repeated::Repeated;
};

struct Attitude : Emrys::UnitQuaternion<>
{};

using Reading = Composite<Attitude, Range>;

struct Position : Linear<2>
{};

using Plane = Composite<Position>;

// A fix of the position, z = x + v, with the noise given.
template <typename Noise>
auto
fixModel(Noise const & noise)
{
    return Emrys::measurementModel(
        [](auto const & inSpace, auto const &, auto const & x) {
            return Emrys::block<Position>(inSpace, x);
        },
        Emrys::reads(path<Position>),
        additiveNoise(noise)
    );
}

}  // namespace

// Unplaced, a Variance or a StandardDeviation is the diagonal of its variances over the output's differences, a scalar
// on every axis, which is held as a ScaledIdentity.
TEST(ZeroMeanNoise, UnplacedIsTheDiagonalOfItsVariances)
{
    auto const scalar = placeNoise(Linear<3>{}, additiveNoise(StandardDeviation{0.5}));
    static_assert(std::is_same_v<decltype(scalar)::Distribution, Emrys::internal::ScaledIdentity<double, 3, 3>>);
    EXPECT_EQ(scalar.distribution().diagonal(), Eigen::Vector3d::Constant(0.25));

    auto const vector = placeNoise(RangeBearing{}, additiveNoise(Variance{Eigen::Vector2f{0.04F, 0.0009F}}));
    static_assert(std::is_same_v<decltype(vector)::Distribution, Eigen::DiagonalMatrix<float, 2, 2>>);
    EXPECT_EQ(vector.distribution().diagonal(), (Eigen::Vector2f{0.04F, 0.0009F}));

    auto const runTime = placeNoise(Linear<Eigen::Dynamic, 6>{4}, additiveNoise(Variance{2.0}));
    EXPECT_EQ(runTime.distribution().diagonal(), Eigen::VectorXd::Constant(4, 2.0));
}

// Placed, the parts are the diagonal of their variances when each is a Variance, a StandardDeviation, or a diagonal,
// on every repetition and on selected ones; beside a dense part they make a dense zero-mean Gaussian.
TEST(ZeroMeanNoise, PlacedPartsAreDiagonalOrDense)
{
    auto const parts =
        placeNoise(RangeBearing{}, additiveNoise(on<Range>(StandardDeviation{0.2}), on<Bearing>(Variance{0.0009})));
    static_assert(std::is_same_v<decltype(parts)::Distribution, Eigen::DiagonalMatrix<double, 2, 2>>);
    EXPECT_NEAR(parts.distribution().diagonal()(0), 0.04, 1e-17);
    EXPECT_EQ(parts.distribution().diagonal()(1), 0.0009);

    auto const each = placeNoise(Fixes{Fix{}, 3}, additiveNoise(onEach<Fixes>(Variance{Eigen::Vector2d{1.0, 2.0}})));
    auto expected = Eigen::VectorXd(6);
    expected << 1.0, 2.0, 1.0, 2.0, 1.0, 2.0;
    EXPECT_EQ(each.distribution().diagonal(), expected);

    auto const selected = placeNoise(
        Fixes{Fix{}, 3},
        additiveNoise(
            onEach(
                path<Fixes>[std::array{0, 2}],
                Variance {
                    1.0
                }
            ),
            on(path<Fixes>[1], StandardDeviation{3.0})
        )
    );
    expected << 1.0, 1.0, 9.0, 9.0, 1.0, 1.0;
    EXPECT_EQ(selected.distribution().diagonal(), expected);

    auto const mixed = placeNoise(
        RangeBearing{},
        additiveNoise(on<Range>(Eigen::Matrix<double, 1, 1>{0.04}), on<Bearing>(Variance{0.0009}))
    );
    static_assert(!Emrys::DiagonalExpression<decltype(mixed)::Distribution>);
    EXPECT_EQ(mixed.distribution().mean(), Eigen::Vector2d::Zero());
    EXPECT_EQ(mixed.distribution().covarianceLower(), Eigen::Matrix2d(Eigen::Vector2d{0.04, 0.0009}.asDiagonal()));
}

// on() of a mean and a covariance places a biased part, which the noise's mean then holds.
TEST(ZeroMeanNoise, OnOfSeveralArgumentsPlacesABiasedPart)
{
    auto const biased = placeNoise(
        RangeBearing{},
        additiveNoise(
            on<Range>(Eigen::Matrix<double, 1, 1>{0.3}, Eigen::Matrix<double, 1, 1>{0.04}),
            on<Bearing>(Variance{0.0009})
        )
    );
    EXPECT_EQ(biased.distribution().mean(), (Eigen::Vector2d{0.3, 0.0}));
    EXPECT_EQ(biased.distribution().covarianceLower(), Eigen::Matrix2d(Eigen::Vector2d{0.04, 0.0009}.asDiagonal()));
}

// On an output with a quaternion, whose differences are fewer than its values, the variances go to the rows of their
// blocks' differences.
TEST(ZeroMeanNoise, PlacedOnAnOutputOfOtherSizes)
{
    auto const noise =
        placeNoise(Reading{}, additiveNoise(on<Attitude>(StandardDeviation{0.1}), on<Range>(Variance{0.04})));
    auto expected = Eigen::Vector4d{0.01, 0.01, 0.01, 0.04};
    EXPECT_EQ(noise.distribution().mean(), Eigen::Vector4d::Zero());
    EXPECT_LT((noise.distribution().covarianceLower() - Eigen::Matrix4d(expected.asDiagonal())).norm(), 1e-17);
}

// A measurement model takes a Variance or a StandardDeviation as it takes the diagonal of its variances: each gives one
// likelihood at points.
TEST(ZeroMeanNoise, AMeasurementModelTakesIt)
{
    Eigen::Matrix<double, 2, Eigen::Dynamic> const states =
        3.0 * Eigen::Matrix<double, 2, Eigen::Dynamic>::Random(2, 5);
    auto const z = Eigen::Vector2d{0.5, -0.25};
    auto const fromDiagonal =
        Emrys::logLikelihoods<Plane>(Emrys::observe(fixModel(Eigen::Vector2d{1.0, 0.64}.asDiagonal()), z), states);
    auto const fromVariance =
        Emrys::logLikelihoods<Plane>(Emrys::observe(fixModel(Variance{Eigen::Vector2d{1.0, 0.64}}), z), states);
    auto const fromDeviation =
        Emrys::logLikelihoods<Plane>(Emrys::observe(fixModel(StandardDeviation{Eigen::Vector2d{1.0, 0.8}}), z), states);
    for (Eigen::Index j = 0; j < states.cols(); ++j)
    {
        EXPECT_EQ(fromVariance(j), fromDiagonal(j));
        EXPECT_NEAR(fromDeviation(j), fromDiagonal(j), 1e-12 * std::abs(fromDiagonal(j)));
    }
}
