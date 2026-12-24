// A zero-mean Gaussian from its covariance alone ([zero-mean-gaussians]): each form of the Gaussian takes one argument,
// a matrix of its own kind, a Variance, or a StandardDeviation, with or without its space, and has the identity of its
// space as its mean, a resizable space sized by the argument; each form takes a mean with a Variance or a
// StandardDeviation too, a resizable space sized by the mean; a Product builds the factor that on() and onEach() give
// it from one such argument or from the arguments of GaussianParams, in the block's space, on selected repetitions too.
// Headers under test: Distributions/ZeroMean.h, the constructors of the five forms, and Distributions/Product.h.

#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/InfoGaussian.h>
#include <EmrysFilter/Distributions/Product.h>
#include <EmrysFilter/Distributions/SqrtGaussian.h>
#include <EmrysFilter/Distributions/SqrtInfoGaussian.h>
#include <EmrysFilter/Distributions/UdGaussian.h>
#include <EmrysFilter/Spaces/UnitQuaternion.h>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <type_traits>

#include "relative_difference.h"

using Emrys::Composite;
using Emrys::GaussianParams;
using Emrys::InfoGaussianParams;
using Emrys::Linear;
using Emrys::on;
using Emrys::onEach;
using Emrys::path;
using Emrys::Product;
using Emrys::SqrtGaussianParams;
using Emrys::SqrtInfoGaussianParams;
using Emrys::StandardDeviation;
using Emrys::UdGaussianParams;
using Emrys::Variance;
using EmrysTest::relativeDifference;

namespace
{

struct Position : Linear<2>
{};

struct Attitude : Emrys::UnitQuaternion<>
{};

struct Bias : Linear<3>
{};

/// a resizable block
struct Landmarks : Linear<Eigen::Dynamic, 8>
{
    using Linear::Linear;
};

struct Landmark : Linear<2>
{};

struct Map : Emrys::Repeated<Landmark, 8>
{
    using Repeated::Repeated;
};

using State = Composite<Position, Attitude, Bias>;

/// The covariance of \a form, which each form gives.
template <typename Form>
Eigen::MatrixXd
covarianceOf(Form const & form)
{
    auto const covariance = form.covariance();
    EXPECT_TRUE(covariance.has_value());
    return covariance.value_or(Eigen::MatrixXd{});
}

/// The covariance of \a moments, the moments of a Product, from its lower triangle.
template <typename Moments>
Eigen::MatrixXd
lowerOf(Moments const & moments)
{
    return Eigen::MatrixXd(moments.covarianceLower().template selfadjointView<Eigen::Lower>());
}

/// Checks that each of the five forms, built from \a argument alone, has a zero mean and \a covariance.
template <typename Space, typename Argument>
void
expectEachForm(Argument const & argument, Eigen::Matrix3d const & covariance)
{
    auto const moments = GaussianParams<Space>{argument};
    auto const root = SqrtGaussianParams<Space>{argument};
    auto const ud = UdGaussianParams<Space>{argument};
    auto const info = InfoGaussianParams<Space>{argument};
    auto const sqrtInfo = SqrtInfoGaussianParams<Space>{argument};
    EXPECT_EQ(moments.mean(), Eigen::Vector3d::Zero());
    EXPECT_EQ(root.mean(), Eigen::Vector3d::Zero());
    EXPECT_EQ(ud.mean(), Eigen::Vector3d::Zero());
    EXPECT_EQ(info.reference(), Eigen::Vector3d::Zero());
    EXPECT_EQ(info.infoVector(), Eigen::Vector3d::Zero());
    EXPECT_EQ(sqrtInfo.reference(), Eigen::Vector3d::Zero());
    EXPECT_EQ(sqrtInfo.whitenedOffset(), Eigen::Vector3d::Zero());
    for (Eigen::MatrixXd const & formed :
         {covarianceOf(moments), covarianceOf(root), covarianceOf(ud), covarianceOf(info), covarianceOf(sqrtInfo)})
    {
        EXPECT_LT(relativeDifference(formed, covariance), 1e-14);
    }
}

/// Checks that each of the five forms, built from \a mean and \a spread, has \a mean and \a covariance, the
/// information forms with the mean as their reference point.
template <typename Space, typename Spread>
void
expectEachFormWithMean(Eigen::Vector3d const & mean, Spread const & spread, Eigen::Matrix3d const & covariance)
{
    auto const moments = GaussianParams<Space>{mean, spread};
    auto const root = SqrtGaussianParams<Space>{mean, spread};
    auto const ud = UdGaussianParams<Space>{mean, spread};
    auto const info = InfoGaussianParams<Space>{mean, spread};
    auto const sqrtInfo = SqrtInfoGaussianParams<Space>{Space{}, mean, spread};
    EXPECT_EQ(moments.mean(), mean);
    EXPECT_EQ(root.mean(), mean);
    EXPECT_EQ(ud.mean(), mean);
    EXPECT_EQ(info.reference(), mean);
    EXPECT_EQ(info.infoVector(), Eigen::Vector3d::Zero());
    EXPECT_EQ(sqrtInfo.reference(), mean);
    EXPECT_EQ(sqrtInfo.whitenedOffset(), Eigen::Vector3d::Zero());
    for (Eigen::MatrixXd const & formed :
         {covarianceOf(moments), covarianceOf(root), covarianceOf(ud), covarianceOf(info), covarianceOf(sqrtInfo)})
    {
        EXPECT_LT(relativeDifference(formed, covariance), 1e-14);
    }
}

}  // namespace

// A Variance or a StandardDeviation, a scalar for every axis or a vector of one per axis, is the covariance of each
// form, and the square-root form holds the standard deviations as its root, not the roots of their squares.
TEST(ZeroMeanGaussian, EachFormTakesAVarianceOrAStandardDeviation)
{
    auto const quarter = Eigen::Matrix3d(0.25 * Eigen::Matrix3d::Identity());
    expectEachForm<Bias>(Variance{0.25}, quarter);
    expectEachForm<Bias>(StandardDeviation{0.5}, quarter);
    auto const variances = Eigen::Matrix3d(Eigen::Vector3d{1.0, 4.0, 9.0}.asDiagonal());
    expectEachForm<Bias>(Variance{Eigen::Vector3d{1.0, 4.0, 9.0}}, variances);
    expectEachForm<Bias>(StandardDeviation{Eigen::Vector3d{1.0, 2.0, 3.0}}, variances);

    auto const root = SqrtGaussianParams<Bias>{StandardDeviation{Eigen::Vector3d{1.0, 2.0, 3.0}}};
    EXPECT_EQ(root.root(), Eigen::Matrix3d(Eigen::Vector3d{1.0, 2.0, 3.0}.asDiagonal()));
    auto const sqrtInfo = SqrtInfoGaussianParams<Bias>{StandardDeviation{2.0}};
    EXPECT_EQ(sqrtInfo.infoRoot(), Eigen::Matrix3d(0.5 * Eigen::Matrix3d::Identity()));
    auto const ud = UdGaussianParams<Bias>{Variance{Eigen::Vector3d{1.0, 4.0, 9.0}}};
    EXPECT_EQ(ud.ud().unitUpper, Eigen::Matrix3d::Identity());
    EXPECT_EQ(ud.ud().diagonal, (Eigen::Vector3d{1.0, 4.0, 9.0}));
}

// Each form takes the matrix it holds: a covariance, dense or diagonal, a lower root, U and D, a precision, or an upper
// root of the precision, with the zero mean.
TEST(ZeroMeanGaussian, EachFormTakesItsOwnMatrix)
{
    auto const covariance = Eigen::Matrix3d{{4.0, 1.0, 0.0}, {1.0, 3.0, 0.5}, {0.0, 0.5, 2.0}};
    Eigen::Matrix3d const lower = covariance.llt().matrixL();
    Eigen::Matrix3d const precision = covariance.inverse();
    Eigen::Matrix3d const upper = precision.llt().matrixU();

    auto const moments = GaussianParams<Bias>{covariance};
    EXPECT_EQ(moments.mean(), Eigen::Vector3d::Zero());
    EXPECT_EQ(moments.covarianceLower(), covariance);
    auto const diagonal = GaussianParams<Bias>{Eigen::Vector3d{1.0, 2.0, 3.0}.asDiagonal()};
    EXPECT_EQ(covarianceOf(diagonal), Eigen::Matrix3d(Eigen::Vector3d{1.0, 2.0, 3.0}.asDiagonal()));
    EXPECT_LT(relativeDifference(covarianceOf(SqrtGaussianParams<Bias>{lower}), covariance), 1e-14);
    EXPECT_LT(relativeDifference(covarianceOf(InfoGaussianParams<Bias>{precision}), covariance), 1e-13);
    EXPECT_LT(relativeDifference(covarianceOf(SqrtInfoGaussianParams<Bias>{upper}), covariance), 1e-13);
    auto const factors = UdGaussianParams<Bias>::UdType{Eigen::Matrix3d::Identity(), Eigen::Vector3d{1.0, 2.0, 3.0}};
    EXPECT_EQ(
        covarianceOf(UdGaussianParams<Bias>{factors}),
        Eigen::Matrix3d(Eigen::Vector3d{1.0, 2.0, 3.0}.asDiagonal())
    );
}

// Each form takes its own matrix as a diagonal or as a scaled identity too, alone and after a mean or a reference
// point, and holds what it holds for the dense matrix. The U-D form's is the covariance itself, which is its own D.
TEST(ZeroMeanGaussian, EachFormTakesADiagonalAndAScaledIdentity)
{
    auto const entries = Eigen::Vector3d{1.0, 2.0, 4.0};
    auto const mean = Eigen::Vector3d{1.0, -2.0, 3.0};
    auto const zero = Eigen::Vector3d::Zero().eval();
    auto const check = [&](auto const & given) {
        Eigen::Matrix3d const dense = given;
        EXPECT_EQ(covarianceOf(GaussianParams<Bias>{given}), dense);
        EXPECT_EQ(covarianceOf(GaussianParams<Bias>{mean, given}), dense);
        EXPECT_EQ(SqrtGaussianParams<Bias>{given}.root(), dense);
        EXPECT_EQ((SqrtGaussianParams<Bias>{mean, given}.root()), dense);
        EXPECT_EQ((SqrtGaussianParams<Bias>{Bias{}, mean, given}.root()), dense);
        EXPECT_EQ(InfoGaussianParams<Bias>{given}.infoMatrix(), dense);
        EXPECT_EQ((InfoGaussianParams<Bias>{mean, given, zero}.infoMatrix()), dense);
        EXPECT_EQ((InfoGaussianParams<Bias>{Bias{}, mean, given, zero}.infoMatrix()), dense);
        EXPECT_EQ(SqrtInfoGaussianParams<Bias>{given}.infoRoot(), dense);
        EXPECT_EQ((SqrtInfoGaussianParams<Bias>{mean, given, zero}.infoRoot()), dense);
        for (auto const & ud :
             {UdGaussianParams<Bias>{given},
              UdGaussianParams<Bias>{Bias{}, given},
              UdGaussianParams<Bias>{mean, given},
              UdGaussianParams<Bias>{Bias{}, mean, given}})
        {
            EXPECT_EQ(ud.ud().unitUpper, Eigen::Matrix3d::Identity());
            EXPECT_EQ(ud.ud().diagonal, dense.diagonal());
        }
        EXPECT_EQ((UdGaussianParams<Bias>{mean, given}.mean()), mean);
    };
    check(entries.asDiagonal());
    check(Eigen::DiagonalMatrix<double, 3>{entries});
    check(0.25 * Eigen::Matrix3d::Identity());
    check(Eigen::Matrix3d::Identity());

    // A resizable space takes its size from either.
    auto const fromDiagonal = InfoGaussianParams<Landmarks>{Eigen::VectorXd::Ones(5).asDiagonal()};
    EXPECT_EQ(fromDiagonal.valueDimension(), 5);
    auto const fromIdentity = UdGaussianParams<Landmarks>{2.0 * Eigen::MatrixXd::Identity(4, 4)};
    EXPECT_EQ(fromIdentity.valueDimension(), 4);
    EXPECT_EQ(covarianceOf(fromIdentity), Eigen::MatrixXd(2.0 * Eigen::MatrixXd::Identity(4, 4)));
}

// The mean is the identity of the space, the identity quaternion for an attitude; a resizable space takes its size from
// a vector or a matrix, and from the space given with a scalar, in every form.
TEST(ZeroMeanGaussian, TheMeanIsTheIdentityOfTheSpace)
{
    auto const attitude = GaussianParams<Attitude>{Variance{0.01}};
    EXPECT_EQ(attitude.mean(), Emrys::identity(Attitude{}));
    EXPECT_EQ(covarianceOf(attitude), Eigen::MatrixXd(0.01 * Eigen::Matrix3d::Identity()));
    auto const info = InfoGaussianParams<Attitude>{StandardDeviation{0.1}};
    EXPECT_EQ(info.reference(), Emrys::identity(Attitude{}));

    auto const fromVector = GaussianParams<Landmarks>{Variance{Eigen::VectorXd::Ones(5)}};
    EXPECT_EQ(fromVector.valueDimension(), 5);
    auto const fromMatrix = SqrtGaussianParams<Landmarks>{Eigen::MatrixXd::Identity(4, 4)};
    EXPECT_EQ(fromMatrix.valueDimension(), 4);
    auto const fromSpace = UdGaussianParams<Landmarks>{Landmarks{3}, StandardDeviation{2.0}};
    EXPECT_EQ(fromSpace.valueDimension(), 3);
    EXPECT_EQ(covarianceOf(fromSpace), Eigen::MatrixXd(4.0 * Eigen::Matrix3d::Identity()));
    auto const rootFromSpace = SqrtGaussianParams<Landmarks>{Landmarks{3}, StandardDeviation{2.0}};
    EXPECT_EQ(covarianceOf(rootFromSpace), Eigen::MatrixXd(4.0 * Eigen::Matrix3d::Identity()));
    auto const infoFromSpace = InfoGaussianParams<Landmarks>{Landmarks{3}, Variance{4.0}};
    EXPECT_LT(
        relativeDifference(covarianceOf(infoFromSpace), Eigen::MatrixXd(4.0 * Eigen::Matrix3d::Identity())),
        1e-15
    );
    auto const sqrtInfoFromSpace = SqrtInfoGaussianParams<Landmarks>{Landmarks{2}, Eigen::MatrixXd::Identity(2, 2)};
    EXPECT_EQ(sqrtInfoFromSpace.valueDimension(), 2);
    EXPECT_EQ(covarianceOf(sqrtInfoFromSpace), Eigen::MatrixXd::Identity(2, 2));
}

// A mean followed by a Variance or a StandardDeviation is a Gaussian about that mean in each form, after the space or
// without it: the covariance form holds the variances, the square-root form the standard deviations as its root, the
// U-D form U = I and the variances, and the information forms the mean as their reference with a zero information
// vector or whitened offset. A unit quaternion's spread is over its three differences, and a resizable space takes its
// size from the mean.
TEST(ZeroMeanGaussian, EachFormTakesAMeanWithItsSpread)
{
    auto const mean = Eigen::Vector3d{1.0, -2.0, 3.0};
    expectEachFormWithMean<Bias>(mean, Variance{0.25}, Eigen::Matrix3d(0.25 * Eigen::Matrix3d::Identity()));
    auto const variances = Eigen::Matrix3d(Eigen::Vector3d{1.0, 4.0, 9.0}.asDiagonal());
    expectEachFormWithMean<Bias>(mean, StandardDeviation{Eigen::Vector3d{1.0, 2.0, 3.0}}, variances);

    auto const root = SqrtGaussianParams<Bias>{Bias{}, mean, StandardDeviation{Eigen::Vector3d{1.0, 2.0, 3.0}}};
    EXPECT_EQ(root.root(), Eigen::Matrix3d(Eigen::Vector3d{1.0, 2.0, 3.0}.asDiagonal()));
    auto const ud = UdGaussianParams<Bias>{Bias{}, mean, Variance{Eigen::Vector3d{1.0, 4.0, 9.0}}};
    EXPECT_EQ(ud.ud().unitUpper, Eigen::Matrix3d::Identity());
    EXPECT_EQ(ud.ud().diagonal, (Eigen::Vector3d{1.0, 4.0, 9.0}));
    auto const sqrtInfo = SqrtInfoGaussianParams<Bias>{mean, StandardDeviation{2.0}};
    EXPECT_EQ(sqrtInfo.infoRoot(), Eigen::Matrix3d(0.5 * Eigen::Matrix3d::Identity()));

    // A quarter turn about z: four values and three differences.
    auto const turn = Eigen::Vector4d{0.0, 0.0, std::sqrt(0.5), std::sqrt(0.5)};
    auto const attitude = GaussianParams<Attitude>{turn, StandardDeviation{0.1}};
    EXPECT_LT(relativeDifference(Eigen::VectorXd(attitude.mean()), Eigen::VectorXd(turn)), 1e-15);
    EXPECT_LT(relativeDifference(covarianceOf(attitude), Eigen::MatrixXd(0.01 * Eigen::Matrix3d::Identity())), 1e-15);
    auto const infoAttitude = InfoGaussianParams<Attitude>{Attitude{}, turn, Variance{0.01}};
    EXPECT_LT(relativeDifference(Eigen::VectorXd(infoAttitude.reference()), Eigen::VectorXd(turn)), 1e-15);

    auto const fromMean = GaussianParams<Landmarks>{Eigen::VectorXd::LinSpaced(5, 1.0, 5.0), Variance{2.0}};
    EXPECT_EQ(fromMean.valueDimension(), 5);
    EXPECT_EQ(covarianceOf(fromMean), Eigen::MatrixXd(2.0 * Eigen::MatrixXd::Identity(5, 5)));
    auto const fromSpace = UdGaussianParams<Landmarks>{
        Landmarks{2},
        Eigen::Vector2d{1.0, 2.0},
        StandardDeviation{Eigen::Vector2d{1.0, 3.0}}
    };
    EXPECT_EQ(fromSpace.valueDimension(), 2);
    EXPECT_EQ(covarianceOf(fromSpace), Eigen::MatrixXd(Eigen::Vector2d{1.0, 9.0}.asDiagonal()));
}

// on() of one argument gives a Product the zero-mean Gaussian of it, in the block's space, beside a factor of its own;
// on() of several builds GaussianParams from them, the mean and the covariance.
TEST(ZeroMeanGaussian, AProductBuildsItsFactors)
{
    auto const prior = Product{
        State{},
        on<Position>(Eigen::Vector2d{1.0, 2.0}, Eigen::Matrix2d{{2.0, 0.5}, {0.5, 1.0}}),
        on<Attitude>(StandardDeviation{0.1}),
        on<Bias>(Variance{Eigen::Vector3d{1e-4, 2e-4, 3e-4}})
    };
    static_assert(std::is_same_v<
                  std::remove_const_t<decltype(prior)>,
                  Product<State, double, GaussianParams<Position>, GaussianParams<Attitude>, GaussianParams<Bias>>>);
    auto const moments = prior.moments();
    auto expectedMean = Eigen::VectorXd(9);
    expectedMean << 1.0, 2.0, Emrys::identity(Attitude{}), Eigen::Vector3d::Zero();
    EXPECT_EQ(moments.mean(), expectedMean);
    auto expectedCovariance = Eigen::MatrixXd::Zero(8, 8).eval();
    expectedCovariance.topLeftCorner<2, 2>() = Eigen::Matrix2d{{2.0, 0.5}, {0.5, 1.0}};
    expectedCovariance.block<3, 3>(2, 2) = 0.01 * Eigen::Matrix3d::Identity();
    expectedCovariance.bottomRightCorner<3, 3>() = Eigen::Vector3d{1e-4, 2e-4, 3e-4}.asDiagonal();
    EXPECT_LT(relativeDifference(lowerOf(moments), expectedCovariance), 1e-15);

    // on() of a mean and its spread builds GaussianParams from them.
    auto const spread = Product{
        State{},
        on<Position>(Eigen::Vector2d{1.0, 2.0}, StandardDeviation{3.0}),
        on<Attitude>(Variance{0.01}),
        on<Bias>(Eigen::Vector3d{0.1, 0.2, 0.3}, Variance{Eigen::Vector3d{1e-4, 2e-4, 3e-4}})
    };
    auto const spreadMoments = spread.moments();
    expectedMean.tail<3>() = Eigen::Vector3d{0.1, 0.2, 0.3};
    EXPECT_EQ(spreadMoments.mean(), expectedMean);
    expectedCovariance.topLeftCorner<2, 2>() = 9.0 * Eigen::Matrix2d::Identity();
    EXPECT_LT(relativeDifference(lowerOf(spreadMoments), expectedCovariance), 1e-15);
}

// onEach() of one argument places the zero-mean Gaussian on every repetition, and on() and onEach() of selected
// repetitions on those; Factors place them in each space they are given. onEach() of several arguments builds the
// GaussianParams of one repetition from them.
TEST(ZeroMeanGaussian, AProductBuildsFactorsOnRepetitions)
{
    using Survey = Composite<Position, Map>;
    auto const space = Survey{Position{}, Map{Landmark{}, 3}};
    auto const each = Product{space, on<Position>(Variance{1.0}), onEach<Map>(StandardDeviation{2.0})};
    auto const moments = each.moments();
    EXPECT_EQ(moments.mean(), Eigen::VectorXd::Zero(8));
    auto expected = Eigen::VectorXd::Constant(8, 4.0).eval();
    expected.head<2>().setOnes();
    EXPECT_EQ(lowerOf(moments), Eigen::MatrixXd(expected.asDiagonal()));

    auto const selected = Product{
        Survey{Position{}, Map{Landmark{}, 4}},
        Emrys::Factors{
            on<Position>(Eigen::Matrix2d::Identity()),
            on(path<Map>[0], Eigen::Vector2d{5.0, 6.0}, Eigen::Matrix2d::Identity()),
            onEach(
                path<Map>[std::array{1, 3}],
                Variance {
                    Eigen::Vector2d{2.0, 3.0}
                }
            ),
            on(path<Map>[2], StandardDeviation{3.0})
        }
    };
    auto const selectedMoments = selected.moments();
    auto expectedMean = Eigen::VectorXd::Zero(10).eval();
    expectedMean.segment<2>(2) = Eigen::Vector2d{5.0, 6.0};
    EXPECT_EQ(selectedMoments.mean(), expectedMean);
    auto variances = Eigen::VectorXd(10);
    variances << 1.0, 1.0, 1.0, 1.0, 2.0, 3.0, 9.0, 9.0, 2.0, 3.0;
    EXPECT_EQ(lowerOf(selectedMoments), Eigen::MatrixXd(variances.asDiagonal()));

    // onEach() of several arguments builds the GaussianParams of one repetition from them, on every repetition or on
    // those selected.
    auto const placed = Product{
        space,
        on<Position>(Variance{1.0}),
        onEach<Map>(Eigen::Vector2d{1.0, 2.0}, Eigen::Matrix2d{{2.0, 0.5}, {0.5, 1.0}})
    };
    auto const placedMoments = placed.moments();
    auto placedMean = Eigen::VectorXd::Zero(8).eval();
    auto placedCovariance = Eigen::MatrixXd::Identity(8, 8).eval();
    for (Eigen::Index r = 0; r < 3; ++r)
    {
        placedMean.segment<2>(2 + 2 * r) = Eigen::Vector2d{1.0, 2.0};
        placedCovariance.block<2, 2>(2 + 2 * r, 2 + 2 * r) = Eigen::Matrix2d{{2.0, 0.5}, {0.5, 1.0}};
    }
    EXPECT_EQ(placedMoments.mean(), placedMean);
    EXPECT_EQ(lowerOf(placedMoments), placedCovariance);

    auto const placedOnSome = Product{
        Survey{Position{}, Map{Landmark{}, 4}},
        Emrys::Factors{
            on<Position>(Variance{1.0}),
            onEach(
                path<Map>[std::array{1, 3}],
                Eigen::Vector2d {
                    5.0, 6.0
                },
                Eigen::Matrix2d::Identity()
            ),
            onEach(
                path<Map>[std::array{0, 2}],
                Variance {
                    1.0
                }
            )
        }
    };
    auto someMean = Eigen::VectorXd::Zero(10).eval();
    someMean.segment<2>(4) = Eigen::Vector2d{5.0, 6.0};
    someMean.segment<2>(8) = Eigen::Vector2d{5.0, 6.0};
    auto const someMoments = placedOnSome.moments();
    EXPECT_EQ(someMoments.mean(), someMean);
    EXPECT_EQ(lowerOf(someMoments), Eigen::MatrixXd::Identity(10, 10));
}
