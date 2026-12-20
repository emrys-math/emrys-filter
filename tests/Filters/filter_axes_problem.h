#pragma once

// What the tests of the filters' axes share (tests/Filters/filter_axes*.cpp, [coverage]).

#include <EmrysFilter/Distributions/Categorical.h>
#include <EmrysFilter/Distributions/ContinuousTimeMarkovChain.h>
#include <EmrysFilter/Distributions/GaussianForm.h>
#include <EmrysFilter/Distributions/Hybrid.h>
#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Filters/AmmFilter.h>
#include <EmrysFilter/Filters/ImmFilter.h>
#include <EmrysFilter/Filters/InfoFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/MixtureFilter.h>
#include <EmrysFilter/Filters/SqrtInfoFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/Reduction.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Coordinates.h>
#include <EmrysFilter/Spaces/Discrete.h>

#include "Filters/form_filters.h"
#include "relative_difference.h"

#include <gtest/gtest.h>

#include <cmath>
#include <numbers>
#include <type_traits>
#include <vector>

using Emrys::additiveNoise;
using Emrys::Composite;
using Emrys::GaussianParams;
using Emrys::Linear;

namespace methods = Emrys::methods;

namespace EmrysTest::FilterAxes
{

struct Position : Linear<2>
{};

struct Velocity : Linear<2>
{};

using State = Composite<Position, Velocity>;

template <typename Scalar>
using Vector4 = Eigen::Matrix<Scalar, 4, 1>;

template <typename Scalar>
using Matrix4 = Eigen::Matrix<Scalar, 4, 4>;

template <typename Scalar>
using Vector2 = Eigen::Matrix<Scalar, 2, 1>;

template <typename Scalar>
using Matrix2 = Eigen::Matrix<Scalar, 2, 2>;

template <typename Scalar>
GaussianParams<State, Scalar>
makeGaussian(Vector4<Scalar> const & mean, double spread = 1.0)
{
    Matrix4<Scalar> cov = Matrix4<Scalar>::Zero();
    cov.diagonal() << Scalar(4), Scalar(4), Scalar(1), Scalar(1);
    cov(0, 2) = cov(2, 0) = Scalar(1.2);
    return {State{}, mean, Scalar(spread) * cov};
}

template <typename Scalar>
Matrix2<Scalar>
fixNoise()
{
    return Matrix2<Scalar>{{Scalar(1), Scalar(0.2)}, {Scalar(0.2), Scalar(0.8)}};
}

// A position fix with Gaussian noise.
template <typename Scalar>
auto
makeFix(Vector2<Scalar> const & z)
{
    return observe(
        methods::linearized(),
        Emrys::measurementModel(
            Emrys::affine(Emrys::on<Position>(Matrix2<Scalar>::Identity())),
            additiveNoise(GaussianParams<Linear<2>, Scalar>{Vector2<Scalar>::Zero(), fixNoise<Scalar>()})
        ),
        z
    );
}

// The position the target is observed at on step k.
template <typename Scalar>
Vector2<Scalar>
observedAt(int k)
{
    return Vector2<Scalar>{Scalar(0.4 * k + 0.1), Scalar(0.2 * k - 0.1)};
}

template <typename Scalar>
Vector4<Scalar>
firstMean()
{
    return Vector4<Scalar>{Scalar(0), Scalar(0), Scalar(1), Scalar(0.5)};
}

template <typename Scalar>
Vector4<Scalar>
secondMean()
{
    return Vector4<Scalar>{Scalar(1), Scalar(-1), Scalar(0.5), Scalar(1)};
}

// Whether a's mean and covariance are within \a bound of b's, relative to their size (relative_difference.h).
template <typename Scalar, typename Other>
void
expectSameMoments(GaussianParams<State, Scalar> const & a, GaussianParams<State, Other> const & b, double bound)
{
    EXPECT_LE(EmrysTest::relativeDifference(a.mean(), b.mean()), bound);
    EXPECT_LE(EmrysTest::relativeDifference(a.covarianceLower(), b.covarianceLower()), bound);
}

}  // namespace EmrysTest::FilterAxes
