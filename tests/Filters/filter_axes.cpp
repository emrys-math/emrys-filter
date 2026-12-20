// The axes of the Gaussian and mixture filters that their other tests run on one point of each ([coverage]): the
// information and square-root information forms and the Gaussian mixture filter in float, each tracking the double
// filter to float rounding. The mixture filter's seam, unit quaternion, and unbounded size are in
// filter_axes_mixtures.cpp, and the multiple-model filters in filter_axes_imm.cpp and filter_axes_amm.cpp. Headers
// under test: Filters/InfoFilter.h, Filters/SqrtInfoFilter.h, Filters/MixtureFilter.h.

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
#include "Filters/filter_axes_problem.h"

#include <gtest/gtest.h>

#include <cmath>
#include <numbers>
#include <type_traits>
#include <vector>

using Emrys::additiveNoise;
using Emrys::ConstantVelocity;
using Emrys::GaussianMixtureFilter;
using Emrys::GaussianMixtureParams;
using Emrys::KalmanFilter;
using Emrys::Linear;
using Emrys::toGaussian;
using Emrys::toInfo;
using Emrys::toSqrtInfo;

namespace methods = Emrys::methods;
namespace reductions = Emrys::reductions;
using namespace EmrysTest::FilterAxes;

namespace
{

template <typename Scalar>
auto
makeModel(double density = 0.1)
{
    return ConstantVelocity<Position, Velocity, Scalar>{Scalar(density)};
}

// A position fix whose noise is inlier or outlier, a memoryless mixture.
template <typename Scalar>
auto
makeRobustFix(Vector2<Scalar> const & z)
{
    auto noise = GaussianMixtureParams<Linear<2>, Scalar>{2};
    noise.add(std::log(Scalar(0.8)), Vector2<Scalar>::Zero(), fixNoise<Scalar>());
    noise.add(std::log(Scalar(0.2)), Vector2<Scalar>{Scalar(2), Scalar(-1)}, Scalar(16) * fixNoise<Scalar>());
    return observe(
        methods::linearized(),
        Emrys::measurementModel(
            Emrys::affine(Emrys::on<Position>(Matrix2<Scalar>::Identity())),
            additiveNoise(std::move(noise))
        ),
        z
    );
}

}  // namespace

// The information and square-root information filters in float follow the covariance form in double through ten
// propagations and updates: the means, the covariances formed from the information, and the log-likelihoods agree to
// 3e-6 relative to their size (relative_difference.h), where the worst seen is 3.1e-7, about three times float's
// epsilon, and a wrong step of either form is of order one.
TEST(FilterAxes, TheInformationFormsTrackTheCovarianceFormInFloat)
{
    auto reference = KalmanFilter{makeModel<double>(), makeGaussian<double>(firstMean<double>())};
    auto info = Emrys::InfoFilter{makeModel<float>(), toInfo(makeGaussian<float>(firstMean<float>())).value()};
    auto rootInfo =
        Emrys::SqrtInfoFilter{makeModel<float>(), toSqrtInfo(makeGaussian<float>(firstMean<float>())).value()};
    static_assert(std::is_same_v<decltype(info)::Scalar, float>);
    static_assert(std::is_same_v<decltype(rootInfo)::Scalar, float>);
    double const infoBound = 3e-6;
    for (int k = 1; k <= 10; ++k)
    {
        reference.propagate(1.0);
        ASSERT_TRUE(info.propagate(1.0));
        ASSERT_TRUE(rootInfo.propagate(1.0));
        auto const expected = reference.update(makeFix<double>(observedAt<double>(k)));
        auto const fromInfo = info.update(makeFix<float>(observedAt<float>(k)));
        auto const fromRoot = rootInfo.update(makeFix<float>(observedAt<float>(k)));
        ASSERT_TRUE(expected && fromInfo && fromRoot);
        EXPECT_TRUE(fromInfo->accepted && fromRoot->accepted);
        EXPECT_LE(EmrysTest::relativeDifference(fromInfo->logLikelihood(), expected->logLikelihood()), infoBound) << k;
        EXPECT_LE(EmrysTest::relativeDifference(fromRoot->logLikelihood(), expected->logLikelihood()), infoBound) << k;
        expectSameMoments(toGaussian(info.state()).value(), reference.state(), infoBound);
        expectSameMoments(toGaussian(rootInfo.state()).value(), reference.state(), infoBound);
    }
}

// A Gaussian mixture filter in float follows the double one through a propagation and an update under Collapse, under
// Keep with mixture noise, and under a Gate: the components, log-weights, and log-likelihood agree to 4e-6 relative to
// their size, where the worst seen is 4.1e-7, and a wrong reweighting or reduction is of order one.
TEST(FilterAxes, AGaussianMixtureFilterTracksTheDoubleFilterInFloat)
{
    auto const run = []<typename Scalar>(Scalar, auto const & policy) {
        auto mixture = GaussianMixtureParams<State, Scalar>{State{}};
        mixture.add(
            std::log(Scalar(0.6)),
            firstMean<Scalar>(),
            makeGaussian<Scalar>(firstMean<Scalar>()).covarianceLower()
        );
        mixture.add(
            std::log(Scalar(0.4)),
            secondMean<Scalar>(),
            makeGaussian<Scalar>(secondMean<Scalar>(), 2.0).covarianceLower()
        );
        auto filter = GaussianMixtureFilter{makeModel<Scalar>(), mixture};
        filter.propagate(1.0);
        auto const updated = filter.update(makeRobustFix<Scalar>(observedAt<Scalar>(2)), policy);
        EXPECT_TRUE(updated && updated->accepted);
        return std::pair{filter.state(), updated->logLikelihood()};
    };
    double const mixtureBound = 4e-6;
    auto const expectSameMixtures = [&](auto const & policy) {
        auto const [exact, exactEvidence] = run(0.0, policy);
        auto const [rounded, roundedEvidence] = run(0.0F, policy);
        ASSERT_EQ(rounded.size(), exact.size());
        for (Eigen::Index i = 0; i < exact.size(); ++i)
        {
            EXPECT_LE(EmrysTest::relativeDifference(rounded[i].logWeight, exact[i].logWeight), mixtureBound) << i;
            expectSameMoments(rounded[i].component, exact[i].component, mixtureBound);
        }
        EXPECT_LE(EmrysTest::relativeDifference(roundedEvidence, exactEvidence), mixtureBound);
    };
    expectSameMixtures(reductions::collapse());
    expectSameMixtures(reductions::keep());
    expectSameMixtures(reductions::gate(0.99));
}
