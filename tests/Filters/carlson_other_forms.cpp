// updates::Carlson given to a filter over a form of the Gaussian other than the square-root form (decisions.md
// [covariance-update-forms]): it compiles and changes nothing, so the covariance, U-D, and information forms update as
// they do when the measurement chooses no covariance update form, with and without a considered block where the form
// takes one. The square-root form, which it is for, is in sqrt_filter_carlson.cpp, and a covariance shared by the cells
// of a grid in rb_point_mass_filter.cpp. Headers under test: Models/Condition.h, FormSteps.h, and UdSteps.h.

#include <EmrysFilter/Filters/InfoFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/SqrtInfoFilter.h>
#include <EmrysFilter/Filters/UdKalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>

#include <gtest/gtest.h>

#include "Filters/form_filters.h"

namespace methods = Emrys::methods;
namespace updates = Emrys::updates;
namespace forms = EmrysTest::FormFilters;

namespace
{

// Two copies of filter, one given a range and bearing with updates::carlson() and one given it with no form, both with
// the further arguments args of observe(), end in the same state with the same log-likelihood.
template <typename Filter, typename... Args>
void
expectSameAsWithoutIt(Filter const & filter, char const * name, Args const &... args)
{
    SCOPED_TRACE(name);
    auto given = filter;
    auto plain = filter;
    Eigen::Vector2d const z = forms::rangeBearingAt(1);
    auto const actual = given.update(forms::makeRangeBearing(z, methods::linearized(), updates::carlson(), args...));
    auto const expected = plain.update(forms::makeRangeBearing(z, methods::linearized(), args...));
    ASSERT_TRUE(actual && expected);
    EXPECT_NEAR(actual->logLikelihood(), expected->logLikelihood(), 1e-12);
    auto const posterior = Emrys::toGaussian(plain.state());
    ASSERT_TRUE(posterior);
    forms::expectSameState(given.state(), *posterior, 1e-12);
}

}  // namespace

TEST(CarlsonOtherForms, UpdateAsTheyDoWithoutIt)
{
    auto prior = forms::makeInitial();
    prior.setMean(forms::Vector4{3.0, 1.0, 1.0, 0.5});
    auto const model = forms::makeModel();
    auto const covariance = Emrys::KalmanFilter{model, prior};
    auto const factors = Emrys::UdKalmanFilter{model, Emrys::toUd(prior).value()};
    auto const considered = Emrys::consider(Emrys::path<forms::Velocity>);
    expectSameAsWithoutIt(covariance, "covariance");
    expectSameAsWithoutIt(covariance, "covariance, considering the velocity", considered);
    expectSameAsWithoutIt(factors, "U-D");
    expectSameAsWithoutIt(factors, "U-D, considering the velocity", considered);
    expectSameAsWithoutIt(Emrys::InfoFilter{model, Emrys::toInfo(prior).value()}, "information");
    expectSameAsWithoutIt(Emrys::SqrtInfoFilter{model, Emrys::toSqrtInfo(prior).value()}, "square-root information");
}
