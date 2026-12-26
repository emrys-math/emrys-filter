#pragma once

// The comparison of RbParticleFilter's steps over the square-root and U-D forms with the covariance form's, from the
// same seed (tests/Filters/rb_forms_steps.cpp and rb_forms_inputs.cpp, decisions.md [particle-steps],
// [gaussian-forms]).

#include "Filters/rb_forms_problem.h"

namespace EmrysTest::RbForms
{

// Takes four steps by `take(filter, z, rng)` with the filter that holds factors and the one that holds covariances from
// the same seed, each made by `make(state, rng)`, and compares them after each.
template <typename Covariance, typename Convert, typename Make, typename Take>
void
expectSameSteps(std::string const & name, Make const & make, Take const & take)
{
    auto rng = std::mt19937_64{33};
    auto expectedRng = std::mt19937_64{33};
    auto filter = make(drawParticleGaussian<Place, Covariance>(Convert{}(makePrior()), 40, rng), rng);
    auto expected = make(drawParticleGaussian<Place, Covariance>(makePrior(), 40, expectedRng), expectedRng);
    for (double const z : {3.4, 3.1, 3.9, 4.2})
    {
        expectSameUpdate(take(filter, z, rng), take(expected, z, expectedRng), name);
        expectSameState(filter.state(), expected.state(), name);
    }
}

template <typename Make, typename Take>
void
expectEveryFormSteps(Make const & make, Take const & take)
{
    expectSameSteps<SharedCovariance, AsRoot>("shared roots", make, take);
    expectSameSteps<PerPointCovariance, AsRoot>("roots per particle", make, take);
    expectSameSteps<SharedCovariance, AsUd>("shared U-D factors", make, take);
    expectSameSteps<PerPointCovariance, AsUd>("U-D factors per particle", make, take);
}

}  // namespace EmrysTest::RbForms
