// The order of a propagation's factors under the sigma-point methods in the U-D form ([rao-blackwellized-core],
// [gaussian-forms]), as rb_forms_order_points.cpp tests it in the square-root form. Headers under test:
// Filters/RbForms.h, Distributions/PointForms.h, Models/UdSteps.h.

#include "Filters/rb_forms_order.h"

using namespace EmrysTest::RbFormsOrder;

// The U-D form's own axes are its upper-triangular root's, which the bend would tell apart from the covariance form's,
// so its two orders are compared with each other.
TEST(RbFormsOrderUdPoints, SigmaPointsAreConditionedOnTheSame)
{
    auto const check = []<typename Path>(std::type_identity<Path>, auto const & method, std::string const & name) {
        auto const split = Emrys::internal::BlockSplit<State, Path>{State{}};
        using RestSpace = typename decltype(split)::RestSpace;
        using Whole = Emrys::UdGaussianParams<State>;
        auto const held = toUd(makeRest<RestSpace>()).value();
        auto const sampled = Emrys::ValueVector<Path>::Constant(0.6).eval();
        auto const bend = []<typename X>(X const & x) {
            Vector5 y = makeTransition() * x;
            y.array() += 0.1 * x.array().square();
            return y;
        };
        auto const step =
            Emrys::internal::PointGivenStep<decltype(bend), std::remove_cvref_t<decltype(split)>, decltype(sampled)>{
                bend,
                split,
                sampled
            };
        Matrix5 const noise = makeNoise();
        auto const formNoise = Emrys::internal::wholeNoise<Whole>(noise);
        auto const inState = RbForm<Whole>::step(method, step, State{}, held, formNoise, StateOrder{});
        ASSERT_TRUE(inState) << name;
        expectConditions<Emrys::UdGaussianParams<RestSpace>>(
            split,
            RbForm<Whole>::step(method, step, State{}, held, formNoise, PointForm<Whole>::orderOf(split)),
            toGaussian(*inState).value(),
            name
        );
    };
    auto const everywhere = [&](auto const & method, std::string const & name) {
        check(std::type_identity<First>{}, method, name + ", first");
        check(std::type_identity<Middle>{}, method, name + ", middle");
        check(std::type_identity<Last>{}, method, name + ", last");
    };
    everywhere(methods::cubature(), "cubature");
    everywhere(methods::unscented<0.5, 0.0>(), "negative center");
}
