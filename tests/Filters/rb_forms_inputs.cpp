// RbParticleFilter over the square-root and U-D forms with an uncertain input ([carried-inputs], [gaussian-forms]): a
// step that carries the input through the measurement gives the particles, weights, and Gaussians of the filter that
// holds covariances, with a time step and with a fixed step whose noise is kept, and so does a propagation with one.
// Headers under test: Filters/RbParticleFilter.h, Filters/RbForms.h.

#include "Filters/rb_forms_steps.h"

using namespace EmrysTest::RbForms;

namespace
{

// A change of the rate over the step, which the measurement reads too.
struct Kick : Linear<1>
{};

auto
makeKicked()
{
    return Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double step) {
            auto y = Emrys::zeros<T>(outSpace);
            Emrys::block<Rate>(outSpace, y) = Emrys::block<Rate>(inSpace, x) + Emrys::block<Kick>(inSpace, x);
            Emrys::block<Place>(outSpace, y) = Emrys::block<Place>(inSpace, x) + step * Emrys::block<Rate>(inSpace, x);
            Emrys::block<Bias>(outSpace, y) = Emrys::block<Bias>(inSpace, x);
            return y;
        },
        Emrys::reads(Emrys::path<Rate>, Emrys::path<Place>, Emrys::path<Bias>, Emrys::path<Kick>),
        Emrys::writes(Emrys::path<Rate>, Emrys::path<Place>, Emrys::path<Bias>),
        Emrys::continuousNoise(Eigen::Matrix3d{{0.1, 0.0, 0.0}, {0.0, 0.2, 0.0}, {0.0, 0.0, 0.05}})
    );
}

auto
makeKickedRange(double z)
{
    return observe(
        methods::linearized(),
        Emrys::measurementModel(
            []<typename T>(auto const & inSpace, auto const &, auto const & x) {
                return Eigen::Matrix<T, 1, 1>{
                    Emrys::block<Place>(inSpace, x)(0) + Emrys::block<Bias>(inSpace, x)(0)
                    + T(0.5) * Emrys::block<Kick>(inSpace, x)(0)
                };
            },
            Emrys::reads(Emrys::path<Place>, Emrys::path<Bias>, Emrys::path<Kick>),
            additiveNoise(Vector1{0.2})
        ),
        Vector1{z}
    );
}

GaussianParams<Kick> const kick{Vector1{0.2}, Vector1{0.4}};

}  // namespace

TEST(RbFormsInputs, AStepThatCarriesAnInputMatchesTheCovarianceForm)
{
    expectEveryFormSteps(
        [](auto state, auto &) {
            return RbParticleFilter{makeKicked(), std::move(state)};
        },
        [](auto & filter, double z, auto & rng) {
            return filter.step(timeStep, makeKickedRange(z), rng, kick);
        }
    );
    expectEveryFormSteps(
        [](auto state, auto &) {
            return RbParticleFilter{Emrys::fixedStep(makeKicked(), timeStep), std::move(state)};
        },
        [](auto & filter, double z, auto & rng) {
            return filter.step(makeKickedRange(z), rng, kick);
        }
    );
}

// An uncertain input of a propagation is a column of each particle's spread.
TEST(RbFormsInputs, APropagationWithAnInputMatchesTheCovarianceForm)
{
    expectEveryFormSteps(
        [](auto state, auto &) {
            return RbParticleFilter{makeKicked(), std::move(state)};
        },
        [](auto & filter, double z, auto & rng) {
            EXPECT_TRUE(succeeds([&] {
                return filter.propagate(timeStep, rng, kick);
            }));
            return filter.update(makeRange(z));
        }
    );
}
