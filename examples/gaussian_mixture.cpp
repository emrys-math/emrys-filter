// A target moving in the plane at nearly constant velocity, tracked by a Gaussian mixture filter from
// position fixes, one in five of them an outlier. The fix noise is a mixture of a narrow inlier
// Gaussian and a wide outlier one. Keep updates every component with each of the two, so the
// number of components doubles with every fix, and upkeep::mergeToSize() merges them back down, the
// pair of least cost of Runnalls (2007) first. The program checks the combined estimate against its
// covariance and against the same filter with Collapse, which merges each component's branches at
// once, and returns nonzero if either check fails.

#include <EmrysFilter/EmrysFilter.h>

#include <cmath>
#include <format>
#include <functional>
#include <iostream>
#include <random>

// The state is a position and a velocity in the plane, as in constant_velocity.cpp.
struct Position : Emrys::Linear<2>
{};

struct Velocity : Emrys::Linear<2>
{};

using State = Emrys::Composite<Position, Velocity>;
using Mixture = Emrys::GaussianMixtureParams<State>;

int
main()
{
    double const dt = 1.0;  // seconds between fixes
    int const runs = 100;
    int const steps = 50;

    // The target moves at nearly constant velocity, driven by a white-noise acceleration of spectral
    // density 0.1 m^2/s^3, as in constant_velocity.cpp.
    double const accelerationDensity = 0.1;
    auto const motion = Emrys::fixedStep(Emrys::ConstantVelocity<Position, Velocity>{accelerationDensity}, dt);

    // A fix measures the position with noise of 1 m^2 variance on each axis, but one fix in five is
    // an outlier, with a standard deviation of 10 m. The noise is that mixture, which simulate()
    // draws from and the filter assumes. An outlier that close is hard to tell from a fix at first,
    // so keeping both branches until later fixes settle it pays.
    double const inlierVariance = 1.0;
    double const outlierVariance = 100.0;
    Emrys::DifferenceMatrix<Position> const identity = Emrys::DifferenceMatrix<Position>::Identity();
    auto noise = Emrys::GaussianMixtureParams<Position>{};
    noise.add(std::log(0.8), Emrys::ValueVector<Position>::Zero(), inlierVariance * identity);
    noise.add(std::log(0.2), Emrys::ValueVector<Position>::Zero(), outlierVariance * identity);
    auto const gps = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Emrys::DifferenceMatrix<Position>::Identity())),
        Emrys::additiveNoise(noise)
    );

    // The filter starts from one component: near the origin, moving slowly.
    auto const prior = Emrys::GaussianParams<State>{
        Emrys::ValueVector<State>{0.0, 0.0, 1.0, 0.5},
        Emrys::DifferenceVector<State>{10.0, 10.0, 1.0, 1.0}.asDiagonal()
    };
    auto initial = Mixture{};
    initial.add(0.0, prior);

    // Whenever an update leaves more than 8 components, they are merged down to 4.
    auto const reduce = Emrys::upkeep::whenSize(std::greater{}, 8, Emrys::upkeep::mergeToSize(4));

    // The estimation error is tested over independent runs, one final estimate from each (the Monte
    // Carlo test of constant_velocity.cpp); the position errors are counted at every step.
    auto nees = Emrys::NeesMonitor{runs};
    auto rng = std::mt19937_64{11};
    double keptSquaredError = 0;
    double collapsedSquaredError = 0;
    for (int run = 0; run < runs; ++run)
    {
        auto kept = Emrys::GaussianMixtureFilter{motion, initial};
        auto collapsed = Emrys::GaussianMixtureFilter{motion, initial};

        // The prior's covariance is positive definite by construction, so toDensity() can't fail.
        Emrys::ValueVector<State> truth = Emrys::drawSamples(prior.toDensity().value(), 1, rng);
        for (int k = 0; k < steps; ++k)
        {
            truth = Emrys::simulate<State>(truth, motion, rng);
            Emrys::ValueVector<Position> const z = Emrys::simulate<State>(truth, gps, rng);

            kept.propagate();
            collapsed.propagate();
            auto const fix = Emrys::observe(gps, z);
            if (!kept.update(fix, Emrys::reductions::keep()) || !collapsed.update(fix, Emrys::reductions::collapse()))
            {
                // An innovation covariance was not positive definite, and the state is unchanged.
                std::cout << std::format("run {}, step {}: the update failed", run, k) << '\n';
                return 1;
            }
            if (!reduce(kept.state()))
            {
                std::cout << std::format("run {}, step {}: the merge failed", run, k) << '\n';
                return 1;
            }

            // The combined estimate is the mixture's collapse, the Gaussian with its mean and
            // covariance. The weights were checked by the reduction, and the update leaves them
            // finite, so toDensity() can't fail here.
            Emrys::DifferenceVector<State> const keptError =
                Emrys::minus<State>(kept.state().toDensity().value().collapsed().mean(), truth);
            Emrys::DifferenceVector<State> const collapsedError =
                Emrys::minus<State>(collapsed.state().toDensity().value().collapsed().mean(), truth);
            keptSquaredError += Emrys::diffBlock<State, Position>(keptError).squaredNorm();
            collapsedSquaredError += Emrys::diffBlock<State, Position>(collapsedError).squaredNorm();
        }
        nees.add(truth, kept.state().toDensity().value().collapsed());
    }

    double const keptRms = std::sqrt(keptSquaredError / (runs * steps));
    double const collapsedRms = std::sqrt(collapsedSquaredError / (runs * steps));
    std::cout << std::format("position RMS error {:.3f} m, against {:.3f} m with Collapse", keptRms, collapsedRms)
              << '\n';

    // The average is the sum divided by its degrees of freedom, so 1 is ideal.
    double const average = nees.average().value();
    std::cout << std::format("average NEES {:.2f} per degree of freedom", average) << '\n';

    // The combined estimate is the moments of a mixture, not a Gaussian, so its NEES is not
    // chi-squared, as in imm.cpp: the check asks that its average be within a factor of 1.5 of 1,
    // and that keeping the branches and merging them by cost track the position better than
    // collapsing them at every fix.
    bool const consistent = average > 1 / 1.5 && average < 1.5;
    bool const better = keptRms < collapsedRms;
    std::cout << std::format("{}, {}", consistent ? "consistent" : "NOT consistent", better ? "better" : "NOT better")
              << '\n';
    return consistent && better ? 0 : 1;
}
