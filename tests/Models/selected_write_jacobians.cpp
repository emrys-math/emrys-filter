// Process models whose writes() select repetitions ([selected-writes], [composed-selections]): a returned Jacobian
// whose rows reach a written list, noise placed on selected repetitions, a blockwise model placed on a block, and a
// batched function that writes a list each propagate as the model that writes the tagged blocks, under Linearized
// (#139).

#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Models/Placement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Spaces/Composite.h>

#include <gtest/gtest.h>

#include "Models/selected_writes_problem.h"

#include <array>
#include <cmath>
#include <tuple>
#include <type_traits>

using Emrys::blockwise;
using Emrys::Composite;
using Emrys::continuousNoise;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::on;
using Emrys::path;
using Emrys::processModel;
using Emrys::RandomWalk;
using Emrys::reads;
using Emrys::writes;

namespace methods = Emrys::methods;
using namespace EmrysTest::SelectedWrites;

namespace
{

/// a clock beside the fleet, so that the fleet's rows are not the state's first
struct Clock : Linear<1>
{};

struct Convoy : Composite<Fleet>
{
    using Composite::Composite;
};

struct TaggedConvoy : Composite<First, Second, Third>
{};

using Site = Composite<Clock, Convoy>;
using TaggedSite = Composite<Clock, TaggedConvoy>;

GaussianParams<Site>
sitePrior()
{
    return {Site{Clock{}, Convoy{Fleet{Vehicle{}, 3}}}, siteMean(), siteCovariance()};
}

GaussianParams<TaggedSite>
taggedSitePrior()
{
    return {siteMean(), siteCovariance()};
}

}  // namespace

// Parts that return their Jacobians, whose rows a written list scatters into the state's rows,
// propagate by linearization as the same parts differentiated automatically.
TEST(SelectedWrites, AReturnedJacobianIsWrittenToTheSelection)
{
    auto const turnReturning =
        [](Eigen::Matrix<double, Eigen::Dynamic, 1, Eigen::ColMajor, 20, 1> const & x, double dt, auto & output) {
            Eigen::Index const n = x.size();
            Eigen::MatrixXd jacobian = Eigen::MatrixXd::Zero(n, n);
            double const c = std::cos(0.25 * dt);
            double const s = std::sin(0.25 * dt);
            Eigen::Matrix2d rotation;
            rotation << c, -s, s, c;
            for (Eigen::Index i = 0; i < n / 4; ++i)
            {
                Eigen::Vector2d const v = x.segment<2>(4 * i + 2);
                jacobian.block<2, 2>(4 * i, 4 * i).setIdentity();
                jacobian.block<2, 2>(4 * i, 4 * i + 2) =
                    dt * rotation + Eigen::Matrix2d{Eigen::Vector2d{0.2 * v(0), 0.2 * v(1)}.asDiagonal()};
                jacobian.block<2, 2>(4 * i + 2, 4 * i + 2) = rotation;
            }
            Emrys::value(output) = turnAll.template operator()<double>(x, dt);
            if (Emrys::wantsJacobians(output))
            {
                Emrys::jacobian(output) = jacobian;
            }
        };
    auto const holdReturning =
        [](Eigen::Matrix<double, Eigen::Dynamic, 1, Eigen::ColMajor, 20, 1> const & x, double, auto & output) {
            Emrys::value(output) = x;
            if (Emrys::wantsJacobians(output))
            {
                Emrys::jacobian(output) = Eigen::MatrixXd::Identity(x.size(), x.size());
            }
        };
    auto const supplied = blockwise(
        partOf(turnReturning, Emrys::writesJacobians(), 0.3, path<Fleet>[std::array{2, 0}]),
        partOf(holdReturning, Emrys::writesJacobians(), 0.05, path<Fleet>[1])
    );
    auto const automatic =
        blockwise(partOf(turnAll, 0.3, path<Fleet>[std::array{2, 0}]), partOf(hold, 0.05, path<Fleet>[1]));
    expectSamePropagation(
        Emrys::propagate(methods::linearized(), fleetPrior(), supplied, 0.5),
        Emrys::propagate(methods::linearized(), fleetPrior(), automatic, 0.5),
        fleetMean()
    );
}

// Continuous noise placed on one repetition and on a list of the others, as a density or as a
// matrix over the repetitions listed, is the noise placed on the tagged blocks ([placed-repetitions]).
TEST(SelectedWrites, NoiseIsPlacedOnSelectedRepetitions)
{
    auto const fleet = [](auto const &... noise) {
        return processModel(turnAll, reads(path<Fleet>), writes(path<Fleet>), continuousNoise(noise...));
    };
    auto const tagged = [](auto const &... noise) {
        return processModel(
            turnAll,
            reads(path<First>, path<Second>, path<Third>),
            writes(path<First>, path<Second>, path<Third>),
            continuousNoise(noise...)
        );
    };
    expectSamePropagations(
        fleet(on(path<Fleet>[1], 0.3), on(path<Fleet>[std::array{2, 0}], 0.05)),
        tagged(on<Second>(0.3), on<First>(0.05), on<Third>(0.05))
    );
    Eigen::Vector4d const first{0.1, 0.2, 0.3, 0.4};
    Eigen::Vector4d const third{0.5, 0.6, 0.7, 0.8};
    Eigen::Matrix<double, 8, 1> listed;
    listed << third, first;
    expectSamePropagations(
        fleet(
            on(
                path<Fleet>[std::array{2, 0}],
                Eigen::Matrix<double, 8, 8> {
                    listed.asDiagonal()
                }
            ),
            on(path<Fleet>[1], 0.3)
        ),
        tagged(
            on<First>(Eigen::Matrix4d{first.asDiagonal()}),
            on<Second>(0.3),
            on<Third>(Eigen::Matrix4d{third.asDiagonal()})
        )
    );
}

// A blockwise model that writes selections, placed on a block of a larger state, propagates as the
// tagged blockwise model placed on the tagged block.
TEST(SelectedWrites, APlacedCompositionWritesItsSelections)
{
    auto const fleetModel =
        blockwise(partOf(turnAll, 0.3, path<Fleet>[1]), partOf(hold, 0.05, path<Fleet>[std::array{2, 0}]));
    auto const taggedModel =
        blockwise(partOf(turnAll, 0.3, on<Vehicle>(path<Second>)), partOf(hold, 0.05, path<Third>, path<First>));
    auto const selected = blockwise(RandomWalk<Clock>{0.02}, on<Convoy>(fleetModel));
    auto const byTag = blockwise(RandomWalk<Clock>{0.02}, on<TaggedConvoy>(taggedModel));
    expectSamePropagation(
        Emrys::propagate(methods::linearized(), sitePrior(), selected, 0.5),
        Emrys::propagate(methods::linearized(), taggedSitePrior(), byTag, 0.5),
        siteMean()
    );
}

// A batched function that writes a list of repetitions, a column per point, propagates as its
// per-point form under a sigma-point method (tests/Filters/selected_particle_filters.cpp moves particles by one).
TEST(SelectedWrites, ABatchedFunctionWritesAList)
{
    auto const shrink = []<typename T>(auto const & x, double dt) {
        Eigen::Matrix<T, Eigen::Dynamic, 1, Eigen::ColMajor, 20, 1> y = (1.0 - 0.1 * dt) * x;
        y += T(0.05) * x.cwiseProduct(x);
        return y;
    };
    auto const batchedShrink = [](auto const &, auto const &, auto const & x, double dt, auto & y) {
        Emrys::values(y) = (1.0 - 0.1 * dt) * x + 0.05 * x.cwiseProduct(x);
    };
    auto const list = path<Fleet>[std::array{2, 0}];
    auto const byPoint = blockwise(partOf(shrink, 0.3, list), partOf(hold, 0.05, path<Fleet>[1]));
    auto const byBatch =
        blockwise(partOf(batchedShrink, Emrys::batched(), 0.3, list), partOf(hold, 0.05, path<Fleet>[1]));
    expectSamePropagation(
        Emrys::propagate(methods::unscented(), fleetPrior(), byBatch, 0.5),
        Emrys::propagate(methods::unscented(), fleetPrior(), byPoint, 0.5),
        fleetMean()
    );
}
