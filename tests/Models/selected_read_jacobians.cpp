// Items of reads() that select repetitions ([selected-reads], [repetition-selections]): a name bounds the count,
// affine() factors a selection out, a returned Jacobian is over the selection, and a selection out of range asserts.

#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Models/Likelihood.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Coordinates.h>

#include <gtest/gtest.h>

#include "Models/selected_reads_problem.h"

#include <array>
#include <cmath>
#include <tuple>
#include <type_traits>
#include <vector>

using Emrys::additiveNoise;
using Emrys::affine;
using Emrys::block;
using Emrys::Composite;
using Emrys::Linear;
using Emrys::measurementModel;
using Emrys::observe;
using Emrys::on;
using Emrys::outputSpace;
using Emrys::path;
using Emrys::reads;

namespace methods = Emrys::methods;
using namespace EmrysTest::SelectedReads;

// A name that bounds the count more tightly than the state's block reads the same repetitions, and
// the function sees the name's block in its input.
TEST(SelectedReads, ANameBoundsTheCount)
{
    Eigen::Matrix2d const noise = 0.04 * Eigen::Matrix2d::Identity();
    Eigen::Vector2d const observed{9.0, 11.0};
    auto const lastAndFirst = std::array{2, 0};
    auto const bounded = measurementModel(
        ranges,
        reads(path<Position>, on<Sighted>(path<Landmarks>[lastAndFirst])),
        outputSpace(Ranges{Range{}, 2}),
        additiveNoise(noise)
    );
    auto const byTag = measurementModel(
        ranges,
        reads(path<Position>, path<Third>, path<First>),
        outputSpace(Ranges{Range{}, 2}),
        additiveNoise(noise)
    );
    expectSamePosterior(
        Emrys::update(mapPrior(), observe(methods::linearized(), bounded, observed)),
        Emrys::update(taggedPrior(), observe(methods::linearized(), byTag, observed))
    );
}

// A selection named in affine() is factored out of the sigma points as its tagged block is: the
// sighting's offset is affine in the landmark given the vehicle.
TEST(SelectedReads, AffineFactorsASelectionOut)
{
    auto const offset = []<typename T>(auto const & inSpace, auto const & x) {
        T const heading = block<Heading>(inSpace, x)(0);
        Eigen::Matrix<T, 2, 2> rotation;
        rotation << Eigen::numext::cos(heading), Eigen::numext::sin(heading), -Eigen::numext::sin(heading),
            Eigen::numext::cos(heading);
        return Eigen::Vector<T, 2>{rotation * (block<Landmark>(inSpace, x) - block<Position>(inSpace, x))};
    };
    Eigen::Matrix2d const noise = 0.01 * Eigen::Matrix2d::Identity();
    Eigen::Vector2d const observed{-2.0, 7.5};
    auto const selected = measurementModel(
        offset,
        reads(path<Position>, path<Heading>, path<Landmarks>[1]),
        affine(path<Landmark>, path<Position>),
        outputSpace(Linear<2>{}),
        additiveNoise(noise)
    );
    auto const byTag = measurementModel(
        offset,
        reads(path<Position>, path<Heading>, on<Landmark>(path<Second>)),
        affine(path<Landmark>, path<Position>),
        outputSpace(Linear<2>{}),
        additiveNoise(noise)
    );
    expectSamePosterior(
        Emrys::update(mapPrior(), observe(methods::unscented(), selected, observed)),
        Emrys::update(taggedPrior(), observe(methods::unscented(), byTag, observed))
    );
}

// A function that returns its Jacobian, whose columns are the input's, updates as the same function
// differentiated automatically: the columns of a list of repetitions reach those repetitions' rows
// of the state.
TEST(SelectedReads, AReturnedJacobianIsOverTheSelection)
{
    using In = Composite<Position, Landmarks>;
    auto const returning = [](Emrys::ValueVector<In, double> const & x, auto & output) {
        Eigen::Index const count = (x.size() - 2) / 2;
        Eigen::VectorXd value(count);
        Eigen::MatrixXd jacobian = Eigen::MatrixXd::Zero(count, x.size());
        for (Eigen::Index i = 0; i < count; ++i)
        {
            Eigen::Vector2d const d = x.segment<2>(2 + 2 * i) - x.head<2>();
            value(i) = d.norm();
            jacobian.block<1, 2>(i, 0) = -d.transpose() / value(i);
            jacobian.block<1, 2>(i, 2 + 2 * i) = d.transpose() / value(i);
        }
        Emrys::value(output) = value;
        if (Emrys::wantsJacobians(output))
        {
            Emrys::jacobian(output) = jacobian;
        }
    };
    Eigen::Matrix2d const noise = 0.04 * Eigen::Matrix2d::Identity();
    Eigen::Vector2d const observed{9.0, 11.0};
    auto const lastAndFirst = std::array{2, 0};
    auto const supplied = measurementModel(
        returning,
        Emrys::writesJacobians(),
        reads(path<Position>, path<Landmarks>[lastAndFirst]),
        outputSpace(Ranges{Range{}, 2}),
        additiveNoise(noise)
    );
    auto const automatic = measurementModel(
        ranges,
        reads(path<Position>, path<Landmarks>[lastAndFirst]),
        outputSpace(Ranges{Range{}, 2}),
        additiveNoise(noise)
    );
    expectSamePosterior(
        Emrys::update(mapPrior(), observe(methods::linearized(), supplied, observed)),
        Emrys::update(mapPrior(), observe(methods::linearized(), automatic, observed))
    );
}

#if GTEST_HAS_DEATH_TEST && !defined(NDEBUG) && !defined(EIGEN_NO_DEBUG)
// A repetition the block lacks, and a coordinate read by two items, are refused when the model
// meets the state.
TEST(SelectedReadsDeathTest, SelectionAsserts)
{
    auto const beyond = measurementModel(
        sighting,
        reads(path<Position>, path<Heading>, path<Landmarks>[3]),
        outputSpace(RangeBearing{}),
        additiveNoise(sightingNoise)
    );
    EXPECT_DEATH(
        std::ignore = Emrys::update(mapPrior(), observe(methods::linearized(), beyond, sightingObserved)),
        "repetition out of range"
    );
    auto const twice = measurementModel(
        sighting,
        reads(path<Position>, path<Heading>, path<Landmarks>[1], on<Sighted>(path<Landmarks>[Eigen::seqN(0, 2)])),
        outputSpace(RangeBearing{}),
        additiveNoise(sightingNoise)
    );
    EXPECT_DEATH(
        std::ignore = Emrys::update(mapPrior(), observe(methods::linearized(), twice, sightingObserved)),
        "must not read a coordinate twice"
    );
}
#endif
