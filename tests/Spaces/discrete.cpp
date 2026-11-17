// The discrete spaces of Spaces/Discrete.h (step 5a, [discrete-spaces]): DiscreteSpace and
// DiscreteProduct cardinalities, strides, flat values and coordinates, and named values, by name,
// by index, and through nested products. The distributions over them are tested in
// tests/Distributions/categorical.cpp.

#include <EmrysFilter/Spaces/Discrete.h>

#include <gtest/gtest.h>

#include <array>
#include <type_traits>

using Emrys::DiscreteProduct;
using Emrys::DiscreteSpace;
using Emrys::Finite;
using Emrys::Linear;
using Emrys::Named;
using Emrys::TagPath;
using Emrys::valueOf;

namespace
{

struct Cruise
{};

struct Turn
{};

struct Maneuver : Named<Cruise, Turn>
{};

struct Inlier
{};

struct Outlier
{};

struct Sensor : Named<Inlier, Outlier>
{};

using Mode = DiscreteProduct<Maneuver, Sensor>;

struct SensorA : Named<Inlier, Outlier>
{};

struct SensorB : Named<Inlier, Outlier>
{};

struct Sensors : DiscreteProduct<SensorA, SensorB>
{};

using Nested = DiscreteProduct<Maneuver, Sensors>;

struct Cell : Finite<3>
{};

}  // namespace

// A product of fixed dimensions is empty, like a fixed-size Composite.
static_assert(std::is_empty_v<Mode> && std::is_empty_v<DiscreteProduct<Maneuver, Finite<3>>>);

// Named, Finite, and DiscreteProduct satisfy DiscreteSpace and Linear does not; fixed cardinalities
// and value indices are constexpr, a product with a dynamic axis has dynamic cardinality and a
// bound, and a run-time product reports cardinality, strides, flat values, and coordinates.
TEST(DiscreteSpace, Cardinalities)
{
    static_assert(DiscreteSpace<Maneuver> && DiscreteSpace<Mode> && DiscreteSpace<Finite<5>>);
    static_assert(DiscreteSpace<Finite<Eigen::Dynamic>> && DiscreteSpace<Nested>);
    static_assert(!DiscreteSpace<Linear<2>>);
    static_assert(std::is_empty_v<Maneuver> && std::is_empty_v<Finite<4>>);
    static_assert(Maneuver::Cardinality == 2 && Mode::Cardinality == 4 && Nested::Cardinality == 8);
    static_assert(Maneuver::index<Cruise>() == 0 && Maneuver::index<Turn>() == 1);
    static_assert(DiscreteProduct<Cell, Finite<Eigen::Dynamic>>::Cardinality == Eigen::Dynamic);
    static_assert(DiscreteProduct<Cell, Finite<Eigen::Dynamic, 4>>::MaxCardinality == 12);

    auto const grid = DiscreteProduct<Cell, Finite<Eigen::Dynamic>>{Cell{}, Finite<Eigen::Dynamic>{5}};
    EXPECT_EQ(grid.cardinality(), 15);
    EXPECT_EQ(grid.stride<0>(), 5);
    EXPECT_EQ(grid.stride<1>(), 1);
    EXPECT_EQ(grid.value({2, 3}), 13);
    EXPECT_EQ(grid.coordinates(13), (std::array<Eigen::Index, 2>{2, 3}));
    EXPECT_NE(grid, (DiscreteProduct<Cell, Finite<Eigen::Dynamic>>{Cell{}, Finite<Eigen::Dynamic>{4}}));
}

// valueOf<Names...>() flattens a product's named values with the last axis varying fastest, in any
// order of names, and a nested product flattens as if its axes were listed in place.
TEST(DiscreteSpace, ValuesByName)
{
    // The last dimension varies fastest.
    EXPECT_EQ((valueOf<Mode, Cruise, Inlier>()), 0);
    EXPECT_EQ((valueOf<Mode, Cruise, Outlier>()), 1);
    EXPECT_EQ((valueOf<Mode, Turn, Inlier>()), 2);
    EXPECT_EQ((valueOf<Mode, Outlier, Turn>()), 3);
    EXPECT_EQ((valueOf<Maneuver, Turn>()), 1);

    // A nested product flattens as if its dimensions were listed in place.
    EXPECT_EQ((valueOf<Nested, Turn, TagPath<SensorA, Inlier>, TagPath<SensorB, Outlier>>()), 5);
    EXPECT_EQ((valueOf<Nested, Turn, TagPath<Sensors, SensorA, Outlier>, TagPath<SensorB, Outlier>>()), 7);
    EXPECT_EQ((DiscreteProduct<Maneuver, SensorA, SensorB>{}.value({1, 0, 1})), 5);
}

namespace
{

struct Row : Finite<Eigen::Dynamic>
{
    using Finite::Finite;
};

/** \returns 1 for the mode (Turn, Outlier), whose flat index is a constant expression usable as a case label */
int
isTurnOutlier(Eigen::Index mode)
{
    switch (mode)
    {
        case valueOf<Mode, Turn, Outlier>():
            return 1;
        default:
            return 0;
    }
}

}  // namespace

// at<Axis>(i) gives an axis without names its value, alone or beside named values, in any order; a
// Named axis takes an index too, and a product takes one per leaf axis in order. valueOf() of a
// fixed-size space is a constant expression, and of a run-time one counts its run-time cardinality.
TEST(DiscreteSpace, ValuesByIndex)
{
    using Gridded = DiscreteProduct<Maneuver, Cell>;
    static_assert(valueOf<Gridded, Turn>(Emrys::at<Cell>(2)) == 5);
    static_assert(valueOf<Gridded>(Emrys::at<Cell>(2), Emrys::at<Maneuver>(1)) == 5);
    static_assert(valueOf<Gridded>(Emrys::at<Gridded>(1, 2)) == 5);
    static_assert(valueOf<Turn>(Gridded{}, Emrys::at<Cell>(2)) == 5);
    static_assert(valueOf<Mode, Turn, Outlier>() == 3);
    EXPECT_EQ(isTurnOutlier(3), 1);
    EXPECT_EQ(isTurnOutlier(2), 0);

    // A nested product takes one index per leaf axis, so Sensors's two flatten in place.
    static_assert(valueOf<Nested, Turn>(Emrys::at<Sensors>(1, 1)) == 7);
    static_assert(valueOf<Nested, Turn, TagPath<SensorA, Inlier>>(Emrys::at<TagPath<Sensors, SensorB>>(1)) == 5);

    auto const space = DiscreteProduct<Maneuver, Row>{Maneuver{}, Row{5}};
    EXPECT_EQ(valueOf<Turn>(space, Emrys::at<Row>(3)), 8);
    EXPECT_EQ(valueOf<Cruise>(space, Emrys::at<Row>(4)), 4);
}
