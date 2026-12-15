// The code that docs/spaces.md and docs/discrete-spaces.md show, and the
// checked factory of docs/patterns.md: tools/page_snippets.py copies each
// region into its page.

#include <EmrysFilter/EmrysFilter.h>

#include <gtest/gtest.h>

namespace {

namespace declaring {
// snippet: declaring-a-space
struct Position : Emrys::Linear<2> {};
struct Heading : Emrys::RadiansPi<1> {};  // periodic, in [-pi, pi)
struct Attitude : Emrys::UnitQuaternion<> {};
using State = Emrys::Composite<Position, Heading>;
// end snippet: declaring-a-space
}  // namespace declaring

// snippet: discrete-axes
struct Cruise {};
struct Turn {};
struct Maneuver : Emrys::Named<Cruise, Turn> {};
struct Inlier {};
struct Outlier {};
struct Sensor : Emrys::Named<Inlier, Outlier> {};
using Mode = Emrys::DiscreteProduct<Maneuver, Sensor>;  // 4 values

// end snippet: discrete-axes

template <typename Rates>
int checkedFactory(Rates const & rates) {
    // snippet: checked-factory
    auto const made = Emrys::ContinuousTimeMarkovChain<Maneuver>::create(rates);
    if (!made) {
        return 1;  // made.error() says what is wrong with the rates
    }
    auto const & chain = *made;
    // end snippet: checked-factory
    return chain.space().cardinality() == 2 ? 0 : 2;
}

TEST(PagesSpaces, ASpaceIsDeclaredFromItsBlocks) {
    EXPECT_EQ(Emrys::ValueVector<declaring::State>::RowsAtCompileTime, 3);
    EXPECT_EQ(Emrys::ValueVector<declaring::Attitude>::RowsAtCompileTime, 4);
    EXPECT_EQ(
        Emrys::DifferenceVector<declaring::Attitude>::RowsAtCompileTime,
        3);
}

TEST(PagesSpaces, AProductOfAxesHasAValuePerCombination) {
    EXPECT_EQ(Mode{}.cardinality(), 4);
}

TEST(PagesSpaces, ACheckedFactoryReportsWhatItCannotBuild) {
    EXPECT_EQ(checkedFactory(Eigen::Matrix2d{{-0.1, 0.1}, {0.4, -0.4}}), 0);
    EXPECT_EQ(checkedFactory(Eigen::Matrix2d{{0.1, -0.1}, {0.4, -0.4}}), 1);
}

}  // namespace
