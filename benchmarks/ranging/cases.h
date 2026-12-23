#pragma once

// The cases the ranging tests run: a size of the problem (scenario.h), a linearization or a filter, and a scalar, as
// GoogleTest types, shared by the agreement and allocation tests. Every list holds the three sizes, or is a
// template of a size, for the tests whose translation unit takes one size alone.

#include "scenario.h"

#include <gtest/gtest.h>

#include <type_traits>

namespace Ranging
{

/// A case of the benchmark: a size of the problem, a linearization, and a scalar.
template <typename Problem_, Jacobian Kind_, typename Scalar_ = double>
struct Case
{
    using Problem = Problem_;
    static constexpr int Dimension = Problem::Dimension;
    static constexpr int AnchorCount = Problem::AnchorCount;
    static constexpr Jacobian Kind{Kind_};
    using Scalar = Scalar_;
};

/// The size \a P under both linearizations, in double and in float, the scalar of an embedded target
/// [embedded-builds].
template <typename P>
using CasesAt = ::testing::Types<
    Case<P, Jacobian::Analytic>,
    Case<P, Jacobian::AutoDiff>,
    Case<P, Jacobian::Analytic, float>,
    Case<P, Jacobian::AutoDiff, float>>;

/// A case of a benchmark against another library: a size of the problem, which filter, and a scalar. mherb/kalman has
/// no automatic differentiation, nor has KFCore, so the Jacobian is analytic.
template <typename Problem_, FilterKind Kind_, typename Scalar_ = double>
struct KindCase
{
    using Problem = Problem_;
    static constexpr int Dimension = Problem::Dimension;
    static constexpr int AnchorCount = Problem::AnchorCount;
    static constexpr FilterKind Kind{Kind_};
    using Scalar = Scalar_;
};

/// The cases of the filter \a Kind at the three sizes in \a Scalar.
template <FilterKind Kind, typename Scalar = double>
using KindSizes =
    ::testing::Types<KindCase<Small, Kind, Scalar>, KindCase<Middle, Kind, Scalar>, KindCase<Large, Kind, Scalar>>;

/// The filter \a Kind of both libraries at the size \a P, in double and in float.
template <typename P, FilterKind Kind>
using MherbCasesAt = ::testing::Types<KindCase<P, Kind>, KindCase<P, Kind, float>>;

/// The cases of the filter \a Kind at the size \a P in which mherb/kalman's filter agrees with EmrysFilter's, and is
/// timed without a mark: the EKF in double and, at the small size, in float, and the square-root EKF in double and in
/// float. The others are timed with one [benchmarks]: the EKF in float at the two larger sizes, which
/// MherbDisagreementCaseAt names, and both UKFs in either scalar, since mherb/kalman's update uses the sigma points its
/// propagation moved, which leave out the process noise, rather than points drawn from the propagated covariance, a
/// difference in the mean of order millimeters.
template <typename P, FilterKind Kind>
    requires(Kind == FilterKind::Ekf || Kind == FilterKind::SqrtEkf)
using MherbAgreementCasesAt = std::conditional_t<
    Kind == FilterKind::SqrtEkf || std::is_same_v<P, Small>,
    MherbCasesAt<P, Kind>,
    ::testing::Types<KindCase<P, Kind>>>;

/// The EKF in float at the size \a P, one of the two larger, in which mherb/kalman's does not agree with
/// EmrysFilter's: its explicit inverse of S loses a part of the mean that EmrysFilter's float EKF keeps to within
/// float's precision of its double one (mherb_agreement.h tests both, and mherb_benchmark.cpp prints them). At the
/// small size S has two rows, and its inverse loses nothing that matters.
template <typename P>
    requires(!std::is_same_v<P, Small>)
using MherbDisagreementCaseAt = ::testing::Types<KindCase<P, FilterKind::Ekf, float>>;

/// The cases of the benchmark against TinyEKF, which has only the EKF: the three sizes in double and in float.
using TinyEkfCases = ::testing::Types<
    KindCase<Small, FilterKind::Ekf>,
    KindCase<Middle, FilterKind::Ekf>,
    KindCase<Large, FilterKind::Ekf>,
    KindCase<Small, FilterKind::Ekf, float>,
    KindCase<Middle, FilterKind::Ekf, float>,
    KindCase<Large, FilterKind::Ekf, float>>;

/// The cases in which TinyEKF's EKF agrees with EmrysFilter's, and is timed without a mark: those
/// in double, and the small size in float.
using TinyEkfAgreementCases = ::testing::Types<
    KindCase<Small, FilterKind::Ekf>,
    KindCase<Middle, FilterKind::Ekf>,
    KindCase<Large, FilterKind::Ekf>,
    KindCase<Small, FilterKind::Ekf, float>>;

/// The cases in float, TinyEKF's default scalar, at the two larger sizes, in which it does not agree: it strays from
/// EmrysFilter's double EKF further than EmrysFilter's float EKF does (tinyekf_agreement.cpp tests both, and
/// tinyekf_benchmark.cpp prints them). At the small size its float EKF stays as close as EmrysFilter's.
using TinyEkfDisagreementCases =
    ::testing::Types<KindCase<Middle, FilterKind::Ekf, float>, KindCase<Large, FilterKind::Ekf, float>>;

/// The cases of the benchmark against KFCore, whose U-D filter runs in float alone: the three sizes. Its EKF agrees
/// with EmrysFilter's U-D EKF, so no case is marked (kfcore_agreement.cpp).
using KfCoreCases = KindSizes<FilterKind::UdEkf, float>;

/// The cases of the benchmark against OpenCV, which has only the linear filter, run as an EKF: the three sizes, in
/// double and in float. OpenCV's steps allocate in double at the large size.
using OpenCvCases = ::testing::Types<
    KindCase<Small, FilterKind::Ekf>,
    KindCase<Middle, FilterKind::Ekf>,
    KindCase<Large, FilterKind::Ekf>,
    KindCase<Small, FilterKind::Ekf, float>,
    KindCase<Middle, FilterKind::Ekf, float>,
    KindCase<Large, FilterKind::Ekf, float>>;

/// The cases in which OpenCV's EKF agrees with EmrysFilter's over the timed run, and is timed
/// without a mark: those in double (opencv_benchmark.cpp prints the long run).
using OpenCvAgreementCases = KindSizes<FilterKind::Ekf>;

/// The cases in float, the default type of cv::KalmanFilter, in which it does not agree over the timed run: it strays
/// from EmrysFilter's double EKF further than EmrysFilter's float EKF does (opencv_agreement.cpp tests both, and
/// opencv_benchmark.cpp prints them).
using OpenCvDisagreementCases = KindSizes<FilterKind::Ekf, float>;

}  // namespace Ranging
