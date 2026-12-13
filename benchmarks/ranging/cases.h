#pragma once

// The cases the ranging tests run: a dimension, an anchor count, a linearization, a scalar, and how
// EmrysFilter is given the ranges' noise, as GoogleTest types, shared by the agreement and
// allocation tests.

#include "scenario.h"

#include <gtest/gtest.h>

namespace Ranging
{

/// A case of the benchmark: a dimension, an anchor count, a linearization, a scalar, and how
/// EmrysFilter is given the ranges' noise.
template <
    int Dimension_,
    int AnchorCount_,
    Jacobian Kind_,
    typename Scalar_ = double,
    RangeNoise Noise_ = RangeNoise::Variances>
struct Case
{
    static constexpr int Dimension = Dimension_;
    static constexpr int AnchorCount = AnchorCount_;
    static constexpr Jacobian Kind{Kind_};
    using Scalar = Scalar_;
    static constexpr RangeNoise Noise{Noise_};
};

/// The planar and spatial cases, under both linearizations, in double and in float, the scalar of
/// an embedded target [embedded-builds], with the ranges' noise given by its variances
/// [diagonal-noise]; and the spatial case with the analytic Jacobian given the noise as a dense
/// matrix, in both scalars.
using Cases = ::testing::Types<
    Case<2, 4, Jacobian::Analytic>,
    Case<2, 4, Jacobian::AutoDiff>,
    Case<3, 6, Jacobian::Analytic>,
    Case<3, 6, Jacobian::AutoDiff>,
    Case<2, 4, Jacobian::Analytic, float>,
    Case<2, 4, Jacobian::AutoDiff, float>,
    Case<3, 6, Jacobian::Analytic, float>,
    Case<3, 6, Jacobian::AutoDiff, float>,
    Case<3, 6, Jacobian::Analytic, double, RangeNoise::Dense>,
    Case<3, 6, Jacobian::Analytic, float, RangeNoise::Dense>>;

/// A case of a benchmark against another library: a dimension, an anchor count, which filter, a
/// scalar, and how EmrysFilter is given the ranges' noise. mherb/kalman has no automatic
/// differentiation, nor has KFCore, so the Jacobian is analytic.
template <
    int Dimension_,
    int AnchorCount_,
    FilterKind Kind_,
    typename Scalar_ = double,
    RangeNoise Noise_ = RangeNoise::Variances>
struct KindCase
{
    static constexpr int Dimension = Dimension_;
    static constexpr int AnchorCount = AnchorCount_;
    static constexpr FilterKind Kind{Kind_};
    using Scalar = Scalar_;
    static constexpr RangeNoise Noise{Noise_};
};

/// Every filter of both libraries in the planar and spatial cases, in double and in float.
using MherbCases = ::testing::Types<
    KindCase<2, 4, FilterKind::Ekf>,
    KindCase<3, 6, FilterKind::Ekf>,
    KindCase<2, 4, FilterKind::Ekf, float>,
    KindCase<3, 6, FilterKind::Ekf, float>,
    KindCase<2, 4, FilterKind::Ukf>,
    KindCase<3, 6, FilterKind::Ukf>,
    KindCase<2, 4, FilterKind::Ukf, float>,
    KindCase<3, 6, FilterKind::Ukf, float>,
    KindCase<2, 4, FilterKind::SqrtEkf>,
    KindCase<3, 6, FilterKind::SqrtEkf>,
    KindCase<2, 4, FilterKind::SqrtEkf, float>,
    KindCase<3, 6, FilterKind::SqrtEkf, float>,
    KindCase<2, 4, FilterKind::SqrtUkf>,
    KindCase<3, 6, FilterKind::SqrtUkf>,
    KindCase<2, 4, FilterKind::SqrtUkf, float>,
    KindCase<3, 6, FilterKind::SqrtUkf, float>>;

/// The cases in which mherb/kalman's filter agrees with EmrysFilter's, and is timed without a mark:
/// the EKF in double, and the square-root EKF in double and in float. The others are timed with
/// one [benchmarks]: MherbDisagreementCases, and both UKFs in either scalar, since mherb/kalman's
/// update uses the sigma points its propagation moved, which leave out the process noise, rather
/// than points drawn from the propagated covariance, a difference of 7 to 13 mm in the mean.
using MherbAgreementCases = ::testing::Types<
    KindCase<2, 4, FilterKind::Ekf>,
    KindCase<3, 6, FilterKind::Ekf>,
    KindCase<2, 4, FilterKind::SqrtEkf>,
    KindCase<3, 6, FilterKind::SqrtEkf>,
    KindCase<2, 4, FilterKind::SqrtEkf, float>,
    KindCase<3, 6, FilterKind::SqrtEkf, float>>;

/// The EKF in float, in which mherb/kalman's does not agree with EmrysFilter's: its explicit inverse
/// of S loses up to a third of a meter of the mean in 2D with 4 anchors, where EmrysFilter's float
/// EKF stays within 1e-4 of its double one (mherb_agreement.cpp tests both, and mherb_benchmark.cpp
/// prints them).
using MherbDisagreementCases =
    ::testing::Types<KindCase<2, 4, FilterKind::Ekf, float>, KindCase<3, 6, FilterKind::Ekf, float>>;

/// The cases of the benchmark against TinyEKF, which has only the EKF: the planar and spatial
/// cases in double and in float.
using TinyEkfCases = ::testing::Types<
    KindCase<2, 4, FilterKind::Ekf>,
    KindCase<3, 6, FilterKind::Ekf>,
    KindCase<2, 4, FilterKind::Ekf, float>,
    KindCase<3, 6, FilterKind::Ekf, float>>;

/// The cases in which TinyEKF's EKF agrees with EmrysFilter's, and is timed without a mark: those
/// in double.
using TinyEkfAgreementCases = ::testing::Types<KindCase<2, 4, FilterKind::Ekf>, KindCase<3, 6, FilterKind::Ekf>>;

/// The cases in float, TinyEKF's default scalar, in which it does not agree: it strays up to 5e-4
/// relative in the mean and 2e-3 in the covariance in 2D with 4 anchors, where EmrysFilter's float
/// EKF stays within 1e-5 of its double one (tinyekf_agreement.cpp tests both, and
/// tinyekf_benchmark.cpp prints them).
using TinyEkfDisagreementCases =
    ::testing::Types<KindCase<2, 4, FilterKind::Ekf, float>, KindCase<3, 6, FilterKind::Ekf, float>>;

/// The cases of the benchmark against KFCore, whose U-D filter runs in float alone: the planar and
/// spatial cases, with EmrysFilter given the ranges' noise by its variances and as a dense matrix.
/// Its EKF agrees with EmrysFilter's U-D EKF, so no case is marked (kfcore_agreement.cpp).
using KfCoreCases = ::testing::Types<
    KindCase<2, 4, FilterKind::UdEkf, float>,
    KindCase<3, 6, FilterKind::UdEkf, float>,
    KindCase<2, 4, FilterKind::UdEkf, float, RangeNoise::Dense>,
    KindCase<3, 6, FilterKind::UdEkf, float, RangeNoise::Dense>>;

/// The cases of the benchmark against OpenCV, which has only the linear filter, run as an EKF: the
/// planar and spatial cases, and the planar case with 8 anchors, from which OpenCV's steps allocate
/// in double, each in double and in float.
using OpenCvCases = ::testing::Types<
    KindCase<2, 4, FilterKind::Ekf>,
    KindCase<2, 8, FilterKind::Ekf>,
    KindCase<3, 6, FilterKind::Ekf>,
    KindCase<2, 4, FilterKind::Ekf, float>,
    KindCase<2, 8, FilterKind::Ekf, float>,
    KindCase<3, 6, FilterKind::Ekf, float>>;

/// The cases in which OpenCV's EKF agrees with EmrysFilter's over the timed run, and is timed
/// without a mark: those in double (opencv_benchmark.cpp prints the long run).
using OpenCvAgreementCases = ::testing::Types<KindCase<2, 4, FilterKind::Ekf>, KindCase<3, 6, FilterKind::Ekf>>;

/// The cases in float, the default type of cv::KalmanFilter, in which it does not agree over the
/// timed run: it strays up to 2e-3 relative in the mean and 2e-2 in the covariance, where
/// EmrysFilter's float EKF stays within 3e-5 of its double one (opencv_agreement.cpp tests both,
/// and opencv_benchmark.cpp prints them).
using OpenCvDisagreementCases =
    ::testing::Types<KindCase<2, 4, FilterKind::Ekf, float>, KindCase<3, 6, FilterKind::Ekf, float>>;

/// The cases of the benchmark against FrancoisCarouge/Kalman, whose extended filter is the one it
/// has for this problem: the planar and spatial cases in double and in float. Its EKF agrees with
/// EmrysFilter's in both scalars, so no case is marked (carouge_agreement.cpp).
using CarougeCases = ::testing::Types<
    KindCase<2, 4, FilterKind::Ekf>,
    KindCase<3, 6, FilterKind::Ekf>,
    KindCase<2, 4, FilterKind::Ekf, float>,
    KindCase<3, 6, FilterKind::Ekf, float>>;

}  // namespace Ranging
