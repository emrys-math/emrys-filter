#pragma once

/** \file
 * Colored noise as one block of the state (decisions.md [colored-noise]): ColoredNoiseStates, the space of a shaping
 * filter's states, which a user's tag derives from, and ColoredNoise, the process model of that block, built from one
 * piece of each kind the space lists, with the output that a measurement or a process model reads and the stationary
 * prior. A piece is a built-in model written with no path, RandomWalk<>, OuProcess<>, DampedOscillator<>, an
 * ouCascade() of them, or a linearTimeDerivative(A, L) of fixed size, whose step and noise are the model's own;
 * weighted() gives its output weights. Read docs/process-models.md, "Colored noise", for how to use them.
 */

#include <algorithm>
#include <array>
#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

#include <Eigen/Eigenvalues>
#include <Eigen/LU>

#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Math.h>
#include <EmrysFilter/Core/Multiply.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Models/Linearization.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Coordinates.h>
#include <EmrysFilter/Spaces/TagPath.h>

namespace Emrys
{

namespace internal
{

/** A piece \a Piece of a ColoredNoise with its output weights, \a Count of the type \a Weight, which weighted()
 * gives.
 */
template <typename Piece, typename Weight, std::size_t Count>
struct WeightedPiece
{
    Piece piece;                          ///< the piece
    std::array<Weight, Count> weights{};  ///< the weight of each of its states, in order
};

/** \returns \a piece, a piece of a ColoredNoise given with no weights */
template <typename Piece>
[[nodiscard]] Piece const &
unweighted(Piece const & piece)
{
    // NOLINTNEXTLINE(bugprone-return-const-ref-from-parameter): the identity case of the overloads
    return piece;
}

/** \returns the piece of \a weighted, without its weights */
template <typename Piece, typename Weight, std::size_t Count>
[[nodiscard]] Piece const &
unweighted(WeightedPiece<Piece, Weight, Count> const & weighted)
{
    return weighted.piece;
}

/** \returns the stationary covariance \f$ P \f$ of \f$ dx = A x\,dt + dw \f$, with \a generator \f$ A \f$ stable and
 * \a diffusion \f$ D \f$ the spectral density of \f$ w \f$: the solution of the Lyapunov equation
 * \f$ A P + P A^T + D = 0 \f$ of \ref Sarkka2019 "Särkkä and Solin (2019)", (6.69), as the linear system \f$ (I \otimes
 * A + A \otimes I) \operatorname{vec} P =
 * -\operatorname{vec} D \f$, symmetrized
 */
template <typename T, int M>
[[nodiscard]] Eigen::Matrix<T, M, M>
lyapunovCovariance(Eigen::Matrix<T, M, M> const & generator, Eigen::Matrix<T, M, M> const & diffusion)
{
    constexpr int K = M * M;
    using System = Eigen::Matrix<T, K, K>;
    using Vector = Eigen::Matrix<T, K, 1>;
    using Matrix = Eigen::Matrix<T, M, M>;
    System system = System::Zero();
    for (int i = 0; i < M; ++i)
    {
        system.template block<M, M>(i * M, i * M) += generator;
        for (int j = 0; j < M; ++j)
        {
            system.template block<M, M>(i * M, j * M).diagonal().array() += generator(i, j);
        }
    }
    Vector const right = -Eigen::Map<Vector const>(diffusion.data());
    Vector const solution = system.fullPivLu().solve(right);
    Matrix const p = Eigen::Map<Matrix const>(solution.data());
    Matrix symmetric = (p + p.transpose()) / T(2);
    return symmetric;
}

/** The parameters of a piece of a ColoredNoise of the kind \a Kind, in \a Scalar, and its step, noise, and stationary
 * covariance over each coordinate: none for a type that is no kind, which says so by \c IsKind.
 */
template <typename Kind, typename Scalar>
struct PieceParams
{
    static constexpr bool IsKind = false;  ///< \a Kind is no kind of piece
    static constexpr int States = 1;       ///< a placeholder, so that a space of it is formed before its check fails
    static constexpr bool Stationary = false;  ///< a placeholder
};

/// \cond INTERNAL_SPECIALIZATIONS
template <typename S, typename Scalar>
struct PieceParams<RandomWalk<UnplacedBlock<0>, S>, Scalar>
{
    static constexpr bool IsKind = true;
    static constexpr int States = 1;
    static constexpr bool Stationary = false;

    Scalar spectralDensity = 0;  // Q_c of each coordinate

    PieceParams() = default;

    explicit PieceParams(RandomWalk<UnplacedBlock<0>, S> const & piece)
        : spectralDensity{Scalar(piece.spectralDensity()(0, 0))}
    {}

    template <typename T>
    [[nodiscard]] Eigen::Matrix<T, 1, 1>
    transition(T) const
    {
        return Eigen::Matrix<T, 1, 1>::Identity();
    }

    template <typename T>
    [[nodiscard]] Eigen::Matrix<T, 1, 1>
    noise(T dt) const
    {
        return Eigen::Matrix<T, 1, 1>{dt * T(spectralDensity)};
    }
};

template <typename S, typename Scalar>
struct PieceParams<OuProcess<UnplacedBlock<0>, S>, Scalar>
{
    static constexpr bool IsKind = true;
    static constexpr int States = 1;
    static constexpr bool Stationary = true;

    Scalar timeConstant = 1;  // tau
    Scalar variance = 0;      // sigma^2

    PieceParams() = default;

    explicit PieceParams(OuProcess<UnplacedBlock<0>, S> const & piece)
        : timeConstant{Scalar(piece.timeConstant())}
        , variance{Scalar(piece.variance())}
    {}

    template <typename T>
    [[nodiscard]] Eigen::Matrix<T, 1, 1>
    transition(T dt) const
    {
        return Eigen::Matrix<T, 1, 1>{Eigen::numext::exp(T(-dt / T(timeConstant)))};
    }

    template <typename T>
    [[nodiscard]] Eigen::Matrix<T, 1, 1>
    noise(T dt) const
    {
        T const phi = Eigen::numext::exp(T(-dt / T(timeConstant)));
        return Eigen::Matrix<T, 1, 1>{T(variance) * (1 - phi * phi)};
    }

    template <typename T>
    [[nodiscard]] Eigen::Matrix<T, 1, 1>
    stationary() const
    {
        return Eigen::Matrix<T, 1, 1>{T(variance)};
    }
};

template <typename S, typename Scalar>
struct PieceParams<DampedOscillator<UnplacedBlock<0>, UnplacedBlock<1>, S>, Scalar>
{
    static constexpr bool IsKind = true;
    static constexpr int States = 2;
    static constexpr bool Stationary = true;

    Scalar naturalFrequency = 1;  // w0
    Scalar dampingRatio = 1;      // zeta
    Scalar variance = 0;          // sigma^2 of the value

    PieceParams() = default;

    explicit PieceParams(DampedOscillator<UnplacedBlock<0>, UnplacedBlock<1>, S> const & piece)
        : naturalFrequency{Scalar(piece.naturalFrequency())}
        , dampingRatio{Scalar(piece.dampingRatio())}
        , variance{Scalar(piece.variance())}
    {}

    template <typename T>
    [[nodiscard]] Eigen::Matrix<T, 2, 2>
    transition(T dt) const
    {
        return oscillatorTransition(naturalFrequency, dampingRatio, dt);
    }

    template <typename T>
    [[nodiscard]] Eigen::Matrix<T, 2, 2>
    noise(T dt) const
    {
        return oscillatorNoise(naturalFrequency, dampingRatio, variance, dt);
    }

    template <typename T>
    [[nodiscard]] Eigen::Matrix<T, 2, 2>
    stationary() const
    {
        T const w0 = T(naturalFrequency);
        Eigen::Matrix<T, 2, 2> result = Eigen::Matrix<T, 2, 2>::Zero();
        result(0, 0) = T(variance);
        result(1, 1) = w0 * w0 * T(variance);
        return result;
    }
};

/// \endcond

/** The bottom \a Bottom of an OuCascade with its spectral density in \a Scalar: a RandomWalk in \a Scalar, and any
 * other bottom as it is.
 */
template <typename Bottom, typename Scalar>
struct BottomInScalarOf
{
    using type = Bottom;  ///< the bottom as it is
};

/// \cond INTERNAL_SPECIALIZATIONS
template <typename P, typename S, typename Scalar>
struct BottomInScalarOf<RandomWalk<P, S>, Scalar>
{
    using type = RandomWalk<P, Scalar>;
};

/// \endcond

/// \cond INTERNAL_SPECIALIZATIONS
template <typename S, typename Bottom, int... K, typename Scalar>
struct PieceParams<OuCascade<S, Bottom, UnplacedBlock<K>...>, Scalar>
{
    using Kind = OuCascade<S, Bottom, UnplacedBlock<K>...>;
    using Form = OuCascadeForm<Scalar, typename BottomInScalarOf<Bottom, Scalar>::type, UnplacedBlock<K>...>;
    using Step = typename Form::Step;
    using Noise = typename Form::Noise;

    static constexpr int Layers = int(sizeof...(K));
    static constexpr bool Walks = isRandomWalk<Bottom>;
    static constexpr bool IsKind = std::is_same_v<Bottom, RevertsToZero> || Walks || isConstant<Bottom>;
    static constexpr int States = Step::Blocks;
    static constexpr bool Stationary = std::is_same_v<Bottom, RevertsToZero>;

    Step step{};      // the cascade's transition
    Noise gramian{};  // the cascade's noise, Gramians of its layers and its bottom

    PieceParams() = default;

    explicit PieceParams(Kind const & piece)
        : step{converted(piece.timeConstants())}
        , gramian{converted(piece.timeConstants()), converted(piece.variances()), spectralDensityOf(piece)}
    {}

    /** \returns \a values in \a Scalar */
    [[nodiscard]] static std::array<Scalar, std::size_t(Layers)>
    converted(std::array<S, std::size_t(Layers)> const & values)
    {
        auto result = std::array<Scalar, std::size_t(Layers)>{};
        std::ranges::transform(values, result.begin(), [](S const & value) {
            return Scalar(value);
        });
        return result;
    }

    /** \returns the spectral density of the bottom of \a piece in \a Scalar, or NoSpectralDensity */
    [[nodiscard]] static auto
    spectralDensityOf([[maybe_unused]] Kind const & piece)
    {
        if constexpr (Walks)
        {
            return Eigen::Matrix<Scalar, 1, 1>{piece.spectralDensity().template cast<Scalar>()};
        }
        else
        {
            return NoSpectralDensity{};
        }
    }

    template <typename T>
    [[nodiscard]] Eigen::Matrix<T, States, States>
    transition(T dt) const
    {
        return step.transition(dt);
    }

    template <typename T>
    [[nodiscard]] Eigen::Matrix<T, States, States>
    noise(T dt) const
    {
        [[maybe_unused]] auto const [layers, bottom] = gramian.gramians(dt);
        if constexpr (Walks)
        {
            Eigen::Matrix<T, States, States> result = layers + bottom * T(gramian.spectralDensity(0, 0));
            return result;
        }
        else
        {
            return layers;
        }
    }

    template <typename T>
    [[nodiscard]] Eigen::Matrix<T, States, States>
    stationary() const
    {
        using Matrix = Eigen::Matrix<T, States, States>;
        Matrix const generator = ouGenerator<Layers, States, T>(step.timeConstants);
        Matrix diffusion = Matrix::Zero();
        for (int k = 0; k < Layers; ++k)
        {
            T const timeConstant = T(gramian.timeConstants[std::size_t(k)]);
            diffusion(k, k) = 2 * T(gramian.variances[std::size_t(k)]) / timeConstant;
        }
        return lyapunovCovariance<T, States>(generator, diffusion);
    }
};

/// \endcond

/** The input \a Input of a LinearTimeDerivative, its \f$ L \f$, in \a Scalar with \a Rows rows; IdentityInput as it
 * is.
 */
template <typename Input, typename Scalar, int Rows>
struct InputInScalarOf
{
    using type = Eigen::Matrix<Scalar, Rows, Input::ColsAtCompileTime>;  ///< \f$ L \f$ in \a Scalar
};

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Scalar, int Rows>
struct InputInScalarOf<IdentityInput, Scalar, Rows>
{
    using type = IdentityInput;
};

template <typename MatrixA, typename Input, typename Scalar>
    requires(
        MatrixA::RowsAtCompileTime > 0 && MatrixA::ColsAtCompileTime == MatrixA::RowsAtCompileTime
        && (std::is_same_v<Input, IdentityInput> || Input::RowsAtCompileTime == MatrixA::RowsAtCompileTime)
        && (std::is_same_v<Input, IdentityInput> || Input::ColsAtCompileTime > 0)
    )
struct PieceParams<LinearTimeDerivative<MatrixA, Input>, Scalar>
{
    static constexpr bool IsKind = true;
    static constexpr int States = MatrixA::RowsAtCompileTime;
    static constexpr bool Stationary = true;

    using Matrix = Eigen::Matrix<Scalar, States, States>;
    using InputMatrix = typename InputInScalarOf<Input, Scalar, States>::type;

    Matrix generator = uninitialized<Matrix>();          // A
    Matrix diffusion = uninitialized<Matrix>();          // L L^T, or the identity
    EMRYS_FILTER_NO_UNIQUE_ADDRESS InputMatrix input{};  // L

    PieceParams() = default;

    explicit PieceParams(LinearTimeDerivative<MatrixA, Input> const & piece)
        : generator{piece.matrix.template cast<Scalar>()}
        , diffusion{Matrix::Identity()}
    {
        if constexpr (!std::is_same_v<Input, IdentityInput>)
        {
            input = piece.input.template cast<Scalar>();
            diffusion = input * input.transpose();
        }
    }

    template <typename T>
    [[nodiscard]] Eigen::Matrix<T, States, States>
    transition(T dt) const
    {
        return LinearTimeDerivativeStep<Matrix, InputMatrix>{generator, input}.template transition<T>(dt);
    }

    template <typename T>
    [[nodiscard]] Eigen::Matrix<T, States, States>
    noise(T dt) const
    {
        Eigen::Matrix<T, States, States> result =
            LinearTimeDerivativeStep<Matrix, InputMatrix>{generator, input}.template vanLoanNoise<T>(diffusion, dt);
        return result;
    }

    template <typename T>
    [[nodiscard]] Eigen::Matrix<T, States, States>
    stationary() const
    {
        EMRYS_FILTER_ASSERT(
            Eigen::EigenSolver<Matrix>(generator, false).eigenvalues().real().maxCoeff() < 0
            && "the A of a general piece of colored noise that has a stationary covariance is stable, its eigenvalues "
               "in the left half-plane"
        );
        Eigen::Matrix<T, States, States> const a = generator.template cast<T>();
        Eigen::Matrix<T, States, States> const d = diffusion.template cast<T>();
        return lyapunovCovariance<T, States>(a, d);
    }
};

/// \endcond

/** A block of \a N coordinates, state \a J of piece \a K of a ColoredNoiseStates, with no name a user writes. */
template <int N, std::size_t K, int J>
struct ColoredNoiseState : Linear<N>
{};

/** The space of piece \a K, of the kind \a Kind, of a ColoredNoiseStates of blocks of \a N coordinates: a Composite of
 * its states, \a Indices counting them.
 */
template <
    int N,
    std::size_t K,
    typename Kind,
    typename Indices = std::make_integer_sequence<int, PieceParams<Kind, double>::States>>
struct ColoredNoisePieceSpaceOf;

/// \cond INTERNAL_SPECIALIZATIONS
template <int N, std::size_t K, typename Kind, int... J>
struct ColoredNoisePieceSpaceOf<N, K, Kind, std::integer_sequence<int, J...>>
{
    using type = Composite<ColoredNoiseState<N, K, J>...>;
};

/// \endcond

/** The block of piece \a K, of the kind \a Kind, of a ColoredNoiseStates of blocks of \a N coordinates, which
 * ColoredNoiseStates::Piece names.
 */
template <int N, std::size_t K, typename Kind>
struct ColoredNoisePiece : ColoredNoisePieceSpaceOf<N, K, Kind>::type
{};

/** The Composite of the pieces of the kinds \a Kinds, \a Indices counting them, each of states of \a N coordinates. */
template <int N, typename Indices, typename... Kinds>
struct ColoredNoiseCompositeOf;

/// \cond INTERNAL_SPECIALIZATIONS
template <int N, std::size_t... K, typename... Kinds>
struct ColoredNoiseCompositeOf<N, std::index_sequence<K...>, Kinds...>
{
    using type = Composite<ColoredNoisePiece<N, K, Kinds>...>;
};

/// \endcond

}  // namespace internal

/** \ingroup Models
 * \brief The space of the states of a shaping filter, the colored noise of a ColoredNoise model: a piece of each of
 * the kinds \a Kinds, in order, each of its states a block of \a N coordinates (decisions.md [colored-noise]).
 *
 * A tag derives from it as from Linear, <tt>struct GyroError : ColoredNoiseStates<1, RandomWalk<>, OuProcess<>>
 * {};</tt>, and goes in the state's Composite. The kinds are what a ColoredNoise takes: RandomWalk<>, OuProcess<>, and
 * DampedOscillator<>, written with no path, of one, one, and two states; an OuCascadeOf such models, of a state per
 * layer and one for a bottom that is a RandomWalk<> or a Constant<>; and the type of a linearTimeDerivative(A, L) of
 * fixed size, LinearTimeDerivative, of a state per row of \f$ A \f$. Each coordinate is independent of the others and
 * takes the same parameters, as each coordinate of an OuProcess model's block does.
 *
 * It is a Composite with a block per piece, Piece<K>, itself a Composite of the piece's states, whose tags have no
 * names a user writes: <tt>path<GyroError, GyroError::Piece<1>></tt> names piece 1, to read it apart from the rest.
 */
template <int N, typename... Kinds>
struct ColoredNoiseStates : internal::ColoredNoiseCompositeOf<N, std::index_sequence_for<Kinds...>, Kinds...>::type
{
    static_assert(N > 0, "the states of a ColoredNoiseStates are blocks of a fixed, positive number of coordinates");
    static_assert(
        (internal::PieceParams<Kinds, double>::IsKind && ...),
        "each kind of a ColoredNoiseStates is a model written with no path, RandomWalk<>, OuProcess<>, or "
        "DampedOscillator<>; an OuCascadeOf such models whose bottom is zero, a RandomWalk<>, or a Constant<>; or a "
        "LinearTimeDerivative of fixed size"
    );

    static constexpr int Dimension = N;  ///< the coordinates of each state, and of the output
    static constexpr int StateCount = (0 + ... + internal::PieceParams<Kinds, double>::States);  ///< the states
    static constexpr int PieceCount = int(sizeof...(Kinds));                                     ///< the pieces

    using KindList = std::tuple<Kinds...>;  ///< the kinds, in order

    /** The block of piece \a K. */
    template <std::size_t K>
    using Piece = internal::ColoredNoisePiece<N, K, std::tuple_element_t<K, KindList>>;
};

namespace internal
{

/** Declared, never defined: matched by a pointer to a ColoredNoiseStates or a tag derived from one. */
template <int N, typename... Kinds>
ColoredNoiseStates<N, Kinds...> *
coloredNoiseStates(ColoredNoiseStates<N, Kinds...> const *);

/** A ColoredNoiseStates, or a tag derived from one. */
template <typename T>
concept IsColoredNoiseStates = requires(T const * t) { coloredNoiseStates(t); };

/** The pieces of a ColoredNoise in \a Scalar, of the kinds \a Kinds, with their step, noise, and stationary
 * covariance over each coordinate, each block-diagonal by piece.
 */
template <typename Scalar, typename... Kinds>
struct ColoredNoisePieces
{
    static constexpr int PieceCount = int(sizeof...(Kinds));                                     ///< the pieces
    static constexpr int States = (0 + ... + PieceParams<Kinds, Scalar>::States);                ///< their states
    static constexpr bool Stationary = (true && ... && PieceParams<Kinds, Scalar>::Stationary);  ///< all stationary

    /// each piece's number of states
    static constexpr std::array<int, sizeof...(Kinds)> Sizes{PieceParams<Kinds, Scalar>::States...};

    /// each piece's first state
    static constexpr std::array<int, sizeof...(Kinds)> Starts = [] {
        auto result = std::array<int, sizeof...(Kinds)>{};
        int start = 0;
        for (std::size_t k = 0; k < sizeof...(Kinds); ++k)
        {
            result[k] = start;
            start += Sizes[k];
        }
        return result;
    }();

    using ScalarType = Scalar;  ///< the scalar of the parameters

    std::tuple<PieceParams<Kinds, Scalar>...> pieces{};  ///< the pieces' parameters, in order

    /** \returns the pieces of the parameters of \a given, one piece of each kind, each as it is or weighted() */
    template <typename... Given>
    [[nodiscard]] static ColoredNoisePieces
    of(Given const &... given)
    {
        return ColoredNoisePieces{{PieceParams<Kinds, Scalar>{unweighted(given)}...}};
    }

    /** \returns the transition over \a dt of each coordinate, in the scalar of \a dt */
    template <typename T>
    [[nodiscard]] Eigen::Matrix<T, States, States>
    transition(T dt) const
    {
        Eigen::Matrix<T, States, States> result = Eigen::Matrix<T, States, States>::Zero();
        [&]<std::size_t... K>(std::index_sequence<K...>) {
            ((result.template block<Sizes[K], Sizes[K]>(Starts[K], Starts[K]) =
                  std::get<K>(pieces).template transition<T>(dt)),
             ...);
        }(std::index_sequence_for<Kinds...>{});
        return result;
    }

    /** \returns the noise over \a dt of each coordinate, in the scalar of \a dt */
    template <typename T>
    [[nodiscard]] Eigen::Matrix<T, States, States>
    noise(T dt) const
    {
        Eigen::Matrix<T, States, States> result = Eigen::Matrix<T, States, States>::Zero();
        [&]<std::size_t... K>(std::index_sequence<K...>) {
            ((result.template block<Sizes[K], Sizes[K]>(Starts[K], Starts[K]) =
                  std::get<K>(pieces).template noise<T>(dt)),
             ...);
        }(std::index_sequence_for<Kinds...>{});
        return result;
    }

    /** \returns the stationary covariance of each coordinate, in \a T, where every piece has one */
    template <typename T>
    [[nodiscard]] Eigen::Matrix<T, States, States>
    stationary() const
        requires(Stationary)
    {
        Eigen::Matrix<T, States, States> result = Eigen::Matrix<T, States, States>::Zero();
        [&]<std::size_t... K>(std::index_sequence<K...>) {
            ((result.template block<Sizes[K], Sizes[K]>(Starts[K], Starts[K]) =
                  std::get<K>(pieces).template stationary<T>()),
             ...);
        }(std::index_sequence_for<Kinds...>{});
        return result;
    }
};

/** The function of a ColoredNoise over its block under \a Block, each state of \a N coordinates, with the pieces
 * \a Pieces: each coordinate of each state moves by the pieces' transition (ColoredNoisePieces::transition()), so that
 * the block moves by \f$ \Phi \otimes I \f$, which is its Jacobian. It also holds the output weight of each state.
 */
template <typename Block, int N, typename Pieces>
struct ColoredNoiseStep
{
    static constexpr int States = Pieces::States;                           ///< the states
    using Weights = Eigen::Matrix<typename Pieces::ScalarType, 1, States>;  ///< a weight per state

    Pieces pieces{};                    ///< the pieces' parameters
    Weights weights = Weights::Zero();  ///< the output weight of each state

    /** \returns the block moved over \a dt, with \f$ \Phi \otimes I \f$ as its Jacobian over the input's differences */
    template <typename In, typename Out, typename X, typename TimeScalar>
    [[nodiscard]] auto
    operator()(In const & inSpace, Out const & outSpace, X const & x, TimeScalar dt) const
    {
        using T = ScalarOf<X>;
        using JacobianMatrix = CrossMatrixOf<Out, In, TimeScalar>;
        auto const phi = pieces.template transition<TimeScalar>(dt);
        Eigen::Index const in = blockRows<Block>(inSpace).start;
        Eigen::Index const out = blockRows<Block>(outSpace).start;
        Eigen::Index const inDifferences = differenceBlockRows<Block>(inSpace).start;
        Eigen::Index const outDifferences = differenceBlockRows<Block>(outSpace).start;
        typename Moments<Out, T>::VectorType y = zeros<T>(outSpace);
        JacobianMatrix jacobian = JacobianMatrix::Zero(differenceDimension(outSpace), differenceDimension(inSpace));
        for (std::size_t k = 0; k < Pieces::Sizes.size(); ++k)
        {
            int const first = Pieces::Starts[k];
            int const end = first + Pieces::Sizes[k];
            for (int i = first; i < end; ++i)
            {
                for (int j = first; j < end; ++j)
                {
                    TimeScalar const coefficient = phi(i, j);
                    middleRowsOf<N>(y, out + i * N, N) += T(coefficient) * middleRowsOf<N>(x, in + j * N, N);
                    blockOf<N, N>(jacobian, outDifferences + i * N, inDifferences + j * N, N, N)
                        .diagonal()
                        .setConstant(coefficient);
                }
            }
        }
        return withJacobian(std::move(y), std::move(jacobian));
    }
};

/** The noise of a ColoredNoise over a step, over its block under \a Block, each state of \a N coordinates, with the
 * pieces \a Pieces: the pieces' noise (ColoredNoisePieces::noise()) on each coordinate, \f$ Q \otimes I \f$.
 */
template <typename Block, int N, typename Pieces>
struct ColoredNoiseNoise
{
    Pieces pieces{};  ///< the pieces' parameters

    /** \returns \f$ Q \otimes I \f$ over \a dt, over the differences of \a outSpace */
    template <typename Out, typename TimeScalar>
    [[nodiscard]] typename Moments<Out, TimeScalar>::MatrixType
    operator()(Out const & outSpace, TimeScalar dt) const
    {
        using Matrix = typename Moments<Out, TimeScalar>::MatrixType;
        auto const q = pieces.template noise<TimeScalar>(dt);
        Eigen::Index const start = differenceBlockRows<Block>(outSpace).start;
        Eigen::Index const n = differenceDimension(outSpace);
        Matrix result = Matrix::Zero(n, n);
        for (std::size_t k = 0; k < Pieces::Sizes.size(); ++k)
        {
            int const first = Pieces::Starts[k];
            int const end = first + Pieces::Sizes[k];
            for (int i = first; i < end; ++i)
            {
                for (int j = first; j < end; ++j)
                {
                    blockOf<N, N>(result, start + i * N, start + j * N, N, N).diagonal().setConstant(q(i, j));
                }
            }
        }
        return result;
    }
};

/** The pieces in \a Scalar of the kinds in the tuple type \a KindList. */
template <typename Scalar, typename KindList>
struct ColoredNoisePiecesOf;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Scalar, typename... Kinds>
struct ColoredNoisePiecesOf<Scalar, std::tuple<Kinds...>>
{
    using type = ColoredNoisePieces<Scalar, Kinds...>;
};

/// \endcond

/** The parts of a ColoredNoise in \a Scalar over the block under \a Block: none, where \a Block is no
 * ColoredNoiseStates, which the model then refuses.
 */
template <typename Block, typename Scalar>
struct ColoredNoiseForm
{
    static constexpr bool IsStates = false;             ///< \a Block is no ColoredNoiseStates
    static constexpr int Dimension = 1;                 ///< a placeholder
    using KindList = std::tuple<>;                      ///< no kinds
    using Pieces = ColoredNoisePieces<Scalar>;          ///< no pieces
    using Step = ColoredNoiseStep<Block, 1, Pieces>;    ///< a placeholder
    using Noise = ColoredNoiseNoise<Block, 1, Pieces>;  ///< a placeholder
};

/** The parts of a ColoredNoise in \a Scalar over the block under \a Block, a ColoredNoiseStates or a tag derived from
 * one: its kinds, its pieces, its step, and its noise.
 */
template <IsColoredNoiseStates Block, typename Scalar>
struct ColoredNoiseForm<Block, Scalar>
{
    /// the ColoredNoiseStates the block's tag derives from
    using States = std::remove_pointer_t<decltype(coloredNoiseStates(std::declval<Block const *>()))>;

    static constexpr bool IsStates = true;                                 ///< a ColoredNoiseStates
    static constexpr int Dimension = States::Dimension;                    ///< the coordinates of each state
    using KindList = typename States::KindList;                            ///< the kinds of the pieces
    using Pieces = typename ColoredNoisePiecesOf<Scalar, KindList>::type;  ///< the pieces
    using Step = ColoredNoiseStep<Block, Dimension, Pieces>;               ///< the step
    using Noise = ColoredNoiseNoise<Block, Dimension, Pieces>;             ///< the noise
};

/** Whether \a Piece, given to a ColoredNoise, is a piece of the kind \a Kind: one of that type, or weighted() of
 * one.
 */
template <typename Kind, typename Piece>
inline constexpr bool isPieceOf = std::is_same_v<Kind, Piece>;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Kind, typename Weight, std::size_t Count>
inline constexpr bool isPieceOf<Kind, WeightedPiece<Kind, Weight, Count>> = true;
/// \endcond

/** Whether \a Given are one piece of each kind in the tuple type \a KindList, in order. */
template <typename KindList, typename... Given>
inline constexpr bool piecesMatch = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename... Kinds, typename... Given>
    requires(sizeof...(Kinds) == sizeof...(Given))
inline constexpr bool piecesMatch<std::tuple<Kinds...>, Given...> = (isPieceOf<Kinds, Given> && ...);

/// \endcond

/** Writes the default output weight of a piece given with none, its first state's, at \a first of \a weights. */
template <typename Weights, typename Piece>
void
writeWeights(Weights & weights, int first, Piece const &)
{
    weights(first) = 1;
}

/** Writes the output weights of the piece \a weighted from \a first of \a weights. */
template <typename Weights, typename Piece, typename Weight, std::size_t Count>
void
writeWeights(Weights & weights, int first, WeightedPiece<Piece, Weight, Count> const & weighted)
{
    using Scalar = typename Weights::Scalar;
    for (std::size_t c = 0; c < Count; ++c)
    {
        weights(first + int(c)) = Scalar(weighted.weights[c]);
    }
}

/** \returns the step \a Step of a ColoredNoise whose states list the kinds in the tuple type \a KindList, from
 * \a given, one piece of each kind, each as it is or weighted(); a static_assert names the mismatch otherwise
 */
template <typename Step, typename KindList, typename... Given>
[[nodiscard]] Step
coloredNoiseStep(Given const &... given)
{
    if constexpr (!piecesMatch<KindList, Given...>)
    {
        static_assert(
            alwaysFalse<KindList>,
            "a ColoredNoise takes one piece of each kind that its states list, in their order, each as it is or "
            "weighted()"
        );
        return Step{};
    }
    else
    {
        auto step = Step{};
        step.pieces = decltype(step.pieces)::of(given...);
        using Pieces = decltype(step.pieces);
        [&]<std::size_t... K>(std::index_sequence<K...>) {
            (writeWeights(step.weights, Pieces::Starts[K], given), ...);
        }(std::index_sequence_for<Given...>{});
        return step;
    }
}

}  // namespace internal

/** \ingroup Marks
 * \returns \a piece, a piece of a ColoredNoise, with the output weights \a weights, one per state of the piece in
 * order, in place of its default output, its first state (decisions.md [colored-noise])
 *
 * Weights on more than one state of a piece put a zero in the output's spectrum: <tt>weighted(DampedOscillator<>{...},
 * 1.0, 0.3)</tt> reads the oscillator's value plus 0.3 times its rate.
 */
template <typename Piece, typename... Weights>
    requires(sizeof...(Weights) > 0 && (std::is_arithmetic_v<Weights> && ...))
[[nodiscard]] internal::WeightedPiece<Piece, std::common_type_t<Weights...>, sizeof...(Weights)>
weighted(Piece piece, Weights... weights)
{
    static_assert(
        internal::PieceParams<Piece, double>::IsKind,
        "weighted() takes a piece of a ColoredNoise: a RandomWalk<>, OuProcess<>, or DampedOscillator<> written with "
        "no "
        "path, an ouCascade() of them, or a linearTimeDerivative(A, L) of fixed size"
    );
    static_assert(
        sizeof...(Weights) == std::size_t(internal::PieceParams<Piece, double>::States),
        "weighted() gives one weight per state of its piece"
    );
    using Weight = std::common_type_t<Weights...>;
    return {std::move(piece), {Weight(weights)...}};
}

/** \ingroup Models
 * \brief Colored noise as one block of the state: the shaping filter whose states are the block that \a Path names,
 * a tag derived from ColoredNoiseStates, driven by white noise, whose output is the noise (decisions.md
 * [colored-noise]).
 *
 * A shaping filter is a linear system driven by white noise whose output has the spectrum wanted, its states
 * augmented into the filter's (\ref Gelb1974 "Gelb (1974)"). Independent pieces stack as Algorithm 12.9 of
 * \ref Sarkka2019 "Särkkä and Solin (2019)" stacks the models of a sum of covariance functions, (12.52): their
 * drifts, noises, and stationary covariances block-diagonal, coupled only by the output. The model is built with
 * braces from one piece of each kind that the block's ColoredNoiseStates lists, in order:
 *
 * \code
 * struct GyroError : ColoredNoiseStates<1, RandomWalk<>, OuProcess<>, DampedOscillator<>> {};
 *
 * ColoredNoise<GyroError> const gyroError{
 *     RandomWalk<>{q},
 *     OuProcess<>{TimeConstant{tau}, StationaryVariance{s}},
 *     weighted(DampedOscillator<>{NaturalFrequency{w0}, DampingRatio{zeta}, StationaryVariance{v}}, 1.0, 0.3)};
 * \endcode
 *
 * The pieces are independent, so their outputs add their spectra. Each moves as the model it is written as: the
 * block's step and noise are block-diagonal by piece, each piece's those of its model over each coordinate, exact over
 * any step, \f$ \Phi \otimes I \f$ and \f$ Q \otimes I \f$ over the block's coordinates. The model is affine in its
 * block, with \f$ \Phi \otimes I \f$ as its Jacobian.
 *
 * The output is the sum over the states of each one's weight times its value, a vector of
 * ColoredNoiseStates::Dimension coordinates: a piece's first state by default, and the weights that weighted() gives
 * otherwise. output() places its matrix on the block, for affine() beside the other blocks a linear measurement or
 * process model reads, and output(states) gives it for the block's vector, for a function that reads the block.
 * stationary() is the zero-mean %Gaussian over the block of the stationary covariance of every piece, where each has
 * one.
 *
 * \a Scalar_ is the type of the parameters, to which the pieces' parameters convert. The step computes in the scalar
 * of the step it is given, as OuProcess's does.
 */
template <typename Path, RealScalar Scalar_ = double>
class ColoredNoise
    : public ProcessFunction<
          typename internal::ColoredNoiseForm<internal::PathTag<Path>, Scalar_>::Step,
          internal::ReadsOne<Path>,
          internal::WritesOf<Path>,
          Affine<internal::PathTag<Path>>,
          internal::DiscreteNoise<typename internal::ColoredNoiseForm<internal::PathTag<Path>, Scalar_>::Noise>>
{
    /** The block's tag. */
    using Block = internal::PathTag<Path>;

    /** The kinds, pieces, step, and noise. */
    using Form = internal::ColoredNoiseForm<Block, Scalar_>;

    static_assert(Form::IsStates, "a ColoredNoise moves a block whose tag derives from ColoredNoiseStates");

    /** The model this is. */
    using Base = ProcessFunction<
        typename Form::Step,
        internal::ReadsOne<Path>,
        internal::WritesOf<Path>,
        Affine<Block>,
        internal::DiscreteNoise<typename Form::Noise>>;

public:

    /** the scalar type of the parameters */
    using Scalar = Scalar_;

    static constexpr int Dimension = Form::Dimension;             ///< the coordinates of each state and of the output
    static constexpr int StateCount = Form::Pieces::States;       ///< the states of the pieces together
    static constexpr bool Stationary = Form::Pieces::Stationary;  ///< whether every piece has a stationary covariance

    /** The weight of each state in the output. */
    using WeightVector = Eigen::Matrix<Scalar_, 1, StateCount>;

    /** The output's matrix over the block's coordinates. */
    using OutputMatrix = Eigen::Matrix<Scalar_, Dimension, Dimension * StateCount>;

    /** The pieces \a pieces, one of each kind that the block's ColoredNoiseStates lists, in order, each as it is or
     * weighted().
     */
    template <typename... Pieces>
        requires(!(std::is_same_v<Pieces, ColoredNoise> || ...) && !(std::is_same_v<Pieces, std::in_place_t> || ...))
    explicit ColoredNoise(Pieces const &... pieces)
        : ColoredNoise{
              std::in_place,
              internal::coloredNoiseStep<typename Form::Step, typename Form::KindList>(pieces...)
          }
    {}

private:

    /** The constructor from the step \a step, which holds the pieces and the weights. */
    ColoredNoise(std::in_place_t, typename Form::Step const & step)
        : Base{
              step,
              internal::ReadsOne<Path>{},
              internal::WritesOf<Path>{},
              Affine<Block>{},
              internal::DiscreteNoise<typename Form::Noise>{typename Form::Noise{step.pieces}}
          }
    {}

public:

    /** \returns the weight of each state in the output */
    [[nodiscard]] WeightVector const &
    weights() const
    {
        return this->function().weights;
    }

    /** \returns the output's matrix \f$ C \f$ over the block's coordinates, \f$ w^T \otimes I \f$ for the weights
     * \f$ w \f$
     */
    [[nodiscard]] OutputMatrix
    outputMatrix() const
    {
        OutputMatrix result = OutputMatrix::Zero();
        for (int j = 0; j < StateCount; ++j)
        {
            result.template middleCols<Dimension>(j * Dimension).diagonal().setConstant(weights()(j));
        }
        return result;
    }

    /** \returns the output's matrix placed on the block, <tt>on<Path>(outputMatrix())</tt>, for affine() beside the
     * other blocks that a linear measurement or process model reads
     */
    [[nodiscard]] internal::OnPath<OutputMatrix, Path>
    output() const
    {
        return on<Path>(outputMatrix());
    }

    /** \returns the output of \a states, a vector of the block, in its scalar: for a function that reads the block,
     * <tt>output(block<GyroError>(inSpace, x))</tt>
     */
    template <typename Derived>
    [[nodiscard]] Eigen::Matrix<typename Derived::Scalar, Dimension, 1>
    output(Eigen::MatrixBase<Derived> const & states) const
    {
        EMRYS_FILTER_ASSERT(
            states.size() == Dimension * StateCount && "the output of a ColoredNoise reads a vector of its block"
        );
        using T = typename Derived::Scalar;
        Eigen::Matrix<T, Dimension, 1> result = outputMatrix().template cast<T>() * states;
        return result;
    }

    /** \returns the zero-mean %Gaussian over the block of the stationary covariance of every piece, \f$ P \otimes I
     * \f$, where each piece has one: a RandomWalk<>, and a cascade whose bottom is a RandomWalk<> or a Constant<>, have
     * none, and a general piece's \f$ A \f$ must be stable
     */
    [[nodiscard]] GaussianParams<Block, Scalar_>
    stationary() const
    {
        if constexpr (!Stationary)
        {
            static_assert(
                internal::alwaysFalse<Block>,
                "stationary() needs every piece of a ColoredNoise to have a stationary covariance; a RandomWalk<>, and "
                "a "
                "cascade whose bottom is a RandomWalk<> or a Constant<>, have none"
            );
            return GaussianParams<Block, Scalar_>{Block{}};
        }
        else
        {
            using Covariance = Eigen::Matrix<Scalar_, Dimension * StateCount, Dimension * StateCount>;
            using Mean = Eigen::Matrix<Scalar_, Dimension * StateCount, 1>;
            auto const p = this->function().pieces.template stationary<Scalar_>();
            Covariance covariance = Covariance::Zero();
            for (int i = 0; i < StateCount; ++i)
            {
                for (int j = 0; j < StateCount; ++j)
                {
                    covariance.template block<Dimension, Dimension>(i * Dimension, j * Dimension)
                        .diagonal()
                        .setConstant(p(i, j));
                }
            }
            return GaussianParams<Block, Scalar_>{Block{}, Mean::Zero(), std::move(covariance)};
        }
    }
};

}  // namespace Emrys
