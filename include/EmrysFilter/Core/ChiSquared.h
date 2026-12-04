#pragma once

/** \file
 * The chi-squared distribution's CDF and quantile, with no dependency outside Eigen, for the
 * gates and consistency checks of Consistency.h and the confidence regions of Gaussian.h. The
 * quantile is the inverse regularized incomplete gamma that Eigen lacks (roadmap, "Upstream to
 * Eigen"). Both run in the caller's scalar, so a \c float filter computes them in \c float and an
 * autodiff scalar carries its derivatives through them, with the log-gamma and erfc of Math.h.
 * Every degree of freedom takes a bounded number of steps, a large one by Temme's uniform
 * asymptotic expansion. Read Triangularization.h next.
 */

#include <cmath>
#include <concepts>
#include <cstddef>
#include <iterator>
#include <limits>
#include <type_traits>

#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Math.h>

namespace Emrys
{

namespace internal
{

/** The least shape \f$ a \f$ at which regularizedGammaP() takes Temme's expansion near
 * \f$ x = a \f$. Below it, the series and the continued fraction need some
 * \f$ \sqrt{2a \ln(1/\epsilon)} \f$ terms near \f$ x = a \f$, under 200 for any scalar up to
 * quadruple precision.
 */
inline constexpr int temmeShape = 100;

/** The most terms the series and the continued fraction of regularizedGammaP() take. They converge
 * well within it wherever they are used; it is only a backstop, so that no input loops without end.
 */
inline constexpr int incompleteGammaIterations = 2000;

/** The relative distance \f$ |x - a| / a \f$ within which regularizedGammaP() takes Temme's
 * expansion, where \f$ |\eta| \le 0.471 \f$; outside it the series and the continued fraction
 * converge in a few dozen terms whatever \f$ a \f$.
 */
inline constexpr long double temmeReach = 0.4L;

/** The coefficients of Temme's expansion, c_k(eta) of DLMF 8.12.7 for k < 10, as Taylor
 * coefficients in eta (8.12.11), each row cut where its terms fall below 1e-21 relative over
 * |eta| <= 0.471 at a >= temmeShape and padded with zeros. Generated, with those bounds checked,
 * by tools/temme_coefficients.py, which derives them exactly by 8.12.9 and 8.12.10 and checks
 * the first against the published values. Do not edit by hand.
 */
inline constexpr long double temmeCoefficients[10][23] = {
    {-3.333333333333333333333333e-1L,  8.333333333333333333333333e-2L,   -1.481481481481481481481481e-2L,
     1.157407407407407407407407e-3L,   3.527336860670194003527337e-4L,   -1.787551440329218106995885e-4L,
     3.919263178522437781697041e-5L,   -2.185448510679992161473643e-6L,  -1.854062210715159960701799e-6L,
     8.296711340953086005016242e-7L,   -1.766595273682607930436005e-7L,  6.707853543401498580369397e-9L,
     1.026180978424030804257396e-8L,   -4.382036018453353186552975e-9L,  9.147699582236790234182488e-10L,
     -2.551419399494624976687795e-11L, -5.830772132550425067464089e-11L, 2.436194802066741624369407e-11L,
     -5.027669280114175589090550e-12L, 1.100439203195613477083742e-13L,  3.371763262400985378827699e-13L,
     -1.392388722418162065919366e-13L, 2.853489380704744320396691e-14L},
    {-1.851851851851851851851852e-3L,
     -3.472222222222222222222222e-3L,
     2.645502645502645502645503e-3L,
     -9.902263374485596707818930e-4L,
     2.057613168724279835390947e-4L,
     -4.018775720164609053497942e-7L,
     -1.809855033448997783702859e-5L,
     7.649160916081110084637421e-6L,
     -1.612090089456344600377522e-6L,
     4.647127802807434342261350e-9L,
     1.378633446915720959311875e-7L,
     -5.752545603517704964021945e-8L,
     1.195162859977814732430765e-8L,
     -1.754324171974764762375476e-11L,
     -1.009154371060041262745775e-9L,
     4.162792991842582636233723e-10L,
     -8.563907026492980638074316e-11L,
     6.067215101604758615127018e-14L,
     7.162498964811485390079610e-12L,
     -2.933186643771437117406367e-12L,
     5.996696365683688723303745e-13L,
     0.0L,
     0.0L},
    {4.133597883597883597883598e-3L,
     -2.681327160493827160493827e-3L,
     7.716049382716049382716049e-4L,
     2.009387860082304526748971e-6L,
     -1.073665322636516052153912e-4L,
     5.292344882912012541642171e-5L,
     -1.276063518861872771337792e-5L,
     3.423578734096138074190200e-8L,
     1.372195730906293320559439e-6L,
     -6.298992138380055022906722e-7L,
     1.428061420606424179158460e-7L,
     -2.047709842199086601491959e-10L,
     -1.409252991086752105329302e-8L,
     6.228974084922022033563943e-9L,
     -1.367048839661711349927244e-9L,
     9.428356159014678195477112e-13L,
     1.287225240008931805954794e-10L,
     -5.564595613436332114654148e-11L,
     1.197593554636698100358982e-11L,
     0.0L,
     0.0L,
     0.0L,
     0.0L},
    {6.494341563786008230452675e-4L,
     2.294720936213991769547325e-4L,
     -4.691894943952557121281401e-4L,
     2.677206320628388529623098e-4L,
     -7.561801671883976410725382e-5L,
     -2.396505113867296651933140e-7L,
     1.108265411534730236147703e-5L,
     -5.674952826991596567499631e-6L,
     1.423090073243588391455189e-6L,
     -2.786108029152814224058022e-11L,
     -1.695840409193027728986417e-7L,
     8.099464905388082363352785e-8L,
     -1.911116848597365406067281e-8L,
     2.392862043980811796864135e-12L,
     2.062013181548879843699258e-9L,
     -9.460496661855132173754180e-10L,
     2.154104977577490783801303e-10L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L},
    {-8.618882909167116986047027e-4L,
     7.840392217200666274740349e-4L,
     -2.990724803031901797333896e-4L,
     -1.463845257884341817812325e-6L,
     6.641498215465122186658538e-5L,
     -3.968365047179434664431235e-5L,
     1.137572697067841909805520e-5L,
     2.507497226237532801652219e-10L,
     -1.695414953655830601471644e-6L,
     8.907507532205309688828984e-7L,
     -2.292934834000804870572164e-7L,
     2.956794137544049046965729e-11L,
     2.886582974270878362973413e-8L,
     -1.418973943780321938947743e-8L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L},
    {-3.367985533663581503087676e-4L,
     -6.972813758365857774293988e-5L,
     2.772753244959392078733643e-4L,
     -1.993257051618884770033604e-4L,
     6.797780477937207838816402e-5L,
     1.419062920643967014833927e-7L,
     -1.359404818976869327845839e-5L,
     8.018470256334201539719257e-6L,
     -2.291481176508095170380488e-6L,
     -3.252473551298453951662301e-10L,
     3.465284649108526495591955e-7L,
     -1.844718719117134327653224e-7L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L},
    {5.313079364639922231657485e-4L,
     -5.921664373536938828648362e-4L,
     2.708782096718044827712792e-4L,
     7.902353232660327872120329e-7L,
     -8.153969367561968750928901e-5L,
     5.611682753106249650037756e-5L,
     -1.832911658284337556732597e-5L,
     -3.079613450603304782564142e-9L,
     3.465155368803609086737285e-6L,
     -2.029132739605860372695273e-6L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L},
    {3.443676068923776712542796e-4L,
     5.171790908260592193370578e-5L,
     -3.349316108114223631166351e-4L,
     2.812695154763237022737221e-4L,
     -1.097658224468473102353968e-4L,
     -1.274100909548448537945800e-7L,
     2.774445151156364415707151e-5L,
     -1.826348880571133266143244e-5L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L},
    {-6.526239185953094189220349e-4L,
     8.394987206720872799933575e-4L,
     -4.382970985417210050610880e-4L,
     -6.969091458420551971369111e-7L,
     1.664484664206754783738457e-4L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L},
    {-5.967612901927462501243901e-4L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L,
     0.0L},
};

/** \returns \f$ \psi(t) = (t - \log(1 + t)) / t^2 \f$ for \f$ |t| \le 0.4 \f$, by its series
 * \f$ \sum_k (-1)^k t^k / (k + 2) \f$, which keeps the precision that the difference would lose
 * near zero and a finite derivative at zero.
 */
template <typename Scalar>
[[nodiscard]] Scalar
logOnePlusRemainder(Scalar const & t)
{
    Scalar const epsilon = Scalar(Eigen::NumTraits<Scalar>::epsilon());
    Scalar sum = Scalar(0.5);
    Scalar power = Scalar(1);
    for (int k = 1; k < incompleteGammaIterations; ++k)
    {
        power = Scalar(-power * t);
        Scalar const term = Scalar(power / scalarFromCount<Scalar>(k + 2));
        sum += term;
        if (!(Eigen::numext::abs(term) > epsilon * Eigen::numext::abs(sum)))
        {
            break;
        }
    }
    return sum;
}

/** \returns \f$ \log \Gamma(a) - (a - \tfrac12) \log a + a - \tfrac12 \log 2\pi \f$ for
 * \f$ a \ge 10 \f$, the error of Stirling's formula, by its series
 * \f$ \sum_j B_{2j} / (2j (2j - 1) a^{2j - 1}) \f$, whose terms fall below \f$ 10^{-20} \f$ of
 * the first by the tenth at \f$ a = 10 \f$.
 */
template <typename Scalar>
[[nodiscard]] Scalar
stirlingError(Scalar const & a)
{
    using Literal = typename Eigen::NumTraits<Scalar>::Literal;
    // B_2j / (2j (2j - 1)), j = 1, ..., 10.
    constexpr long double coefficients[] = {
        1.0L / 12,
        -1.0L / 360,
        1.0L / 1260,
        -1.0L / 1680,
        1.0L / 1188,
        -691.0L / 360360,
        1.0L / 156,
        -3617.0L / 122400,
        43867.0L / 244188,
        -174611.0L / 125400,
    };
    Scalar const epsilon = Scalar(Eigen::NumTraits<Scalar>::epsilon());
    Scalar const inverseSquare = Scalar(Scalar(1) / Scalar(a * a));
    Scalar power = Scalar(Scalar(1) / a);
    Scalar sum = Scalar(0);
    for (long double const c : coefficients)
    {
        Scalar const term = Scalar(Scalar(Literal(c)) * power);
        sum += term;
        if (!(Eigen::numext::abs(term) > epsilon * Eigen::numext::abs(sum)))
        {
            break;
        }
        power = Scalar(power * inverseSquare);
    }
    return sum;
}

/** \returns \f$ \phi = \lambda - 1 - \log \lambda \f$ with \f$ \lambda = x / a \f$, which is
 * \f$ \tfrac12 \eta^2 \f$ of Temme's expansion, without the cancellation of the difference near
 * \f$ \lambda = 1 \f$.
 */
template <typename Scalar>
[[nodiscard]] Scalar
gammaDeviation(Scalar const & a, Scalar const & x)
{
    using Literal = typename Eigen::NumTraits<Scalar>::Literal;
    Scalar const t = Scalar(Scalar(x - a) / a);
    if (Eigen::numext::abs(t) <= Scalar(Literal(temmeReach)))
    {
        return Scalar(t * t * logOnePlusRemainder(t));
    }
    Scalar const lambda = Scalar(x / a);
    return Scalar(Scalar(lambda - Scalar(1)) - Eigen::numext::log(lambda));
}

/** \returns \f$ \log(x^a e^{-x} / \Gamma(a)) \f$, the prefactor of both expansions of
 * regularizedGammaP() and, over \f$ x \f$, the gamma density.
 *
 * For \f$ a \ge 10 \f$ it is \f$ -a \phi + \tfrac12 \log(a / 2\pi) \f$ less stirlingError(), with
 * \f$ \phi \f$ from gammaDeviation(): the terms \f$ -x + a \log x - \log \Gamma(a) \f$ each grow as
 * \f$ a \log a \f$ while their sum stays near \f$ \tfrac12 \log a \f$ where \f$ x \f$ is near
 * \f$ a \f$, so summed directly they lose \f$ a \log a \f$ epsilons, all of a \c double's by
 * \f$ a = 10^{16} \f$.
 */
template <typename Scalar>
[[nodiscard]] Scalar
logGammaPrefactor(Scalar const & a, Scalar const & x)
{
    if (a >= Scalar(10))
    {
        Scalar const halfLog = Scalar(Eigen::numext::log(Scalar(a / Scalar(2) / pi<Scalar>())) / Scalar(2));
        return Scalar(Scalar(-a * gammaDeviation(a, x)) + halfLog) - stirlingError(a);
    }
    return Scalar(Scalar(-x + Scalar(a * Eigen::numext::log(x))) - logGamma<Scalar>(a));
}

/** \returns \f$ P(a, x) \f$ by Temme's uniform asymptotic expansion, for
 * \f$ a \ge \f$ temmeShape and \f$ |x - a| \le \f$ temmeReach \f$ a \f$:
 * \f$ P = \tfrac12 \operatorname{erfc}(-\eta \sqrt{a/2}) - S(a, \eta) \f$ with
 * \f$ S \sim e^{-a\eta^2/2} (2\pi a)^{-1/2} \sum_k c_k(\eta) a^{-k} \f$, ten orders of \f$ c_k \f$ as
 * Taylor series in \f$ \eta \f$ (temmeCoefficients), whose truncation is below \f$ 10^{-21} \f$
 * relative there: the expansion of \ref Temme1979 "Temme (1979)", as given in
 * [DLMF §8.12](https://dlmf.nist.gov/8.12), equations 8.12.3, 8.12.7, and 8.12.9 to 8.12.11.
 * \f$ \eta \f$ is \f$ t \sqrt{2 \psi(t)} \f$ with \f$ t = (x - a) / a \f$ and \f$ \psi \f$ from
 * logOnePlusRemainder(), which has the sign of \f$ x - a \f$ and a finite derivative at
 * \f$ x = a \f$, where \f$ \sqrt{2 \phi} \f$ has none.
 */
template <typename Scalar>
[[nodiscard]] Scalar
temmeGammaP(Scalar const & a, Scalar const & x)
{
    using Literal = typename Eigen::NumTraits<Scalar>::Literal;
    Scalar const t = Scalar(Scalar(x - a) / a);
    Scalar const psi = logOnePlusRemainder(t);
    Scalar const eta = Scalar(t * Eigen::numext::sqrt(Scalar(Scalar(2) * psi)));
    Scalar const exponent = Scalar(a * t * t * psi);  // a eta^2 / 2
    Scalar const inverseA = Scalar(Scalar(1) / a);
    Scalar sum = Scalar(0);
    for (int k = int(std::size(temmeCoefficients)) - 1; k >= 0; --k)
    {
        Scalar ck = Scalar(0);
        for (int n = int(std::size(temmeCoefficients[k])) - 1; n >= 0; --n)
        {
            ck = Scalar(Scalar(ck * eta) + Scalar(Literal(temmeCoefficients[k][n])));
        }
        sum = Scalar(Scalar(sum * inverseA) + ck);
    }
    Scalar const twoPiA = Scalar(Scalar(2) * pi<Scalar>() * a);
    Scalar const s = Scalar(Eigen::numext::exp(Scalar(-exponent)) / Eigen::numext::sqrt(twoPiA) * sum);
    Scalar const half = Scalar(erfcOf<Scalar>(Scalar(-eta * Eigen::numext::sqrt(Scalar(a / Scalar(2))))) / Scalar(2));
    Scalar const p = Scalar(half - s);
    return p < Scalar(0) ? Scalar(0) : (p < Scalar(1) ? p : Scalar(1));
}

/** The regularized lower incomplete gamma function \f$ P(a, x) \f$: by Temme's uniform
 * asymptotic expansion (temmeGammaP()) for a large \f$ a \f$ and \f$ x \f$ near it, and otherwise
 * by its series below \f$ x = a + 1 \f$ and a continued fraction for \f$ Q = 1 - P \f$ above.
 *
 * The series and the continued fraction, and the switch between them at \f$ x = a + 1 \f$,
 * follow \ref Press2007 "Press et al. (2007)" (the series and fraction as given in
 * [Incomplete gamma function](https://en.wikipedia.org/wiki/Incomplete_gamma_function#Evaluation_formulae);
 * no free source read gives the switch); the continued fraction is evaluated by
 * the modified Lentz method (\ref Lentz1976 "Lentz (1976)",
 * \ref Thompson1986 "Thompson and Barnett (1986)", as given in
 * [Lentz's algorithm](https://en.wikipedia.org/wiki/Lentz%27s_algorithm#Thompson_and_Barnett_modification)).
 * Both stop at the epsilon of \a Scalar, where Press et al. fix it for \c double, and take their
 * prefactor from logGammaPrefactor(). Near \f$ x = a \f$ both need some \f$ \sqrt{a} \f$ terms,
 * which is why a large \f$ a \f$ goes to Temme's expansion instead; every path takes a bounded
 * number of steps, whatever the input [value-preconditions]. Temme's expansion is accurate to
 * about \f$ 10^{-21} \f$ relative, so a scalar more precise than an 80-bit <tt>long double</tt>
 * gets that precision there rather than its own. See the
 * [incomplete gamma function](https://en.wikipedia.org/wiki/Incomplete_gamma_function).
 *
 * It is 0 at \f$ x \le 0 \f$ and for an infinite \f$ a \f$ with a finite \f$ x \f$, 1 at an infinite
 * \f$ x \f$, and NaN where \f$ x \f$ is NaN or \f$ a \f$ is NaN or not positive.
 */
template <typename Scalar>
[[nodiscard]] Scalar
regularizedGammaP(std::type_identity_t<Scalar> const & a, std::type_identity_t<Scalar> const & x)
{
    using Literal = typename Eigen::NumTraits<Scalar>::Literal;
    Scalar const infinity = Scalar(Eigen::NumTraits<Scalar>::infinity());
    if (!(a > Scalar(0)) || isNaN(x))
    {
        return Scalar(Eigen::NumTraits<Scalar>::quiet_NaN());
    }
    if (x <= Scalar(0))
    {
        return Scalar(0);
    }
    // Both expansions take the logarithm of x, which an infinite x makes NaN.
    if (!(x < infinity))
    {
        return Scalar(1);
    }
    if (!(a < infinity))
    {
        return Scalar(0);
    }
    if (a >= Scalar(temmeShape) && Eigen::numext::abs(Scalar(x - a)) <= Scalar(Literal(temmeReach)) * a)
    {
        return temmeGammaP<Scalar>(a, x);
    }
    Scalar const epsilon = Scalar(Eigen::NumTraits<Scalar>::epsilon());
    Scalar const logPrefactor = logGammaPrefactor<Scalar>(a, x);
    if (x < a + Scalar(1))
    {
        Scalar term = Scalar(1) / a;
        Scalar sum = term;
        for (int n = 1; n < incompleteGammaIterations && Eigen::numext::abs(term) > Eigen::numext::abs(sum) * epsilon;
             ++n)
        {
            term *= x / (a + Scalar(n));
            sum += term;
        }
        Scalar const p = sum * Eigen::numext::exp(logPrefactor);
        return p < Scalar(1) ? p : Scalar(1);
    }
    // Modified Lentz's method, with c starting at 1 / tiny for the fraction's leading zero. Lentz's
    // guards against a vanishing d or c are left out because neither can vanish here. Each follows
    // r_n = b_n + a_n / r_{n-1} with b_n = x - a + 2n + 1 and a_n = -n (n - a), from r_0 = b_0 for
    // 1 / d and r_0 = 1 / tiny for c, and r_n >= x - a + n + 1 for every n >= 1. Where a_n >= 0,
    // r_n >= b_n. Where a_n < 0, a_n / r_{n-1} >= -n: for n = 1, |a_1| = 1 - a < 1 and r_0 >= 1;
    // past it, a_n / r_{n-1} >= -n (n - a) / (x - a + n) >= -n since x >= 0. With x >= a + 1,
    // every r_n is at least 3. The start of c is computed in the literal type: in an autodiff scalar
    // the derivative of 1 / tiny divides by tiny squared, which underflows, and is NaN.
    Literal const tiny = (std::numeric_limits<Literal>::min)() / Literal(Eigen::NumTraits<Scalar>::epsilon());
    Scalar b = x + Scalar(1) - a;
    Scalar c = Scalar(Literal(1) / tiny);
    Scalar d = Scalar(1) / b;
    Scalar h = d;
    for (int i = 1; i < incompleteGammaIterations; ++i)
    {
        Scalar const an = -Scalar(i) * (Scalar(i) - a);
        b += Scalar(2);
        d = Scalar(1) / (an * d + b);
        c = b + an / c;
        Scalar const delta = d * c;
        h *= delta;
        if (Eigen::numext::abs(Scalar(delta - Scalar(1))) <= epsilon)
        {
            break;
        }
    }
    Scalar const p = Scalar(1) - Eigen::numext::exp(logPrefactor) * h;
    return Scalar(0) < p ? p : Scalar(0);
}

}  // namespace internal

/** \ingroup Core
 * \returns the chi-squared cumulative distribution function with \a dof degrees of freedom at
 * \a x, \f$ P(\tfrac{k}{2}, \tfrac{x}{2}) \f$
 *
 * The [chi-squared distribution](https://en.wikipedia.org/wiki/Chi-squared_distribution) is
 * that of a sum of \a dof squared standard normals, which is what a normalized innovation
 * squared is for a consistent filter (\ref BarShalom2001 "Bar-Shalom, Li, and Kirubarajan
 * (2001)"; \ref Chen2023 "Chen et al. (2023)", §III-A).
 *
 * \a Scalar is not deduced, as for logGamma(): a call names it, as in
 * <tt>chiSquaredCdf<Scalar>(squaredDistance, k)</tt>, and computes in it throughout. In an autodiff scalar
 * the derivative in \a x is the chi-squared density, to the precision of the series or the
 * continued fraction. It is 0 at zero and below, 1 at infinity, and NaN at NaN. Where asserts are
 * off, degrees of freedom that are not positive give NaN, and infinite ones 0 below infinity.
 *
 * With two degrees of freedom, as a two-dimensional innovation has, the distribution is the
 * exponential with mean 2, and a floating-point \a Scalar takes its closed form,
 * \f$ 1 - e^{-x/2} \f$, computed as <tt>-expm1(-x / 2)</tt>.
 */
template <typename Scalar>
[[nodiscard]] Scalar
chiSquaredCdf(std::type_identity_t<Scalar> const & x, std::type_identity_t<Scalar> const & dof)
{
    EMRYS_FILTER_ASSERT(dof > Scalar(0) && "the degrees of freedom must be positive");
    if constexpr (std::floating_point<Scalar>)
    {
        // Zero and below, and NaN, take the general path's edges.
        if (dof == Scalar(2) && x > Scalar(0))
        {
            return -std::expm1(-x / Scalar(2));
        }
    }
    return internal::regularizedGammaP<Scalar>(dof / Scalar(2), x / Scalar(2));
}

/** \ingroup Core
 * \returns the \a probability quantile of the chi-squared distribution with \a dof degrees of
 * freedom: the NIS that a consistent filter's innovations stay under with that probability.
 *
 * Solved by safeguarded Newton iteration on chiSquaredCdf(), to within four epsilons of
 * \a Scalar: the root is bracketed by doubling, each Newton step uses the chi-squared density as
 * the derivative, and a step that leaves the bracket, or shrinks less than half as fast as the
 * step before last, is replaced by bisection (\ref Press2007 "Press et al. (2007)", rtsafe).
 * A quantile far below one, as a small probability with a degree of freedom or less gives, is
 * bracketed from below by squaring a ratio and bisected geometrically, so that it takes as few
 * steps as one near one; a quantile below the smallest normal \a Scalar comes out at most that.
 * \a Scalar is not deduced, as for chiSquaredCdf().
 *
 * With two degrees of freedom a floating-point \a Scalar takes the closed form,
 * <tt>-2 log1p(-probability)</tt>, a logarithm in place of the iteration.
 *
 * A probability outside (0, 1) is a programmer error. Where asserts are off it still returns,
 * as the limits do: zero for a probability of zero or less, infinity for one or more, and NaN for
 * a NaN probability or degrees of freedom that are not positive. Infinite degrees of freedom, and
 * a quantile past the largest finite \a Scalar, give infinity.
 */
template <typename Scalar>
[[nodiscard]] Scalar
chiSquaredQuantile(std::type_identity_t<Scalar> const & probability, std::type_identity_t<Scalar> const & dof)
{
    EMRYS_FILTER_ASSERT(probability > Scalar(0) && probability < Scalar(1) && "the probability must be in (0, 1)");
    EMRYS_FILTER_ASSERT(dof > Scalar(0) && "the degrees of freedom must be positive");
    if (!(dof > Scalar(0)) || isNaN(probability))
    {
        return Eigen::NumTraits<Scalar>::quiet_NaN();
    }
    if (probability <= Scalar(0))
    {
        return Scalar(0);
    }
    Scalar const infinity = Scalar(Eigen::NumTraits<Scalar>::infinity());
    if (probability >= Scalar(1) || !(dof < infinity))
    {
        return infinity;
    }
    if constexpr (std::floating_point<Scalar>)
    {
        if (dof == Scalar(2))
        {
            return Scalar(-2) * std::log1p(-probability);
        }
    }
    Scalar const epsilon = Scalar(Eigen::NumTraits<Scalar>::epsilon());
    Scalar const largest = Scalar(Eigen::NumTraits<Scalar>::highest());
    Scalar const a = dof / Scalar(2);
    Scalar lower = Scalar(0);
    Scalar upper = dof < Scalar(1) ? Scalar(1) : dof;
    // The bracket doubles up to the largest finite scalar, which bounds the loop.
    while (chiSquaredCdf<Scalar>(upper, dof) < probability)
    {
        // A quantile past the largest scalar, as for degrees of freedom near it, or a probability
        // that rounds to one below the cdf's last representable step, has no finite bracket.
        if (!(upper < largest))
        {
            return infinity;
        }
        lower = upper;
        upper = upper < largest / Scalar(2) ? Scalar(upper * Scalar(2)) : largest;
    }
    // A small probability with few degrees of freedom puts the quantile many orders of magnitude
    // below one, so the bracket closes from below by a ratio squared at each step, and bisects
    // geometrically while its ends differ by more than a factor of two.
    if (lower == Scalar(0))
    {
        Scalar ratio = Scalar(0.5);
        Scalar next = upper * ratio;
        while (Scalar(0) < next && !(chiSquaredCdf<Scalar>(next, dof) < probability))
        {
            upper = next;
            ratio *= ratio;
            next = upper * ratio;
        }
        lower = next;
    }
    auto const middle = [&] {
        return Scalar(2) * lower < upper && Scalar(0) < lower
                 ? Scalar(Eigen::numext::sqrt(lower) * Eigen::numext::sqrt(upper))
                 : Scalar(lower + (upper - lower) / Scalar(2));
    };
    Scalar x = middle();
    Scalar step = upper - lower;
    Scalar stepBefore = step;
    for (int i = 0; i < 200; ++i)
    {
        Scalar const error = chiSquaredCdf<Scalar>(x, dof) - probability;
        if (error < Scalar(0))
        {
            lower = x;
        }
        else
        {
            upper = x;
        }
        // The density, d/dx P(a, x / 2), is the prefactor of P(a, x / 2) over x.
        Scalar const exponent =
            Scalar(internal::logGammaPrefactor<Scalar>(a, Scalar(x / Scalar(2))) - Eigen::numext::log(x));
        Scalar const density = Eigen::numext::exp(exponent);
        // Newton's step, unless it leaves the bracket or is more than half the step before last,
        // as it is far down a tail, where it shrinks the bracket less than bisection would.
        Scalar next = x - error / density;
        if (!(next > lower && next < upper)
            || Eigen::numext::abs(Scalar(Scalar(2) * error)) > Eigen::numext::abs(Scalar(stepBefore * density)))
        {
            next = middle();
        }
        stepBefore = step;
        step = next - x;
        bool const converged = Eigen::numext::abs(step) <= Scalar(4) * epsilon * x;
        x = next;
        if (converged)
        {
            break;
        }
    }
    return x;
}

}  // namespace Emrys
