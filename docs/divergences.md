# Comparing two distributions

A divergence says how far apart two distributions are. Each function takes the two distributions in the order the quantity is written, $D(p \parallel q)$ as `f(p, q)`:

| Function | Quantity | Range | Symmetric |
|---|---|---|---|
| `kullbackLeibler()` | $\mathrm{KL}(p \parallel q) = E_p[\log p - \log q]$ | $[0, \infty]$ | no |
| `bhattacharyya()` | $D_B = -\log \int \sqrt{p q}$ | $[0, \infty]$ | yes |
| `hellinger()` | $H = \sqrt{1 - e^{-D_B}}$, a metric | $[0, 1]$ | yes |
| `jensenShannon()` | $\tfrac12 [\mathrm{KL}(p \parallel m) + \mathrm{KL}(q \parallel m)]$ | $[0, \log 2]$ | yes |
| `wasserstein()` | $W_2$, the cost of moving $p$ onto $q$, a metric | $[0, \infty)$ | yes |

In `jensenShannon()`, $m = \tfrac12 (p + q)$, the equal mixture of the two. Distances are returned as distances, not squared. Logarithms are natural, so the divergences are in nats.

`kullbackLeiblerCollapseBounds()` takes one distribution, a Gaussian mixture, a `HybridGaussian`, or a mixture of them, and brackets its `kullbackLeibler()` divergence from its moment-matched Gaussian in closed form: how much a report of its mean and covariance leaves out.

`runnallsMergeCost(p, i, j)` is the cost of [Runnalls (2007)](reference/bibliography.md#Runnalls2007) of merging components `i` and `j` of the Gaussian mixture `p` into their moment-matched merge: the two components' `kullbackLeibler()` divergences from the merge, weighted by their normalized weights. It is an upper bound on the divergence of `p` from the mixture with that merge made, and the amount by which the merge lowers the upper end of `kullbackLeiblerCollapseBounds()`. `upkeep::mergeToSize()` and `upkeep::mergeBelow()` merge by it ([upkeep.md](upkeep.md)).

## The pairs with a closed form

Closed forms exist between two Gaussian densities of one space (all but Jensen-Shannon, whose mixture has no closed-form entropy) and between two `Categorical` distributions (all but Wasserstein). The Gaussian densities are what `toDensity()` returns in any of the five forms, `Gaussian`, `SqrtGaussian`, `UdGaussian`, `InfoGaussian`, and `SqrtInfoGaussian`, in any pair, so a square-root filter's state is compared with a covariance-form reference as it is. They take densities because they read a triangular root of each covariance, the cached Cholesky factor, the stored root, or the inverse of the precision's root, and the log-determinants; a `GaussianMarginal` is parameters, so `copy()` it first.

Each result is clamped at zero, so rounding never gives a negative divergence; a distribution against itself gives exactly zero, except that `wasserstein()` gives about $10^{-8}$, the square root of a rounding residue in $W_2^2$. Between categoricals the Bhattacharyya coefficient is summed in log space, so one that underflows gives $+\infty$.

## Any other pair

Any other pair is estimated by passing a `MonteCarlo` method first, as `transform()` takes its method. A call without one for a pair that has no closed form fails to compile, with one error, a message that names the estimator. A `ParticleSet` has no density, so it is compared through its `toDensity()`, and the result is that kernel density's.

## On a manifold, and under a change of coordinates

On a manifold, the closed forms compare covariances that live in tangent spaces at different means, without transporting one to the other: the approximation that the tangent-space mean of a mixture makes. It is accurate while the means are close, as two headings on either side of the seam are.

The divergences are unchanged by any invertible map applied to both distributions, so a weighting of the coordinates means nothing to them. Wasserstein, which measures in the space's units, takes one: see `GroundMetric` and `expectedSquaredError()`.

## Sources

The quantities are [Kullback and Leibler (1951)](reference/bibliography.md#Kullback1951), [Bhattacharyya (1943)](reference/bibliography.md#Bhattacharyya1943), the [Hellinger distance](https://en.wikipedia.org/wiki/Hellinger_distance), the Jensen-Shannon divergence of [Lin (1991)](reference/bibliography.md#Lin1991), and the [Wasserstein metric](https://en.wikipedia.org/wiki/Wasserstein_metric); each function's comment gives the closed form it uses and where that comes from.
