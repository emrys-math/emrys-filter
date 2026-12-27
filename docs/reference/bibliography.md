# Bibliography {#bibliography}

The sources the library implements. Each entry has an anchor named by first author and year, and a comment cites it as `\ref Runnalls2007 "Runnalls (2007)"`. The library has nothing of its own to cite: every algorithm is one published here, and the comment that cites an entry says what the code takes from it, such as the equation numbers or the section, and where it departs.

An algorithm has two citations, often the same entry. The source that introduced it gets the credit. The source the code was implemented from is one that was read, in full, and every equation, section, or algorithm number in a comment is taken from that source. When the original was not read, the comment cites it for credit and names the source that was: `\ref Rauch1965 "Rauch, Tung, and Striebel (1965)", as given in \ref Sarkka2013 "Särkkä (2013)", §8.2`. The source read may be a free description, such as a Wikipedia section, linked inline. The entry for a source not read says so in a final sentence, **Not read.**, and names the sources that describe its method; when the original is read, check the code against it and delete the sentence. Add an entry when a comment first cites it. Foundational concepts link to Wikipedia inline, not through this page.

A source is cited so that anyone can read it, and at the lowest cost. The source the code is implemented from is a free one wherever a free source describes the algorithm: one that reproduces or describes the original and cites it, or, failing that, one that describes it without citing it; then every number in a comment can be checked by any reader, and a paywalled original is cited for credit alone. When no free source describes an algorithm, the entry says so. Of the sources that are not free, a paper, or a chapter sold on its own at the price of a paper, is cited before a whole book; a book is the source read only when it covers many of the library's algorithms, as \ref Sarkka2013 "Särkkä (2013)" does, free. A source read is in electronic form, free or for sale; a source in print alone is cited only for credit.

Each entry gives its DOI as a link, `[doi:10.1109/78.978374](https://doi.org/10.1109/78.978374)`, with a parenthesis in the DOI percent-encoded in the link, or says `No DOI.` when the source has none, as a thesis or many conference papers. An arXiv paper's DOI is arXiv's, `10.48550/arXiv.<id>`. A DOI that names a later edition than the one cited says so. Each entry links a free copy after `Free:`, or says `No free copy found.`; a copy posted by the author, the publisher, or a repository (arXiv, HAL, a university's) comes before a course page, which can move or be taken down, and a copy that is gone is linked as the Internet Archive kept it. `python tools/check_bibliography.py` checks the order, the DOI, and the free copy of every entry; with `--lookup` it finds an entry's DOI on Crossref and its free copies on OpenAlex, with `--links` it checks that every link answers, and with `--queue` it lists the entries with no free copy, most cited first.

Entries are in alphabetical order by first author.

\anchor Ahmed2024
N. Ahmed, L. Burks, K. Cabral, and A. B. Rose. Exact consistency tests for %Gaussian mixture filters using normalized deviation squared statistics. In *American Control Conference (ACC)*, pages 454–461, 2024. [doi:10.23919/ACC60939.2024.10644439](https://doi.org/10.23919/ACC60939.2024.10644439). The chi-squared test of a NEES or NIS formed from a mixture's mean and covariance is invalid (§II-B), and the statistic's distribution is a mixture of generalized chi-squared distributions, eq. (37). Free: [arXiv](https://arxiv.org/abs/2312.17420).

\anchor Alspach1972
D. L. Alspach and H. W. Sorenson. Nonlinear Bayesian estimation using %Gaussian sum approximations. *IEEE Transactions on Automatic Control*, 17(4):439–448, 1972. [doi:10.1109/tac.1972.1100034](https://doi.org/10.1109/tac.1972.1100034). The %Gaussian sum filter of §III: each component takes the extended Kalman filter's update and is reweighted by the likelihood of the measurement it predicts, eq. (3.3), and is propagated with its weight unchanged, eq. (3.4). MixtureFilter does both under any method, the extended Kalman filter's linearization among them. The paper's process noise as a %Gaussian sum, eqs. (3.5) to (3.7), is a switching model in the library, not a filter's propagation, and the merging and pruning it does at each stage are left to the caller (\ref Upkeep). No free copy found.

\anchor Arasaratnam2010
I. Arasaratnam, S. Haykin, and T. R. Hurd. Cubature Kalman filtering for continuous-discrete systems: theory and simulations. *IEEE Transactions on Signal Processing*, 58(10):4977–4993, 2010. [doi:10.1109/tsp.2010.2056923](https://doi.org/10.1109/tsp.2010.2056923). §IV-A states the third-degree spherical-radial cubature rule of the cubature Kalman filter (Arasaratnam and Haykin, *IEEE Transactions on Automatic Control*, 54(6):1254–1269, 2009). Free: [PDF, author's copy](https://ms.mcmaster.ca/tom/ArasHayKHurd2010.pdf).

\anchor Arthur2007
D. Arthur and S. Vassilvitskii. k-means++: the advantages of careful seeding. In *Proceedings of the Eighteenth Annual ACM-SIAM Symposium on Discrete Algorithms (SODA)*, pages 1027–1035, 2007. No DOI. Free: [PDF](https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf).

\anchor Arulampalam2002
M. S. Arulampalam, S. Maskell, N. Gordon, and T. Clapp. A tutorial on particle filters for online nonlinear/non-%Gaussian Bayesian tracking. *IEEE Transactions on Signal Processing*, 50(2):174–188, 2002. [doi:10.1109/78.978374](https://doi.org/10.1109/78.978374). Free: [PDF, course copy](https://www.csd.uoc.gr/~hy475/resources/particleFilterTutorial.pdf).

\anchor Athans1968
M. Athans, R. Wishner, and A. Bertolini. Suboptimal state estimation for continuous-time nonlinear systems from discrete noisy measurements. *IEEE Transactions on Automatic Control*, 13(5):504–514, 1968. [doi:10.1109/tac.1968.1098986](https://doi.org/10.1109/tac.1968.1098986). The second-order extended Kalman filter, methods::SecondOrder. **Not read.** As given in \ref Sarkka2013 "Särkkä (2013)", §5.2, Algorithm 5.6, from the quadratic approximation of Algorithm 5.3. No free copy found.

\anchor Athans1977
M. Athans, D. Castañon, K.-P. Dunn, C. S. Greene, W. H. Lee, N. R. Sandell, Jr., and A. S. Willsky. The stochastic control of the F-8C aircraft using a multiple model adaptive control (MMAC) method—Part I: Equilibrium flight. *IEEE Transactions on Automatic Control*, 22(5):768–780, 1977. [doi:10.1109/tac.1977.1101599](https://doi.org/10.1109/tac.1977.1101599). Free: [PDF, scan](https://willsky.lids.mit.edu/publ_pdfs/19_pub_IEEE.pdf).

\anchor Aughenbaugh2010
J. M. Aughenbaugh and B. R. La Cour. Measurement-guided likelihood sampling for grid-based Bayesian tracking. *Journal of Advances in Information Fusion*, 5(2):108–126, 2010. No DOI. §2.4, eq. (2), updates a grid cell's probability by the likelihood integrated over the cell, the density uniform within it, rather than evaluated at its center; the library evaluates at the center [rb-point-mass], and the integral is undecided (#211). Free: [PDF](https://confcats_isif.s3.amazonaws.com/web-files/journals/entries/309_1_art_10_4941.pdf).

\anchor Barber2006
D. Barber. Expectation correction for smoothed inference in switching linear dynamical systems. *Journal of Machine Learning Research*, 7:2515–2540, 2006. No DOI. Section 2.2 is the backward pass; (12) and (13) give the smoothed switch given the next one, and the mean approximation evaluates the average in (12) at the mean of the smoothed %Gaussian. Free: [JMLR](https://jmlr.org/papers/v7/barber06a.html).

\anchor Barfoot2017
T. D. Barfoot. *State Estimation for Robotics*. Cambridge University Press, 2017. [doi:10.1017/9781316671528](https://doi.org/10.1017/9781316671528). **Not read.** The closed form of the matrix \f$ Q \f$ in the left Jacobian of \f$ SE(3) \f$, which PoseGroup's right Jacobian takes under a UnitQuaternion; the tests check it against a quadrature. Free: [the author's copy](https://asrl.utias.utoronto.ca/~tdb/bib/barfoot_ser17.pdf).

\anchor Barfoot2021
T. D. Barfoot, J. R. Forbes, and G. M. T. D'Eleuterio. Vectorial parameterizations of pose. *Robotica*, 2021. [doi:10.1017/S0263574721001715](https://doi.org/10.1017/S0263574721001715). The charts of a rotation by a generating function (eqs. 16, 19, and 22), the higher-order Cayley transforms of eq. 44, and their extension to a pose (eqs. 34 and 39), which UnitQuaternion and PoseGroup step by in Emrys::charts. Free: [arXiv](https://arxiv.org/abs/2103.07309).

\anchor Barrau2017
A. Barrau and S. Bonnabel. The invariant extended Kalman filter as a stable observer. *IEEE Transactions on Automatic Control*, 62(4):1797–1812, 2017. [doi:10.1109/TAC.2016.2594085](https://doi.org/10.1109/TAC.2016.2594085). The left- and right-invariant extended Kalman filters and the group-affine dynamics on which their error's Jacobian does not depend on the estimate. Free: [arXiv](https://arxiv.org/abs/1410.1465). **Not read.** \ref Brossard2020 "Brossard, Barrau, and Bonnabel (2020)" and \ref Sola2018 "Solà, Deray, and Atchuthan (2018)" describe the two error definitions and the groups; the filters' updates as implemented are in `Spaces/Reset.h` and `Models/GroupModels.h`.

\anchor BarShalom1975
Y. Bar-Shalom and E. Tse. Tracking in a cluttered environment with probabilistic data association. *Automatica*, 11(5):451–460, 1975. [doi:10.1016/0005-1098(75)90021-7](https://doi.org/10.1016/0005-1098%2875%2990021-7). No free copy found.

\anchor BarShalom2001
Y. Bar-Shalom, X. R. Li, and T. Kirubarajan. *Estimation with Applications to Tracking and Navigation: Theory, Algorithms and Software*. Wiley, 2001. [doi:10.1002/0471221279](https://doi.org/10.1002/0471221279). **Not read.** The comments that cite it take their numbers from \ref Chen2023 "Chen et al. (2023)" (NIS and NEES), \ref Seago2010 "Seago and Vallado (2010)" (the whiteness test), \ref Hashimzade2024 "Hashimzade et al. (2024)" (IMM), \ref BarShalom1975 "Bar-Shalom and Tse (1975)" (gating), and [Discretization](https://en.wikipedia.org/wiki/Discretization#Discretization_of_linear_state_space_models). No free copy found.

\anchor Bauchau2003
O. A. Bauchau and L. Trainelli. The vectorial parameterization of rotation. *Nonlinear Dynamics*, 32(1):71–92, 2003. [doi:10.1023/A:1024265401576](https://doi.org/10.1023/A:1024265401576). The class of vectorial parameterizations of rotation and the higher-order Cayley transforms, charts::Cayley. **Not read.** As given in \ref Barfoot2021 "Barfoot, Forbes, and D'Eleuterio (2021)", §3. No free copy found.

\anchor Bell1993
B. M. Bell and F. W. Cathey. The iterated Kalman filter update as a Gauss-Newton method. *IEEE Transactions on Automatic Control*, 38(2):294–297, 1993. [doi:10.1109/9.250476](https://doi.org/10.1109/9.250476). **Not read.** Described in J. Huai and X. Gao, A quick guide for the iterated extended Kalman filter on manifolds, [arXiv:2307.09237](https://arxiv.org/abs/2307.09237), §II and Algorithm 1. No free copy found.

\anchor Bell1994
B. M. Bell. The iterated Kalman smoother as a Gauss-Newton method. *SIAM Journal on Optimization*, 4(3):626–636, 1994. [doi:10.1137/0804035](https://doi.org/10.1137/0804035). The iterated extended Kalman smoother, which smoothIterated() is under Linearized: each forward pass linearized at the last smoothed means. **Not read.** Its update is that of \ref Bell1993 "Bell and Cathey (1993)", applied to the whole trajectory. No free copy found.

\anchor Bergman1999
N. Bergman. *Recursive Bayesian Estimation: Navigation and Tracking Applications*. PhD thesis, Linköping University, Linköping Studies in Science and Technology, Dissertation No. 579, 1999. No DOI. Free: [PDF](https://rt.isy.liu.se/research/reports/Ph.D.Thesis/PhD579.pdf). §4.4, Theorem 4.6, is the posterior Cramér-Rao bound's propagation for linear state evolution with a singular process noise, \f$ P_{t+1} = F_t P_t F_t^T + G_t Q_t G_t^T \f$ with \f$ P_t \f$ the filtered bound; `PosteriorCramerRaoBound` takes it as \f$ J \leftarrow (F J^{-1} F^T + Q)^{-1} \f$, and for a nonlinear model with affine noiseless blocks on the state joined with the nonlinear blocks' next values, its update adding the measurement's information as in \ref Tichavsky1998 "Tichavský et al. (1998)".

\anchor Bhattacharyya1943
A. Bhattacharyya. On a measure of divergence between two statistical populations defined by their probability distributions. *Bulletin of the Calcutta Mathematical Society*, 35:99–109, 1943. No DOI. Free: [scan](https://archive.org/details/dli.calcutta.11603/page/98/mode/2up).

\anchor Bierman1977
G. J. Bierman. *Factorization Methods for Discrete Sequential Estimation*. Academic Press, 1977 (Mathematics in Science and Engineering, volume 128; Dover reprint, 2006). [doi:10.1016/s0076-5392(08)x6052-7](https://doi.org/10.1016/s0076-5392%2808%29x6052-7). **Not read.** The measurement update and the elimination of variables are as given in \ref Ke2024 "Ke et al. (2024)", §II and §III-D; no free source read gives the time update's data array. The update of the factors \f$ U \f$ and \f$ D \f$ of a covariance by one scalar measurement is as given in \ref Thornton1976 "Thornton (1976)", Section 2.5. No free copy found.

\anchor Blom1988
H. A. P. Blom and Y. Bar-Shalom. The interacting multiple model algorithm for systems with Markovian switching coefficients. *IEEE Transactions on Automatic Control*, 33(8):780–783, 1988. [doi:10.1109/9.1299](https://doi.org/10.1109/9.1299). **Not read.** Described in \ref Hashimzade2024 "Hashimzade et al. (2024)", §2.2.3. No free copy found.

\anchor Bolic2004
M. Bolić, P. M. Djurić, and S. Hong. Resampling algorithms for particle filters: a computational complexity perspective. *EURASIP Journal on Advances in Signal Processing*, 2004(15):403686, 2004. [doi:10.1155/S1110865704405149](https://doi.org/10.1155/S1110865704405149). **Not read.** Cited for residual systematic resampling, the residual resampler with a systematic remainder, `resamplers::Residual<resamplers::Systematic>`; the attribution follows the literature's usual citation and has not been checked against the paper. Free: [SpringerOpen](https://asp-eurasipjournals.springeropen.com/articles/10.1155/S1110865704405149), open access.

\anchor Brossard2020
M. Brossard, A. Barrau, and S. Bonnabel. A code for unscented Kalman filtering on manifolds (UKF-M). In *IEEE International Conference on Robotics and Automation (ICRA)*, pages 5701–5708, 2020. [doi:10.1109/ICRA40945.2020.9197489](https://doi.org/10.1109/ICRA40945.2020.9197489). The unscented filter on a Lie group with its uncertainty on the left or on the right of the mean. Free: [arXiv](https://arxiv.org/abs/2002.00878).

\anchor Bryson1968
A. E. Bryson, Jr. and L. J. Henrikson. Estimation using sampled data containing sequentially correlated noise. *Journal of Spacecraft and Rockets*, 5(6):662–665, 1968. [doi:10.2514/3.29327](https://doi.org/10.2514/3.29327). Measurement differencing: a measurement whose noise is correlated in time is replaced by its difference with the previous one, whose noise is white but correlated with the process noise. **Not read.** Described in \ref Miller2010 "Miller (2010)", chapter 3. No free copy found.

\anchor Bucy1971
R. S. Bucy and K. D. Senne. Digital synthesis of non-linear filters. *Automatica*, 7(3):287–298, 1971. [doi:10.1016/0005-1098(71)90121-x](https://doi.org/10.1016/0005-1098%2871%2990121-x). **Not read.** Described in \ref Bergman1999 "Bergman (1999)", §2.3 and §5.2. No free copy found.

\anchor Carlson1973
N. A. Carlson. Fast triangular formulation of the square root filter. *AIAA Journal*, 11(9):1259–1265, 1973. [doi:10.2514/3.6907](https://doi.org/10.2514/3.6907). **Not read.** The update of a triangular root of a covariance by one scalar measurement is as given in \ref Thornton1976 "Thornton (1976)", Section 2.4. No free copy found.

\anchor Carpenter1999
J. Carpenter, P. Clifford, and P. Fearnhead. Improved particle filter for nonlinear problems. *IEE Proceedings – Radar, Sonar and Navigation*, 146(1):2–7, 1999. [doi:10.1049/ip-rsn:19990255](https://doi.org/10.1049/ip-rsn:19990255). **Not read.** Described in \ref Douc2005 "Douc et al. (2005)", §2.4, who credit Carpenter et al.; \ref Arulampalam2002 "Arulampalam et al. (2002)", §V-A, credit \ref Kitagawa1996 "Kitagawa (1996)". No free copy found.

\anchor Chahbazian2024
C. Chahbazian, K. Dahia, N. Merlinge, B. Winter-Bonnet, A. Blanc, and C. Musso. Recursive posterior Cramér-Rao lower bound on Lie groups. *Automatica*, 160:111422, 2024. [doi:10.1016/j.automatica.2023.111422](https://doi.org/10.1016/j.automatica.2023.111422). Proposition 2 extends the recursion of Tichavský, Muravchik, and Nehorai (1998) to unimodular matrix Lie groups, and §5, eqs. (68) to (72), gives its matrices for %Gaussian noise entering by the group exponential. Free: [PDF, HAL](https://hal.science/hal-04612274/document).

\anchor Chen2023
Z. Chen, H. Biggie, N. Ahmed, S. Julier, and C. Heckman. Kalman filter auto-tuning through enforcing chi-squared normalized error distributions with Bayesian optimization. arXiv:2306.07225, 2023. [doi:10.48550/arXiv.2306.07225](https://doi.org/10.48550/arXiv.2306.07225). Free: [arXiv](https://arxiv.org/abs/2306.07225).

\anchor Crassidis2003
J. L. Crassidis and F. L. Markley. Unscented filtering for spacecraft attitude estimation. *Journal of Guidance, Control, and Dynamics*, 26(4):536–542, 2003. [doi:10.2514/2.5102](https://doi.org/10.2514/2.5102). The generalized Rodrigues parameters, charts::GeneralizedRodrigues, as the attitude error of an unscented filter. **Not read.** The generating function as `Spaces/RotationCharts.h` gives it; the test of the chart checks its inverse, angle(), against it. No free copy found.

\anchor Dawid1993
A. P. Dawid and S. L. Lauritzen. Hyper Markov laws in the statistical analysis of decomposable graphical models. *The Annals of Statistics*, 21(3):1272–1317, 1993. [doi:10.1214/aos/1176349260](https://doi.org/10.1214/aos/1176349260). **Not read.** The Markov combination of two distributions that agree on the variables they share, which join() forms over a shared rotation. Free: [Project Euclid](https://projecteuclid.org/euclid.aos/1176349260).

\anchor Dempster1977
A. P. Dempster, N. M. Laird, and D. B. Rubin. Maximum likelihood from incomplete data via the EM algorithm. *Journal of the Royal Statistical Society, Series B*, 39(1):1–38, 1977. [doi:10.1111/j.2517-6161.1977.tb01600.x](https://doi.org/10.1111/j.2517-6161.1977.tb01600.x). Free: [PDF, course copy](https://www.ms.uky.edu/~mai/sta705/DLR.pdf).

\anchor Ding2016
P. Ding. On the conditional distribution of the multivariate t distribution. *The American Statistician*, 70(3):293–295, 2016. [doi:10.1080/00031305.2016.1164756](https://doi.org/10.1080/00031305.2016.1164756). Free: [arXiv](https://arxiv.org/abs/1604.00561).

\anchor Douc2005
R. Douc, O. Cappé, and E. Moulines. Comparison of resampling schemes for particle filtering. arXiv:cs/0507025, 2005. [doi:10.48550/arXiv.cs/0507025](https://doi.org/10.48550/arXiv.cs/0507025). Free: [arXiv](https://arxiv.org/abs/cs/0507025).

\anchor Doucet2000
A. Doucet, N. de Freitas, K. Murphy, and S. Russell. Rao-Blackwellised particle filtering for dynamic Bayesian networks. In *Proceedings of the Sixteenth Conference on Uncertainty in Artificial Intelligence (UAI)*, pages 176–183, 2000. [doi:10.48550/arXiv.1301.3853](https://doi.org/10.48550/arXiv.1301.3853). The DOI is the copy the conference placed on arXiv in 2013. Free: [PDF](https://www.cs.ubc.ca/~murphyk/Papers/rbpf_uai00.pdf).

\anchor DoucetGodsill2000
A. Doucet, S. Godsill, and C. Andrieu. On sequential Monte Carlo sampling methods for Bayesian filtering. *Statistics and Computing*, 10(3):197–208, 2000. [doi:10.1023/A:1008935410038](https://doi.org/10.1023/A:1008935410038). The optimal importance function, which minimizes the variance of the weights given the state moved from, and its approximation by local linearization. **Not read.** \ref Arulampalam2002 "Arulampalam et al. (2002)" describes both. No free copy found.

\anchor Dowson1982
D. C. Dowson and B. V. Landau. The Fréchet distance between multivariate normal distributions. *Journal of Multivariate Analysis*, 12(3):450–455, 1982. [doi:10.1016/0047-259x(82)90077-x](https://doi.org/10.1016/0047-259x%2882%2990077-x). **Not read.** Described in [Fréchet distance](https://en.wikipedia.org/wiki/Fr%C3%A9chet_distance#As_a_distance_between_probability_distributions_(the_FID_score)) and [Wasserstein metric](https://en.wikipedia.org/wiki/Wasserstein_metric#Normal_distributions). Free: [publisher, open archive](https://doi.org/10.1016/0047-259x%2882%2990077-x).

\anchor Dunik2019
J. Duník, M. Soták, M. Veselý, O. Straka, and W. Hawkinson. Design of Rao–Blackwellized point-mass filter with application in terrain aided navigation. *IEEE Transactions on Aerospace and Electronic Systems*, 55(1):251–272, 2019. [doi:10.1109/taes.2018.2850210](https://doi.org/10.1109/taes.2018.2850210). **Not read.** Described in \ref Pocoma2023 "Pocoma et al. (2023)", §II-D and §III, which cite it for the correction and propagation. No free copy found.

\anchor Ebner2020
B. Ebner and N. Henze. Tests for multivariate normality—a critical review with emphasis on weighted \f$ L^2 \f$-statistics. *TEST*, 29(4):845–892, 2020. [doi:10.1007/s11749-020-00740-0](https://doi.org/10.1007/s11749-020-00740-0). Mardia's skewness and kurtosis, eq. (8.1) of the arXiv copy, with their limits for a %Gaussian, and what a test built on them cannot show; the source mardia() follows. Free: [arXiv](https://arxiv.org/abs/2004.07332).

\anchor Fischer1993
W. Fischer and K. Meier-Hellstern. The Markov-modulated Poisson process (MMPP) cookbook. *Performance Evaluation*, 18(2):149–171, 1993. [doi:10.1016/0166-5316(93)90035-s](https://doi.org/10.1016/0166-5316%2893%2990035-s). **Not read.** The likelihood is as given in S. Mews, J.-O. Koslik, and R. Langrock, How to build your latent Markov model, [arXiv:2406.19157](https://arxiv.org/abs/2406.19157), §3.1. No free copy found.

\anchor Fox2003
D. Fox. Adapting the sample size in particle filters through KLD-sampling. *The International Journal of Robotics Research*, 22(12):985–1003, 2003. [doi:10.1177/0278364903022012001](https://doi.org/10.1177/0278364903022012001). KLD-sampling: a particle filter draws particles until their number bounds, with probability \f$ 1 - \delta \f$, the Kullback-Leibler divergence of the draws' histogram over fixed bins from the true one by \f$ \epsilon \f$, a number that grows with the bins the draws occupy. **Not read.** \ref Li2013 "Li, Sun, and Sattar (2013)" gives the bound, eqs. (2)–(4). No free copy found.

\anchor Fraser1969
D. C. Fraser and J. E. Potter. The optimum linear smoother as a combination of two optimum linear filters. *IEEE Transactions on Automatic Control*, 14(4):387–390, 1969. [doi:10.1109/tac.1969.1099196](https://doi.org/10.1109/tac.1969.1099196). The two-filter smoother, whose backward filter is an information filter, GaussianHistory::smoothByTwoFilters(). **Not read.** Outlined in \ref Sarkka2013 "Särkkä (2013)", §8.3; the backward information step, backwardInfoStep(), is derived from its equation (8.18) for a linear step. No free copy found.

\anchor GarciaFernandez2015
Á. F. García-Fernández, L. Svensson, M. R. Morelande, and S. Särkkä. Posterior linearization filter: principles and implementation using sigma points. *IEEE Transactions on Signal Processing*, 63(20):5561–5573, 2015. [doi:10.1109/tsp.2015.2454485](https://doi.org/10.1109/tsp.2015.2454485). Algorithm 1, the iterated posterior linearization filter; §IV-C on earlier iterated sigma-point filters. Free: [author's version](https://publications.lib.chalmers.se/records/fulltext/224518/local_224518.pdf).

\anchor GarciaFernandez2017
Á. F. García-Fernández, L. Svensson, and S. Särkkä. Iterated posterior linearization smoother. *IEEE Transactions on Automatic Control*, 62(4):2056–2063, 2017. [doi:10.1109/tac.2016.2592681](https://doi.org/10.1109/tac.2016.2592681). The smoother that smoothIterated() is under a sigma-point method: each forward pass takes the statistical linear regressions over the last smoothed estimates. **Not read.** The regressions are those of \ref GarciaFernandez2015 "García-Fernández et al. (2015)". Free: [PDF, Chalmers](https://research.chalmers.se/publication/249335/file/249335_Fulltext.pdf).

\anchor Gelb1974
A. Gelb, editor. *Applied Optimal Estimation*. MIT Press, 1974. No DOI. **Not read.** Credited for the shaping filter, colored noise as the output of a linear system driven by white noise, which ColoredNoise is; its algorithm is taken from \ref Sarkka2019 "Särkkä and Solin (2019)". The Gauss-Markov process is described in [Ornstein-Uhlenbeck process](https://en.wikipedia.org/wiki/Ornstein%E2%80%93Uhlenbeck_process); no free source read describes the linearized Kalman filter. No free copy found.

\anchor Gilks2001
W. R. Gilks and C. Berzuini. Following a moving target: Monte Carlo inference for dynamic Bayesian models. *Journal of the Royal Statistical Society: Series B*, 63(1):127–146, 2001. [doi:10.1111/1467-9868.00280](https://doi.org/10.1111/1467-9868.00280). The resample-move algorithm: after a resampling, each particle is moved by a Markov chain kernel that leaves the posterior invariant. **Not read.** The [Metropolis-Hastings algorithm](https://en.wikipedia.org/wiki/Metropolis%E2%80%93Hastings_algorithm) is the source read for the move. No free copy found.

\anchor Godsill2004
S. J. Godsill, A. Doucet, and M. West. Monte Carlo smoothing for nonlinear time series. *Journal of the American Statistical Association*, 99(465):156–168, 2004. [doi:10.1198/016214504000000151](https://doi.org/10.1198/016214504000000151). Backward simulation for particles, ParticleHistory::smoothByBackwardSimulation(). **Not read.** As given in \ref Sarkka2013 "Särkkä (2013)", §11.2, Algorithm 11.2. No free copy found.

\anchor Goffin2024
S. Goffin, A. Barrau, S. Bonnabel, O. Brüls, and P. Sacré. Iterated invariant extended Kalman filter (IterIEKF). arXiv:2404.10665, 2024. [doi:10.48550/arXiv.2404.10665](https://doi.org/10.48550/arXiv.2404.10665). **Not read** whole. The iterated invariant EKF, which iterates the mean in the prior's chart and updates the covariance once with the prior's Jacobian; the covariance under <tt>methods::iterated(methods::linearized())</tt> with carries::local() and carries::parent() follows it. Free: [arXiv](https://arxiv.org/abs/2404.10665).

\anchor Golub2013
G. H. Golub and C. F. Van Loan. *Matrix Computations*. Fourth edition, Johns Hopkins University Press, 2013. [doi:10.56021/9781421407944](https://doi.org/10.56021/9781421407944). **Not read.** The comments link [QR decomposition](https://en.wikipedia.org/wiki/QR_decomposition#Using_Householder_reflections), [Cholesky decomposition](https://en.wikipedia.org/wiki/Cholesky_decomposition), and [Square root of a matrix](https://en.wikipedia.org/wiki/Square_root_of_a_matrix). No free copy found.

\anchor Gordon1993
N. J. Gordon, D. J. Salmond, and A. F. M. Smith. Novel approach to nonlinear/non-%Gaussian Bayesian state estimation. *IEE Proceedings F – Radar and Signal Processing*, 140(2):107–113, 1993. [doi:10.1049/ip-f-2.1993.0015](https://doi.org/10.1049/ip-f-2.1993.0015). Free: [PDF, course copy](https://www.irisa.fr/aspi/legland/ensta/ref/gordon93a.pdf).

\anchor Grassmann1985
W. K. Grassmann, M. I. Taksar, and D. P. Heyman. Regenerative analysis and steady state distributions for Markov chains. *Operations Research*, 33(5):1107–1116, 1985. [doi:10.1287/opre.33.5.1107](https://doi.org/10.1287/opre.33.5.1107). **Not read.** The GTH algorithm, as the code implements it (%Gaussian elimination of the states from the last, the diagonal never read), is described in Q. Bu and Y. Q. Zhao, GTH algorithm, censored Markov chains, and RG-factorization in block-form, [arXiv:2604.14347](https://arxiv.org/abs/2604.14347), §2. No free copy found.

\anchor Gupta2007
N. Gupta and R. Hauser. Kalman filtering with equality and inequality state constraints. Technical Report NA-07/18, Oxford University Computing Laboratory, 2007. No DOI. The projection of a state estimate onto linear equality constraints in the metric of the inverse covariance, and its covariance, §3.1, eqs. (3.4)–(3.9), which constrain() applies to an equality; footnote 9 gives its equivalence to a measurement with no noise. Free: [PDF](https://www.cs.ox.ac.uk/files/728/NA-07-18.pdf).

\anchor Hartley2020
R. Hartley, M. Ghaffari, R. M. Eustice, and J. W. Grizzle. Contact-aided invariant extended Kalman filtering for robot state estimation. *The International Journal of Robotics Research*, 39(4):402–430, 2020. [doi:10.1177/0278364919894385](https://doi.org/10.1177/0278364919894385). The invariant filter of a legged robot, whose state keeps the position of each foot in contact inside the group, so that the group's size changes as feet touch down and lift. Free: [arXiv](https://arxiv.org/abs/1904.09251). **Not read.** The library takes no algorithm from it: it is the use that PoseGroup's run-time size is designed for [pose-groups].

\anchor Hashimzade2024
N. Hashimzade, O. Kirsanov, T. Kirsanova, and J. Maih. On Bayesian filtering for Markov regime switching models. arXiv:2402.08051, 2024. [doi:10.48550/arXiv.2402.08051](https://doi.org/10.48550/arXiv.2402.08051). Free: [arXiv](https://arxiv.org/abs/2402.08051).

\anchor He2019
J. He, A. Khedher, and P. Spreij. A Kalman particle filter for online parameter estimation with applications to affine models. arXiv:1905.08552, 2019. [doi:10.48550/arXiv.1905.08552](https://doi.org/10.48550/arXiv.1905.08552). Each particle a value of the static parameters with a Kalman filter of the state given it; after a resampling the parameters are moved by a kernel and each moved particle keeps its parent's Kalman filter, an approximation whose error the paper bounds by the square root of the kernel's size. A moved child of a Rao-Blackwellized state keeps its parent's %Gaussian as theirs do (decisions.md [resampler-shape]). Free: [arXiv](https://arxiv.org/abs/1905.08552).

\anchor Helmick1995
R. E. Helmick, W. D. Blair, and S. A. Hoffman. Fixed-interval smoothing for Markovian switching systems. *IEEE Transactions on Information Theory*, 41(6):1845–1855, 1995. [doi:10.1109/18.476310](https://doi.org/10.1109/18.476310). The two-filter IMM smoother, which decisions.md [smoothing] rejects, since it needs backward-time dynamics. No free copy found.

\anchor Hertzberg2013
C. Hertzberg, R. Wagner, U. Frese, and L. Schröder. Integrating generic sensor fusion algorithms with sound state representations through encapsulation of manifolds. *Information Fusion*, 14(1):57–77, 2013. [doi:10.1016/j.inffus.2011.08.003](https://doi.org/10.1016/j.inffus.2011.08.003). Free: [arXiv](https://arxiv.org/abs/1107.1119).

\anchor Higham2005
N. J. Higham. The scaling and squaring method for the matrix exponential revisited. *SIAM Journal on Matrix Analysis and Applications*, 26(4):1179–1193, 2005. [doi:10.1137/04061101x](https://doi.org/10.1137/04061101x). The method of Eigen's matrix exponential, which ContinuousTimeMarkovChain::transition() calls. No free copy found.

\anchor Hol2006
J. D. Hol, T. B. Schön, and F. Gustafsson. On resampling algorithms for particle filters. In *IEEE Nonlinear Statistical Signal Processing Workshop*, pages 79–82, 2006. [doi:10.1109/nsspw.2006.4378824](https://doi.org/10.1109/nsspw.2006.4378824). Free: [PDF, archived](https://web.archive.org/web/20251228053436/https://people.isy.liu.se/en/rt/schon/Publications/HolSG2006.pdf).

\anchor Huang2018
Y. Huang, Y. Zhang, Z. Wu, N. Li, and J. Chambers. A novel adaptive Kalman filter with inaccurate process and measurement noise covariance matrices. *IEEE Transactions on Automatic Control*, 63(2):594–601, 2018. [doi:10.1109/tac.2017.2730480](https://doi.org/10.1109/tac.2017.2730480). The variational Bayes update that infers the predicted covariance, with an inverse-Wishart prior of \f$ \tau \f$ degrees of freedom about the nominal one (eqs. 9 to 11), beside the measurement noise carried by a forgetting factor (eqs. 14 and 15), Algorithm 1, which uncertainPrediction() with methods::variationalBayes() gives. It infers the predicted covariance and not the process noise. Free: [accepted manuscript](https://eprints.ncl.ac.uk/239604).

\anchor Huber1964
P. J. Huber. Robust estimation of a location parameter. *The Annals of Mathematical Statistics*, 35(1):73–101, 1964. [doi:10.1214/aoms/1177703732](https://doi.org/10.1214/aoms/1177703732). Huber's loss, which losses::Huber gives, credited. **Not read.** Its efficiency at %Gaussian noise, which losses::Huber::fromEfficiency() inverts, is the asymptotic variance of an M-estimator of location with Huber's \f$ \psi \f$, written out in losses::Huber. Free: [Project Euclid](https://projecteuclid.org/journals/annals-of-mathematical-statistics/volume-35/issue-1/Robust-Estimation-of-a-Location-Parameter/10.1214/aoms/1177703732.full).

\anchor Huber2008
M. F. Huber, T. Bailey, H. Durrant-Whyte, and U. D. Hanebeck. On entropy approximation for %Gaussian mixture random vectors. In *IEEE International Conference on Multisensor Fusion and Integration for Intelligent Systems (MFI)*, pages 181–188, 2008. [doi:10.1109/mfi.2008.4648062](https://doi.org/10.1109/mfi.2008.4648062). The upper bound on a mixture's entropy, the components' weighted entropies plus the entropy of the weights, which bounds the lower end of kullbackLeiblerCollapseBounds(). Free: [KITopen](https://doi.org/10.5445/ir/1000034848).

\anchor Isserlis1918
L. Isserlis. On a formula for the product-moment coefficient of any order of a normal frequency distribution in any number of variables. *Biometrika*, 12(1–2):134–139, 1918. [doi:10.1093/biomet/12.1-2.134](https://doi.org/10.1093/biomet/12.1-2.134). Free: [PDF](https://zenodo.org/records/1431593).

\anchor Ito2000
K. Ito and K. Xiong. %Gaussian filters for nonlinear filtering problems. *IEEE Transactions on Automatic Control*, 45(5):910–927, 2000. [doi:10.1109/9.855552](https://doi.org/10.1109/9.855552). The Gauss-Hermite filter, which GaussHermite implements as \ref Sarkka2013 "Särkkä (2013)" states it. No free copy found.

\anchor Jirousek2011
R. Jiroušek. Foundations of compositional model theory. *International Journal of General Systems*, 40(6):623–678, 2011. [doi:10.1080/03081079.2011.562627](https://doi.org/10.1080/03081079.2011.562627). **Not read.** The operator of composition, of which the Markov combination of \ref Dawid1993 "Dawid and Lauritzen (1993)" is the case of consistent marginals. No free copy found.

\anchor Julier2003
S. J. Julier. The spherical simplex unscented transformation. In *Proceedings of the American Control Conference*, volume 3, pages 2430–2434, 2003. [doi:10.1109/acc.2003.1243439](https://doi.org/10.1109/acc.2003.1243439). The spherical simplex set, which SphericalSimplex builds by the construction of \ref Julier2004 "Julier and Uhlmann (2004)". No free copy found.

\anchor Julier2004
S. J. Julier and J. K. Uhlmann. Unscented filtering and nonlinear estimation. *Proceedings of the IEEE*, 92(3):401–422, 2004. [doi:10.1109/jproc.2003.823141](https://doi.org/10.1109/jproc.2003.823141). The unscented transform: the symmetric set with a center point of weight \f$ W^{(0)} \f$, eq. (12), whose choice \f$ W^{(0)} = 1 - N_x / 3 \f$ for a %Gaussian input (Appendix II) FourthMomentUnscented makes; the scaled transform, §V and Appendix V, eq. (35), with the center's extra covariance weight \f$ \beta \f$ of Appendix VI; and the spherical simplex set, whose recursion and weights in Appendix III SphericalSimplex builds. The paper scales a given set by \f$ \alpha \f$ with \f$ \mu = \alpha^2 \f$; Unscented takes the same weights in the \f$ \lambda \f$ and \f$ \kappa \f$ form of \ref Sarkka2013 "Särkkä (2013)", §5.5, the free source the filter's comments cite, with §5.6 and §6.5. No free copy found.

\anchor Kalman1960
R. E. Kalman. A new approach to linear filtering and propagation problems. *Journal of Basic Engineering*, 82(1):35–45, 1960. [doi:10.1115/1.3662552](https://doi.org/10.1115/1.3662552). Free: [PDF, course copy](https://www.cs.yale.edu/homes/yry/readings/general/Kalman1960.pdf).

\anchor Kaminski1971
P. G. Kaminski, A. E. Bryson, and S. F. Schmidt. Discrete square root filtering: a survey of current techniques. *IEEE Transactions on Automatic Control*, 16(6):727–736, 1971. [doi:10.1109/tac.1971.1099816](https://doi.org/10.1109/tac.1971.1099816). The covariance square-root filter of §V. Its time update triangularizes \f$ [\,\Phi S \;\; B U\,] \f$, eq. (53), as propagateRoot() does. Its measurement update, Implementation II, triangularizes the array of eq. (61) for one scalar measurement, and takes a vector measurement as scalars after whitening it by the Cholesky factor of its noise covariance, eqs. (49) to (51). The code triangularizes the joint array of a vector measurement with a lower-triangular noise factor by one reflection per noise column, each over that column and the \f$ n \f$ state columns as eq. (61)'s is over its \f$ 1 + n \f$, which gives the factor the sequence of scalar arrays gives. K. S. Tracy, A square-root Kalman filter using only QR decompositions, [arXiv:2208.06452](https://arxiv.org/abs/2208.06452), §3, describes the time update, and forms the innovation factor and the posterior separately rather than as one array. No free copy found.

\anchor Ke2024
T. Ke, P. Agrawal, Y. Zhang, W. Zhen, C. X. Guo, T. Sharp, and R. C. Dutoit. PC-SRIF: Preconditioned Cholesky-based square root information filter for vision-aided inertial navigation. arXiv:2409.11372, 2024. [doi:10.48550/arXiv.2409.11372](https://doi.org/10.48550/arXiv.2409.11372). Free: [arXiv](https://arxiv.org/abs/2409.11372).

\anchor Kim1994
C.-J. Kim. Dynamic linear models with Markov-switching. *Journal of Econometrics*, 60(1–2):1–22, 1994. [doi:10.1016/0304-4076(94)90036-1](https://doi.org/10.1016/0304-4076%2894%2990036-1). The smoothed regime probabilities, from the filtered ones and the next step's smoothed ones under the approximation that the regime at \f$ t \f$ given the regime at \f$ t + 1 \f$ depends on the data up to \f$ t \f$ alone, which Barber (2006) corrects. **Not read.** Described in \ref Hashimzade2024 "Hashimzade et al. (2024)", §2.3.1, and \ref Sarkka2013 "Särkkä (2013)", §11.4. No free copy found.

\anchor Kitagawa1996
G. Kitagawa. Monte Carlo filter and smoother for non-%Gaussian nonlinear state space models. *Journal of Computational and Graphical Statistics*, 5(1):1–25, 1996. [doi:10.1080/10618600.1996.10474692](https://doi.org/10.1080/10618600.1996.10474692). **Not read.** Stratified resampling is described in \ref Douc2005 "Douc et al. (2005)", §2.3, and the smoother in \ref Sarkka2013 "Särkkä (2013)", §11.1. No free copy found.

\anchor Kong1994
A. Kong, J. S. Liu, and W. H. Wong. Sequential imputations and Bayesian missing data problems. *Journal of the American Statistical Association*, 89(425):278–288, 1994. [doi:10.1080/01621459.1994.10476469](https://doi.org/10.1080/01621459.1994.10476469). **Not read.** Described in \ref Bergman1999 "Bergman (1999)", §6.4.1, equation (6.28), and \ref Arulampalam2002 "Arulampalam et al. (2002)", §V-A. No free copy found.

\anchor Kullback1951
S. Kullback and R. A. Leibler. On information and sufficiency. *Annals of Mathematical Statistics*, 22(1):79–86, 1951. [doi:10.1214/aoms/1177729694](https://doi.org/10.1214/aoms/1177729694). Free: [open access](https://projecteuclid.org/journals/annals-of-mathematical-statistics/volume-22/issue-1/On-Information-and-Sufficiency/10.1214/aoms/1177729694.full).

\anchor Lefebvre2002
T. Lefebvre, H. Bruyninckx, and J. De Schutter. Comment on "A new method for the nonlinear transformation of means and covariances in filters and estimators". *IEEE Transactions on Automatic Control*, 47(8):1406–1409, 2002. [doi:10.1109/tac.2002.800742](https://doi.org/10.1109/tac.2002.800742). Free: [PDF, course copy](https://www.ene.unb.br/gaborges/disciplinas/pe/papers/julier2000comment.pdf).

\anchor Lentz1976
W. J. Lentz. Generating Bessel functions in Mie scattering calculations using continued fractions. *Applied Optics*, 15(3):668–671, 1976. [doi:10.1364/ao.15.000668](https://doi.org/10.1364/ao.15.000668). **Not read.** Described in [Lentz's algorithm](https://en.wikipedia.org/wiki/Lentz%27s_algorithm#Algorithm). No free copy found.

\anchor Li2013
T. Li, S. Sun, and T. P. Sattar. Adapting sample size in particle filters through KLD-resampling. *Electronics Letters*, 49(12):740–742, 2013. [doi:10.1049/el.2013.0233](https://doi.org/10.1049/el.2013.0233). KLD-sampling run as the particles are resampled rather than as they are propagated, with the bins counted over the resampled particles: Algorithm 1, with Fox's bound in eq. (4). Free: [arXiv:1306.3172](https://arxiv.org/abs/1306.3172).

\anchor Li2025
W. Li, M. Zhan, and H. Feng. Sage–Husa algorithm based on adaptive double forgetting factors. *Applied Sciences*, 15(4):1731, 2025. [doi:10.3390/app15041731](https://doi.org/10.3390/app15041731). The Sage-Husa estimates of the process and measurement noise (eqs. 3 to 11), and the guards that keep them positive definite (eqs. 12, 18, 24, and 25), which SageHusa implements with a fixed forgetting factor, leaving out the adaptive one of eqs. 19 to 21. Free: [open access](https://www.mdpi.com/2076-3417/15/4/1731).

\anchor Lin1991
J. Lin. Divergence measures based on the Shannon entropy. *IEEE Transactions on Information Theory*, 37(1):145–151, 1991. [doi:10.1109/18.61115](https://doi.org/10.1109/18.61115). **Not read.** Described in [Jensen-Shannon divergence](https://en.wikipedia.org/wiki/Jensen%E2%80%93Shannon_divergence#Definition). No free copy found.

\anchor Lindsten2013
F. Lindsten and T. B. Schön. Backward simulation methods for Monte Carlo statistical inference. *Foundations and Trends in Machine Learning*, 6(1):1–143, 2013. [doi:10.1561/2200000045](https://doi.org/10.1561/2200000045). **Not read.** Cited for §4.6, which \ref Lindsten2015 "Lindsten et al. (2015)", §5.3, cites as showing that a forward-backward smoother does not apply to a model whose process noise is singular. Free: [authors' copy](https://people.isy.liu.se/rt/schon/Publications/LindstenS2013.pdf), whose host did not resolve when it was checked.

\anchor Lindsten2015
F. Lindsten, P. Bunch, S. S. Singh, and T. B. Schön. Particle ancestor sampling for near-degenerate or intractable state transition models. arXiv:1505.06356, 2015. [doi:10.48550/arXiv.1505.06356](https://doi.org/10.48550/arXiv.1505.06356). The read parts are §1, §2.2, and §5.3: with noise \f$ F v \f$ of rank below the state's dimension, the density of a state from an earlier one is zero unless their residual is in the column space of \f$ F \f$, so a backward kernel keeps the ancestor the state was drawn from (§5.3), and an \f$ \ell \f$-step density, nonsingular where \f$ (A, F) \f$ is controllable, replaces it for linear Gaussian dynamics, eq. (30). Free: [arXiv:1505.06356](https://arxiv.org/abs/1505.06356).

\anchor Liu1998
J. S. Liu and R. Chen. Sequential Monte Carlo methods for dynamic systems. *Journal of the American Statistical Association*, 93(443):1032–1044, 1998. [doi:10.1080/01621459.1998.10473765](https://doi.org/10.1080/01621459.1998.10473765). **Not read.** Residual resampling is described in \ref Douc2005 "Douc et al. (2005)", §2.2, and resampling on the effective sample size in \ref Arulampalam2002 "Arulampalam et al. (2002)", §V-A. No free copy found.

\anchor Mardia1970
K. V. Mardia. Measures of multivariate skewness and kurtosis with applications. *Biometrika*, 57(3):519–530, 1970. [doi:10.1093/biomet/57.3.519](https://doi.org/10.1093/biomet/57.3.519). The multivariate skewness and kurtosis that mardia() returns. **Not read.** \ref Ebner2020 "Ebner and Henze (2020)", §8, gives both. No free copy found.

\anchor Markley2003
F. L. Markley. Attitude error representations for Kalman filtering. *Journal of Guidance, Control, and Dynamics*, 26(2):311–317, 2003. [doi:10.2514/2.5048](https://doi.org/10.2514/2.5048). The text checked is the NASA preprint of 2002 (NTRS 20020060647), whose reset section says the reset leaves the covariance unchanged. Free: [NASA preprint](https://ntrs.nasa.gov/citations/20020060647).

\anchor Miller2010
C. E. Miller. *Practical Consideration of Temporal Correlation in RTK GPS Surveying using a Modified Kalman Filter*. MSc thesis, University of Calgary, Department of Geomatics Engineering, UCGE Reports No. 20315, 2010. No DOI. Free: [PDF](https://www.ucalgary.ca/engo_webdocs/KOK/10.20317_MillerC.pdf). Chapter 3 gives the Kalman filter of \ref Petovello2009 "Petovello et al. (2009)" for measurement noise correlated in time, by differencing the measurements without the delay of \ref Bryson1968 "Bryson and Henrikson (1968)"; its eqs. (3.15) to (3.18) are the update whose gain takes the cross-covariance of the process noise with the measurement noise, which KalmanFilter::step() gives for an input over both noises.

\anchor Mueller2017
M. W. Mueller, M. Hehn, and R. D'Andrea. Covariance correction step for Kalman filtering with an attitude. *Journal of Guidance, Control, and Dynamics*, 40(9):2301–2306, 2017. [doi:10.2514/1.g000848](https://doi.org/10.2514/1.g000848). The text checked is the authors' preprint. Free: [preprint](https://hiperlab.berkeley.edu/wp-content/uploads/2018/05/2016_CovarianceCorrectionStepForKalmanFilteringWithAnAttitude.pdf).

\anchor Murangira2016
A. Murangira, C. Musso, and K. Dahia. A mixture regularized Rao-Blackwellized particle filter for terrain positioning. *IEEE Transactions on Aerospace and Electronic Systems*, 52(4):1967–1984, 2016. [doi:10.1109/TAES.2016.150089](https://doi.org/10.1109/TAES.2016.150089). Its Appendix D, Algorithm 2, moves the %Gaussian of a regularized particle with the particle, by the regression of the rest on the sampled block within each of the particle set's clusters, found by mean-shift clustering. Considered for the regularized resampler and not taken, for the clustering it needs (decisions.md [resampler-shape]). No free copy found.

\anchor Murray2016
L. M. Murray, A. Lee, and P. E. Jacob. Parallel resampling in the particle filter. *Journal of Computational and Graphical Statistics*, 25(3):789–805, 2016. [doi:10.1080/10618600.2015.1062015](https://doi.org/10.1080/10618600.2015.1062015). Free: [arXiv](https://arxiv.org/abs/1301.4019).

\anchor Musso2001
C. Musso, N. Oudjane, and F. Le Gland. Improving regularised particle filters. In A. Doucet, N. de Freitas, and N. Gordon, editors, *Sequential Monte Carlo Methods in Practice*, pages 247–271. Springer, 2001. [doi:10.1007/978-1-4757-3437-9_12](https://doi.org/10.1007/978-1-4757-3437-9_12). **Not read.** Described in \ref Arulampalam2002 "Arulampalam et al. (2002)", §V-B3, with an Epanechnikov kernel where the library uses a %Gaussian one. No free copy found.

\anchor Mutambara1998
A. G. O. Mutambara. *Decentralized Estimation and Control for Multisensor Systems*. CRC Press, 1998. [doi:10.1201/9781315140803](https://doi.org/10.1201/9781315140803). The DOI is the electronic edition of 2019. The information filter, the Kalman filter in terms of the precision and information vector, and its extended form, which linearizes the measurement at the estimate and adds \f$ H^T R^{-1} H \f$ and the matching information vector. **Not read.** The linear information filter is described in [Kalman filter](https://en.wikipedia.org/wiki/Kalman_filter#Information_filter); no free source read covers the extended form. No free copy found.

\anchor Nadarajah2009
N. Nadarajah. *Retrodiction for Multitarget Tracking*. PhD thesis, McMaster University, 2009. No DOI. Chapter 8 derives and states the backward IMM smoother. Free: [PDF](https://macsphere.mcmaster.ca/bitstream/11375/17364/1/Nadarajah_N_2009Jul_PhD.pdf).

\anchor Nadarajah2012
N. Nadarajah, R. Tharmarasa, M. McDonald, and T. Kirubarajan. IMM forward filtering and backward smoothing for maneuvering target tracking. *IEEE Transactions on Aerospace and Electronic Systems*, 48(3):2673–2678, 2012. [doi:10.1109/taes.2012.6237617](https://doi.org/10.1109/taes.2012.6237617). The journal version of Nadarajah (2009), chapter 8; the code follows the thesis, which is the text checked. **Not read.** The comment that cites it follows \ref Nadarajah2009 "Nadarajah (2009)", which this pass did not recheck. No free copy found.

\anchor Norgaard2000
M. Nørgaard, N. K. Poulsen, and O. Ravn. New developments in state estimation for nonlinear systems. *Automatica*, 36(11):1627–1638, 2000. [doi:10.1016/s0005-1098(00)00089-3](https://doi.org/10.1016/s0005-1098%2800%2900089-3). The divided-difference filters DD1 and DD2, methods::DividedDifference. **Not read.** As given in the authors' report, \ref Norgaard2004 "Nørgaard, Poulsen, and Ravn (2004)". No free copy found.

\anchor Norgaard2004
M. Nørgaard, N. K. Poulsen, and O. Ravn. Advances in derivative-free state estimation for nonlinear systems. Technical report IMM-REP-1998-15, revised edition, Technical University of Denmark, 29 October 2004. No DOI. §3.1 and §3.2 give the first- and second-order approximations, equations (25) to (43), with the interval \f$ h^2 \f$ the kurtosis, (42); §4.2 and §4.3 the DD1 and DD2 filters, equations (92) to (115), with \f$ S^{(2)} \f$ on page 24. Free: [PDF](https://www2.imm.dtu.dk/pubdb/edoc/imm2706.pdf).

\anchor Pasha2009
S. A. Pasha, B.-N. Vo, H. D. Tuan, and W.-K. Ma. A %Gaussian mixture PHD filter for jump Markov system models. *IEEE Transactions on Aerospace and Electronic Systems*, 45(3):919–936, 2009. [doi:10.1109/taes.2009.5259174](https://doi.org/10.1109/taes.2009.5259174). Free: [repository](https://curate.curtin.edu.au/articles/A_Gaussian_Mixture_PHD_Filter_for_Jump_Markov_System_Models/31758640).

\anchor Pennec2006
X. Pennec. Intrinsic statistics on Riemannian manifolds: basic tools for geometric measurements. *Journal of Mathematical Imaging and Vision*, 25(1):127–154, 2006. [doi:10.1007/s10851-006-6228-4](https://doi.org/10.1007/s10851-006-6228-4). **Not read.** The iteration is as given in \ref Hertzberg2013 "Hertzberg et al. (2013)", §3.4. Free: [HAL](https://inria.hal.science/inria-00614994), not yet read.

\anchor Petovello2009
M. G. Petovello, K. O'Keefe, G. Lachapelle, and M. E. Cannon. Consideration of time-correlated errors in a Kalman filter applicable to GNSS. *Journal of Geodesy*, 83(1):51–56, 2009. [doi:10.1007/s00190-008-0231-z](https://doi.org/10.1007/s00190-008-0231-z). Measurement differencing for noise correlated in time, without the delay of \ref Bryson1968 "Bryson and Henrikson (1968)", and with the update that takes the cross-covariance of the process and the differenced measurement noise. **Not read.** Described in \ref Miller2010 "Miller (2010)", chapter 3. No free copy found.

\anchor Piche2012
R. Piché, S. Särkkä, and J. Hartikainen. Recursive outlier-robust filtering and smoothing for nonlinear systems using the multivariate Student-t distribution. In *2012 IEEE International Workshop on Machine Learning for Signal Processing (MLSP)*, 2012. [doi:10.1109/mlsp.2012.6349794](https://doi.org/10.1109/mlsp.2012.6349794). The variational Bayes update of a %Gaussian filter given Student-t measurement noise, eqs. 2 to 4 and Algorithm 1, which methods::variationalBayes() gives StudentT noise. Free: [author's PDF](https://users.aalto.fi/~ssarkka/pub/studentFiltering_MLSP.pdf).

\anchor Pitt1999
M. K. Pitt and N. Shephard. Filtering via simulation: auxiliary particle filters. *Journal of the American Statistical Association*, 94(446):590–599, 1999. [doi:10.1080/01621459.1999.10474153](https://doi.org/10.1080/01621459.1999.10474153). The auxiliary particle filter: the particles are resampled by weights that look ahead to the next observation, before they are moved. **Not read.** \ref Arulampalam2002 "Arulampalam et al. (2002)" describes it. Free: [PDF, working paper](https://www.nuff.ox.ac.uk/economics/papers/1997/w13/sir.pdf).

\anchor Pocoma2023
E. Pocoma, L. Storrer, F. Quitin, L. Vandendorpe, P. De Doncker, and F. Horlin. Direct tracking of a wireless transmitter based on Rao-Blackwellized point mass filter. *IEEE Transactions on Vehicular Technology*, 2023. [doi:10.1109/tvt.2023.3291078](https://doi.org/10.1109/tvt.2023.3291078). §II-C gives the factorization into the block and the rest, §II-D and Algorithm 1 the filter, equations (17) and (18) the correction for a measurement of the block alone, and §III-D the propagation between grids. Free: [PDF, author's copy](https://dipot.ulb.ac.be/dspace/bitstream/2013/369562/3/difusion_RBPMF_TVT_2023.pdf).

\anchor Press2007
W. H. Press, S. A. Teukolsky, W. T. Vetterling, and B. P. Flannery. *Numerical Recipes: The Art of Scientific Computing*, third edition. Cambridge University Press, 2007. No DOI. **Not read.** The series and continued fraction are described in [Incomplete gamma function](https://en.wikipedia.org/wiki/Incomplete_gamma_function#Evaluation_formulae); no free source read gives the switch between them or rtsafe's safeguard. No free copy found.

\anchor Rabiner1989
L. R. Rabiner. A tutorial on hidden Markov models and selected applications in speech recognition. *Proceedings of the IEEE*, 77(2):257–286, 1989. [doi:10.1109/5.18626](https://doi.org/10.1109/5.18626). Free: [PDF, course copy](https://courses.physics.illinois.edu/ece417/fa2017/rabiner89.pdf).

\anchor Rahmathullah2014
A. S. Rahmathullah, L. Svensson, and D. Svensson. Merging-based forward-backward smoothing on %Gaussian mixtures. In *Proceedings of the 17th International Conference on Information Fusion*, 2014. No DOI. Section IV and Algorithm 2 give the backward pass through merged components that the mixture smoother follows; its equation (16) as printed drops the division by the merged weight that its (15) has. Free: [PDF](https://publications.lib.chalmers.se/records/fulltext/198613/local_198613.pdf).

\anchor Raitoharju2012
M. Raitoharju and S. Ali-Löytty. An adaptive derivative free method for Bayesian posterior approximation. *IEEE Signal Processing Letters*, 19(2):87–90, 2012. [doi:10.1109/LSP.2011.2179800](https://doi.org/10.1109/LSP.2011.2179800). **Not read.** \ref Raitoharju2015 "Raitoharju, Ali-Löytty, and Piché (2015)", §4.1, eq. 47, gives its Hessians from sigma points. No free copy found.

\anchor Raitoharju2015
M. Raitoharju, S. Ali-Löytty, and R. Piché. Binomial %Gaussian mixture filter. *EURASIP Journal on Advances in Signal Processing*, 2015:36, 2015. [doi:10.1186/s13634-015-0221-2](https://doi.org/10.1186/s13634-015-0221-2). Free: [publisher, open access](https://asp-eurasipjournals.springeropen.com/articles/10.1186/s13634-015-0221-2).

\anchor Ramos2022
J. H. Ramos, K. M. Brink, P. Ganesh, and J. E. Hurtado. A summary on the UD Kalman filter. arXiv:2203.06105, 2022. [doi:10.48550/arXiv.2203.06105](https://doi.org/10.48550/arXiv.2203.06105). Appendix III.D makes correlated measurement noise diagonal by its own U-D factors, so that the measurements are processed one scalar at a time. Free: [arXiv](https://arxiv.org/abs/2203.06105).

\anchor Rauch1965
H. E. Rauch, F. Tung, and C. T. Striebel. Maximum likelihood estimates of linear dynamic systems. *AIAA Journal*, 3(8):1445–1450, 1965. [doi:10.2514/3.3166](https://doi.org/10.2514/3.3166). **Not read.** Described in \ref Sarkka2013 "Särkkä (2013)", §8.2 and §10.1. No free copy found.

\anchor Runnalls2007
A. R. Runnalls. Kullback-Leibler approach to %Gaussian mixture reduction. *IEEE Transactions on Aerospace and Electronic Systems*, 43(3):989–999, 2007. [doi:10.1109/taes.2007.4383588](https://doi.org/10.1109/taes.2007.4383588). The cost of merging two components of a %Gaussian mixture, eqs. (19) and (21), which runnallsMergeCost() gives, and the greedy reduction by it of Sec. II-C, which MixtureParams::mergeToSize() and mergeBelow() make. Free: [preprint](https://www.cs.kent.ac.uk/pubs/2007/2797/content.pdf).

\anchor Sage1969
A. P. Sage and G. W. Husa. Algorithms for sequential adaptive estimation of prior statistics. In *1969 IEEE Symposium on Adaptive Processes (8th): Decision and Control*, 1969. [doi:10.1109/sap.1969.269927](https://doi.org/10.1109/sap.1969.269927). The Sage-Husa estimates of the noise, credited. **Not read.** \ref Li2025 "Li, Zhan, and Feng (2025)", eqs. 3 to 11, describes them. No free copy found.

\anchor Saha2012
S. Saha and F. Gustafsson. Particle filtering with dependent noise processes. *IEEE Transactions on Signal Processing*, 60(9):4497–4508, 2012. [doi:10.1109/TSP.2012.2202653](https://doi.org/10.1109/TSP.2012.2202653). Its type II dependence, \f$ \mathrm{E}[w_{k-1} e_k^T] \ne 0 \f$, is the one a carried input states (decisions.md [carried-inputs]); Corollary 3, the prior proposal weighted by \f$ p(y_k \mid x_k, x_{k-1}) \f$, is ParticleFilter::step() with a carried input and no guide, and Corollary 4, eqs. (37a) to (37h), the optimal %Gaussian proposal for a measurement affine in the state, is its guided step, taken over the draws rather than through the pseudo-inverse of Theorem 4. §IV gives the marginalized particle filter for type I dependence alone; RbParticleFilter::step() fills in type II (decisions.md [filled-in-details]). In (37a) \f$ G_K \f$ is \f$ G_k \f$, and in (91b) the first factor is \f$ \bar A^l \f$, not \f$ \bar A^p \f$. No free copy found.

\anchor Sarkka2007
S. Särkkä. On unscented Kalman filtering for state estimation of continuous-time nonlinear systems. *IEEE Transactions on Automatic Control*, 52(9):1631–1641, 2007. [doi:10.1109/tac.2007.904453](https://doi.org/10.1109/tac.2007.904453). Free: [author's preprint](https://users.aalto.fi/~ssarkka/pub/ukf-preprint.pdf). The continuous-discrete unscented Kalman filter, the moment equations that propagate() integrates for a model given returnsTimeDerivative(). **Not read.** The moment equations were derived from the first two moments of the Itô equation, as decisions.md [time-derivative-models] gives them.

\anchor Sarkka2009
S. Särkkä and A. Nummenmaa. Recursive noise adaptive Kalman filtering by variational Bayesian approximations. *IEEE Transactions on Automatic Control*, 54(3):596–600, 2009. [doi:10.1109/tac.2008.2008348](https://doi.org/10.1109/tac.2008.2008348). The variational Bayes update with independent inverse-gamma variances of the measurement noise, carried by a forgetting factor (eqs. 7 and 8, Algorithm 1), which methods::variationalBayes() gives an InverseGamma prior. Free: [author's preprint](https://users.aalto.fi/~ssarkka/pub/vb-akf-ieee.pdf).

\anchor Sarkka2012
S. Särkkä, P. Bunch, and S. J. Godsill. A backward-simulation based Rao-Blackwellized particle smoother for conditionally linear %Gaussian models. In *16th IFAC Symposium on System Identification (SYSID)*, 2012. [doi:10.3182/20120711-3-be-2027.00115](https://doi.org/10.3182/20120711-3-be-2027.00115). The Rao-Blackwellized smoother that decisions.md [smoothing] defers. Free: [author's PDF](https://users.aalto.fi/~ssarkka/pub/rb-smoother-sysid.pdf).

\anchor Sarkka2013
S. Särkkä. *Bayesian Filtering and Smoothing*. Cambridge University Press, 2013. [doi:10.1017/cbo9781139344203](https://doi.org/10.1017/cbo9781139344203). Free: [author's PDF](https://users.aalto.fi/~ssarkka/pub/cup_book_online_20131111.pdf).

\anchor Sarkka2013b
S. Särkkä and J. Hartikainen. Non-linear noise adaptive Kalman filtering via variational Bayes. In *2013 IEEE International Workshop on Machine Learning for Signal Processing (MLSP)*, 2013. [doi:10.1109/mlsp.2013.6661935](https://doi.org/10.1109/mlsp.2013.6661935). The variational Bayes update with an inverse-Wishart measurement noise, carried by a forgetting factor, for linear and nonlinear %Gaussian filters (eqs. 11 to 17, Algorithms 1 and 2), which methods::variationalBayes() gives an InverseWishart prior. Free: [author's PDF](https://users.aalto.fi/~ssarkka/pub/mvb-akf-mlsp.pdf).

\anchor Sarkka2019
S. Särkkä and A. Solin. *Applied Stochastic Differential Equations*. Cambridge University Press, 2019. [doi:10.1017/9781108186735](https://doi.org/10.1017/9781108186735). Free: [authors' PDF](https://users.aalto.fi/~ssarkka/pub/sde_book.pdf). Example 3.10 is the stochastic spring model that DampedOscillator is; §6.2, (6.24) and (6.25), its exact discretization; §6.5, (6.69) to (6.71), the stationary covariance and the noise as its difference, which DampedOscillator computes; and Example 6.6, (6.49) and (6.50), the published values its test checks. ColoredNoise uses §6.5, (6.69), for its stationary covariance, (6.72), the covariance function its test checks, and §12.3, Algorithm 12.9 and (12.52), a sum of stationary processes as their models side by side, coupled only by the output.

\anchor Schmidt1966
S. F. Schmidt. Application of state-space methods to navigation problems. In C. T. Leondes, editor, *Advances in Control Systems*, volume 3, pages 293–340. Academic Press, 1966. [doi:10.1016/b978-1-4831-6716-9.50011-4](https://doi.org/10.1016/b978-1-4831-6716-9.50011-4). The consider, or Schmidt-Kalman, update. No free copy found.

\anchor Schon2005
T. Schön, F. Gustafsson, and P.-J. Nordlund. Marginalized particle filters for mixed linear/nonlinear state-space models. *IEEE Transactions on Signal Processing*, 53(7):2279–2289, 2005. [doi:10.1109/tsp.2005.849151](https://doi.org/10.1109/tsp.2005.849151). Free: [preprint, archived](https://web.archive.org/web/20251013223643/https://people.isy.liu.se/rt/schon/Publications/SchonGN2004.pdf).

\anchor Seago2010
J. H. Seago and D. A. Vallado. Goodness-of-fit tests for sequential orbit determination. Paper AAS 10-149, AAS/AIAA Space Flight Mechanics Meeting, San Diego, 2010. No DOI. Equation (15) is the time-average sample autocorrelation of a filter's residuals, each divided by the root of its variance, and the text after it gives the variance of the estimate for a white series; they credit the test to \ref BarShalom2001 "Bar-Shalom et al. (2001)". Free: [PDF, the copy of the authors' employer](https://www.agi.com/getmedia/46a6e586-04c6-4696-9b3a-c2238b28dd18/Goodness-of-Fit-Tests-for-Sequential-Orbit-Determination.pdf?ext=.pdf).

\anchor Silverman1986
B. W. Silverman. *Density Estimation for Statistics and Data Analysis*. Chapman and Hall, 1986. [doi:10.1201/9781315140919](https://doi.org/10.1201/9781315140919). The DOI is the electronic edition of 2018. **Not read.** Described in [Multivariate kernel density estimation](https://en.wikipedia.org/wiki/Multivariate_kernel_density_estimation#Rule_of_thumb), with a diagonal bandwidth where the library takes the data's covariance. No free copy found.

\anchor Simandl2001
M. Šimandl, J. Královec, and P. Tichavský. Filtering, predictive, and smoothing Cramér-Rao bounds for discrete-time nonlinear dynamic systems. *Automatica*, 37(11):1703–1716, 2001. [doi:10.1016/S0005-1098(01)00136-4](https://doi.org/10.1016/S0005-1098%2801%2900136-4). **Not read.** It may treat a singular process noise, which `PosteriorCramerRaoBound` takes as given in \ref Tichavsky1998 "Tichavský et al. (1998)", Section IV, and \ref Bergman1999 "Bergman (1999)", Theorem 4.6; decisions.md [cramer-rao-bound] holds the two refusals to check against it. No free copy found.

\anchor Simon2002
D. Simon and T. L. Chia. Kalman filtering with state equality constraints. *IEEE Transactions on Aerospace and Electronic Systems*, 38(1):128–136, 2002. [doi:10.1109/7.993234](https://doi.org/10.1109/7.993234). The projection of a %Gaussian estimate onto linear equality constraints, which constrain() applies to an equality. **Not read.** As given in \ref Gupta2007 "Gupta and Hauser (2007)", §3.1. Free: [Cleveland State University](https://engagedscholarship.csuohio.edu/enece_facpub/158).

\anchor Simon2010
D. Simon and D. L. Simon. Constrained Kalman filtering via density function truncation for turbofan engine health estimation. *International Journal of Systems Science*, 41(2):159–171, 2010. [doi:10.1080/00207720903042970](https://doi.org/10.1080/00207720903042970). The truncation of a %Gaussian estimate at linear inequality constraints, one at a time, which constrain() applies to an inequality. The code was implemented from the NASA report of the same title (NASA/TM-2006-214129, 2006), eqs. (3)–(16), whose equation numbers the comments give; its eq. (11) writes \f$ e^{-t^2/2} \f$ where the error function has \f$ e^{-t^2} \f$. Free: [NASA report](https://ntrs.nasa.gov/api/citations/20060012173/downloads/20060012173.pdf).

\anchor Smidl2013
V. Šmídl and M. Gašperin. Rao-Blackwellized point mass filter for reliable state estimation. In *Proceedings of the 16th International Conference on Information Fusion*, pages 312–318, 2013. No DOI. **Not read.** Described in \ref Pocoma2023 "Pocoma et al. (2023)", §II-D. No free copy found.

\anchor Sola2017
J. Solà. Quaternion kinematics for the error-state Kalman filter. Technical report, arXiv:1711.02508, 2017. [doi:10.48550/arXiv.1711.02508](https://doi.org/10.48550/arXiv.1711.02508). §6.3, the ESKF reset, eqs. (284) to (288) and (294). Free: [arXiv](https://arxiv.org/abs/1711.02508).

\anchor Sola2018
J. Solà, J. Deray, and D. Atchuthan. A micro Lie theory for state estimation in robotics. Technical report IRI-TR-18-01, arXiv:1812.01537, 2018 (version 9, 2021). [doi:10.48550/arXiv.1812.01537](https://doi.org/10.48550/arXiv.1812.01537). Appendix B, the right Jacobian of SO(3), eq. (143). Free: [arXiv](https://arxiv.org/abs/1812.01537).

\anchor Temme1979
N. M. Temme. The asymptotic expansion of the incomplete gamma functions. *SIAM Journal on Mathematical Analysis*, 10(4):757–766, 1979. [doi:10.1137/0510071](https://doi.org/10.1137/0510071). **Not read.** Described in [DLMF §8.12](https://dlmf.nist.gov/8.12). Free: [preprint, CWI](https://ir.cwi.nl/pub/10713/10713D.pdf).

\anchor Thompson1986
I. J. Thompson and A. R. Barnett. Coulomb and Bessel functions of complex arguments and order. *Journal of Computational Physics*, 64(2):490–509, 1986. [doi:10.1016/0021-9991(86)90046-x](https://doi.org/10.1016/0021-9991%2886%2990046-x). **Not read.** Described in [Lentz's algorithm](https://en.wikipedia.org/wiki/Lentz%27s_algorithm#Thompson_and_Barnett_modification). No free copy found.

\anchor Thornton1976
C. L. Thornton. *Triangular Covariance Factorizations for Kalman Filtering*. Technical Memorandum 33-798, Jet Propulsion Laboratory, California Institute of Technology, 1976. No DOI. Section 2.4, eqs. (2.39) to (2.47), is the measurement update of \ref Carlson1973 "Carlson (1973)" on an upper-triangular root of a covariance; Section 2.5, eqs. (2.69) to (2.79), is the measurement update of \ref Bierman1977 "Bierman (1977)" on the factors of a covariance \f$ U D U^T \f$, with \f$ U \f$ unit upper triangular and \f$ D \f$ diagonal; Section 2.6 is the example of two precise measurements that the covariance update loses in single precision; Section 3.3, eqs. (3.18), (3.19), and (3.28) to (3.30), is the time update by the modified weighted Gram-Schmidt algorithm; and Appendix A.1 is the factorization. Those sections and Appendices D.1 and D.2 were read, not the whole memorandum. Free: [NTRS](https://ntrs.nasa.gov/citations/19770005172).

\anchor Tichavsky1998
P. Tichavský, C. H. Muravchik, and A. Nehorai. Posterior Cramér-Rao bounds for discrete-time nonlinear filtering. *IEEE Transactions on Signal Processing*, 46(5):1386–1396, 1998. [doi:10.1109/78.668800](https://doi.org/10.1109/78.668800). Proposition 1, eq. (21), is the recursion on the information matrix, and eqs. (34) to (36) its matrices for additive %Gaussian noise; Section IV treats a singular process noise: Proposition 2 a noiseless block that is linear, whose bound `PosteriorCramerRaoBound` computes by a smaller recursion of its own, and eq. (79) a limit for one that is not, which it refuses. Free: [PDF, SEDICI](https://sedici.unlp.edu.ar/handle/10915/122993).

\anchor Tierney1994
L. Tierney. Markov chains for exploring posterior distributions. *The Annals of Statistics*, 22(4):1701–1728, 1994. [doi:10.1214/aos/1176325750](https://doi.org/10.1214/aos/1176325750). The independence sampler: a Metropolis-Hastings chain whose proposal does not depend on the present state, accepted by the ratio of the importance weights. **Not read.** The [Metropolis-Hastings algorithm](https://en.wikipedia.org/wiki/Metropolis%E2%80%93Hastings_algorithm) is the source read. Free: [PDF, publisher](https://projecteuclid.org/journals/annals-of-statistics/volume-22/issue-4/Markov-Chains-for-Exploring-Posterior-Distributions/10.1214/aos/1176325750.pdf).

\anchor VanDerLaan2020
N. van der Laan, M. Cohen, J. Arsenault, and J. R. Forbes. The invariant Rauch-Tung-Striebel smoother. *IEEE Robotics and Automation Letters*, 5(4):5067–5074, 2020. [doi:10.1109/LRA.2020.3005132](https://doi.org/10.1109/LRA.2020.3005132). The left- and right-invariant smoothers, eqs. (10), (12), and (32)–(39), which smoothStep() is under carries::local() and carries::parent(). Read in the arXiv version: its equations, not its experiments. Free: [arXiv](https://arxiv.org/abs/2403.00075).

\anchor VanDerMerwe2000
R. van der Merwe, A. Doucet, N. de Freitas, and E. Wan. The unscented particle filter. Technical report CUED/F-INFENG/TR 380, Cambridge University Engineering Department, 2000. No DOI. A particle filter whose proposal for each particle is the posterior of an unscented Kalman filter. **Not read.** \ref Arulampalam2002 "Arulampalam et al. (2002)" describes proposals by local linearization. No free copy found.

\anchor VanDerMerwe2001
R. van der Merwe and E. A. Wan. The square-root unscented Kalman filter for state and parameter-estimation. In *Proceedings of the IEEE International Conference on Acoustics, Speech, and Signal Processing (ICASSP)*, volume 6, pages 3461–3464, 2001. [doi:10.1109/icassp.2001.940586](https://doi.org/10.1109/icassp.2001.940586). The square-root unscented Kalman filter, Algorithm 3.1: sigma points spread from the covariance's factor, eq. (17), and the propagated factor by a QR decomposition of their weighted deviations beside the process noise's factor, eq. (20), as Transform::root() and the square-root form's propagation do. The code departs in three places. A center weight joins the triangularization as a column when it is positive, and when it is negative its term is subtracted from the formed covariance, which is then factorized, where the paper updates or downdates the factor by it, eq. (21). The measurement's sigma points are spread again from the predicted factor by the measurement's own method, where the paper reuses the propagated ones, eq. (22). The update triangularizes the joint array of \ref Kaminski1971 "Kaminski, Bryson, and Schmidt (1971)", where the paper factors the innovation covariance by eqs. (24) and (25) and the posterior by the rank-one downdates of eq. (29). No free copy found.

\anchor VanLoan1978
C. F. Van Loan. Computing integrals involving the matrix exponential. *IEEE Transactions on Automatic Control*, 23(3):395–404, 1978. [doi:10.1109/tac.1978.1101743](https://doi.org/10.1109/tac.1978.1101743). The process noise of a linear time-invariant system, \f$ Q = \Phi (e^{C \Delta t})_{12} \f$ with \f$ C \f$ the block matrix of \f$ -A \f$, \f$ L Q_c L^T \f$, and \f$ A^T \f$, which linearTimeDerivative() gives. **Not read.** The block matrix was taken as decisions.md [time-derivative-models] gives it and checked against the integral it computes. Free: [Cornell technical report 77-298](https://hdl.handle.net/1813/7095).

\anchor Vasconcelos1999
N. Vasconcelos and A. Lippman. Learning mixture hierarchies. In *Advances in Neural Information Processing Systems 11 (NIPS 1998)*, pages 606–612. MIT Press, 1999. No DOI. Free: [PDF](https://proceedings.neurips.cc/paper_files/paper/1998/file/819c9fbfb075d62a16393b9fe4fcbaa5-Paper.pdf).

\anchor Viterbi1967
A. J. Viterbi. Error bounds for convolutional codes and an asymptotically optimum decoding algorithm. *IEEE Transactions on Information Theory*, 13(2):260–269, 1967. [doi:10.1109/tit.1967.1054010](https://doi.org/10.1109/tit.1967.1054010). **Not read.** Described in \ref Rabiner1989 "Rabiner (1989)", §III-B. No free copy found.

\anchor Watson2019
R. M. Watson, J. N. Gross, C. N. Taylor, and R. C. Leishman. Enabling robust state estimation through measurement error covariance adaptation. arXiv:1906.04055, 2019. [doi:10.48550/arXiv.1906.04055](https://doi.org/10.48550/arXiv.1906.04055). The M-estimator as a reweighting of the noise covariance by the loss's weight of the whitened residual, eq. 8 and Table I, which methods::mEstimator() iterates. Free: [arXiv](https://arxiv.org/abs/1906.04055).

\anchor Welford1962
B. P. Welford. Note on a method for calculating corrected sums of squares and products. *Technometrics*, 4(3):419–420, 1962. [doi:10.1080/00401706.1962.10490022](https://doi.org/10.1080/00401706.1962.10490022). **Not read.** Described in [Algorithms for calculating variance](https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance#Welford's_online_algorithm). No free copy found.
