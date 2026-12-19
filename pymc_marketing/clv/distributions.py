#   Copyright 2022 - 2026 The PyMC Labs Developers
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
"""Distributions for the CLV module."""

import numpy as np
import pytensor.tensor as pt
import pytensor.xtensor as ptx
from pymc.distributions.continuous import Continuous, PositiveContinuous
from pymc.distributions.dist_math import betaln, check_parameters
from pymc.distributions.distribution import Discrete
from pymc.distributions.shape_utils import rv_size_is_none
from pytensor import config, scan
from pytensor.graph import graph_replace, rewrite_graph, vectorize_graph
from pytensor.tensor.random.op import RandomVariable
from scipy.special import gammainc, gammaincinv

__all__ = [
    "BetaGeoBetaBinom",
    "BetaGeoNBD",
    "ModifiedBetaGeoNBD",
    "ParetoGGG",
    "ParetoNBD",
]


class ParetoNBDRV(RandomVariable):
    name = "pareto_nbd"
    signature = "(),(),(),(),()->(2)"
    dtype = "floatX"
    _print_name = ("ParetoNBD", "\\operatorname{ParetoNBD}")

    def __call__(self, r, alpha, s, beta, T, size=None, **kwargs):
        return super().__call__(r, alpha, s, beta, T, size=size, **kwargs)

    @classmethod
    def rng_fn(cls, rng, r, alpha, s, beta, T, size):
        if size is None:
            size = np.broadcast_shapes(
                r.shape, alpha.shape, s.shape, beta.shape, T.shape
            )

        r = np.broadcast_to(r, size)
        alpha = np.broadcast_to(alpha, size)
        s = np.broadcast_to(s, size)
        beta = np.broadcast_to(beta, size)
        T = np.broadcast_to(T, size)

        output = np.zeros(shape=size + (2,))  # noqa:RUF005

        lam = rng.gamma(shape=r, scale=1 / alpha, size=size)
        mu = rng.gamma(shape=s, scale=1 / beta, size=size)

        def sim_data(lam, mu, T):
            t = 0
            n = 0

            dropout_time = rng.exponential(scale=1 / mu)
            wait = rng.exponential(scale=1 / lam)

            final_t = min(dropout_time, T)
            while (t + wait) < final_t:
                t += wait
                n += 1
                wait = rng.exponential(scale=1 / lam)

            return np.array(
                [
                    t,
                    n,
                ],
            )

        for index in np.ndindex(*size):
            output[index] = sim_data(lam[index], mu[index], T[index])

        return output


pareto_nbd = ParetoNBDRV()


class ParetoNBD(PositiveContinuous):
    r"""Population-level distribution class for a continuous, non-contractual, Pareto/NBD process.

    It is based on Schmittlein, et al. in [2]_.

    The likelihood function is derived from equations (22) and (23) of [3]_, with terms
    rearranged for numerical stability.

    The modified expression is provided below:

    .. math::

        \begin{aligned}
        \text{if } \alpha > \beta:& \\
        \mathbb{L}(r, \alpha, s, \beta \mid x, t_x, T) &=
        \frac{\Gamma(r+x)\alpha^r\beta^s}{\Gamma(r)(\alpha +t_x)^{r+s+x}}
        \left[ \left(\frac{s}{r+s+x}\right) {}_2F_1\left(r+s+x,s+1;r+s+x+1;\frac{\alpha-\beta}{\alpha+t_x}\right) \right. \\
        &\qquad \left. + \left(\frac{r+x}{r+s+x}\right)
        \frac{{}_2F_1\left(r+s+x,s;r+s+x+1;\frac{\alpha-\beta}{\alpha+T}\right)(\alpha +t_x)^{r+s+x}}
        {(\alpha +T)^{r+s+x}} \right] \\
        \text{if } \beta \geq \alpha:& \\
        \mathbb{L}(r, \alpha, s, \beta \mid x, t_x, T) &=
        \frac{\Gamma(r+x)\alpha^r\beta^s}{\Gamma(r)(\beta +t_x)^{r+s+x}}
        \left[ \left(\frac{s}{r+s+x}\right) {}_2F_1\left(r+s+x,r+x;r+s+x+1;\frac{\beta-\alpha}{\beta+t_x}\right) \right. \\
        &\qquad \left. + \left(\frac{r+x}{r+s+x}\right)
        \frac{{}_2F_1\left(r+s+x,r+x+1;r+s+x+1;\frac{\beta-\alpha}{\beta+T}\right)(\beta +t_x)^{r+s+x}}
        {(\beta +T)^{r+s+x}} \right]
        \end{aligned}

    Notes
    -----
    Following the Fader, Hardie, Lee (2005) convention (also used by
    ``lifetimes``), the logp is the joint density of (recency, frequency)
    up to the data-dependent factor :math:`t_x^{x-1}/\Gamma(x)`: ``exp(logp)``
    is proportional to that joint density, not equal to it. Integrating
    ``exp(logp)`` over recency does not recover :math:`P(X = x)`; the
    integrand needs the :math:`t^{x-1}/\Gamma(x)` factor. Inference is
    unaffected because the factor is constant with respect to the
    parameters, as are within-family ``elpd_diff`` comparisons. Absolute
    log-likelihood and ELPD values are shifted by a data-dependent constant.


    ========  ===============================================
    Support   :math:`t_j >= 0` for :math:`j = 1, \dots, x`
    Mean      :math:`\mathbb{E}[X(t) | r, \alpha, s, \beta] = \frac{r\beta}{\alpha(s-1)}[1-(\frac{\beta}{\beta + t})^{s-1}]`
    ========  ===============================================

    References
    ----------
    .. [2] David C. Schmittlein, Donald G. Morrison and Richard Colombo.
           "Counting Your Customers: Who Are They and What Will They Do Next."
           Management Science,Vol. 33, No. 1 (Jan., 1987), pp. 1-24.

    .. [3] Fader, Peter & G. S. Hardie, Bruce (2005).
           "A Note on Deriving the Pareto/NBD Model and Related Expressions."
           http://brucehardie.com/notes/009/pareto_nbd_derivations_2005-11-05.pdf

    """  # noqa: E501

    rv_op = pareto_nbd

    @classmethod
    def dist(cls, r, alpha, s, beta, T, **kwargs):
        """Get the distribution from the parameters."""
        return super().dist([r, alpha, s, beta, T], **kwargs)

    def logp(value, r, alpha, s, beta, T):
        """Log-likelihood of the distribution."""
        t_x = value[..., 0]
        x = value[..., 1]

        rsx = r + s + x
        rx = r + x

        cond = alpha >= beta
        larger_param = pt.switch(cond, alpha, beta)
        smaller_param = pt.switch(cond, beta, alpha)
        param_diff = larger_param - smaller_param
        hyp2f1_t1_2nd_param = pt.switch(cond, s + 1, rx)
        hyp2f1_t2_2nd_param = pt.switch(cond, s, rx + 1)

        # This term is factored out of the denominator of hyp2f_t1 for numerical stability
        refactored = rsx * pt.log(larger_param + t_x)

        hyp2f1_t1 = pt.log(
            pt.hyp2f1(
                rsx, hyp2f1_t1_2nd_param, rsx + 1, param_diff / (larger_param + t_x)
            )
        )
        hyp2f1_t2 = (
            pt.log(
                pt.hyp2f1(
                    rsx, hyp2f1_t2_2nd_param, rsx + 1, param_diff / (larger_param + T)
                )
            )
            - rsx * pt.log(larger_param + T)
            + refactored
        )

        A1 = (
            pt.gammaln(rx)
            - pt.gammaln(r)
            + r * pt.log(alpha)
            + s * pt.log(beta)
            - refactored
        )
        A2 = pt.log(s) - pt.log(rsx) + hyp2f1_t1
        A3 = pt.log(rx) - pt.log(rsx) + hyp2f1_t2

        logp = A1 + pt.logaddexp(A2, A3)

        logp = pt.switch(
            pt.or_(
                pt.or_(
                    pt.lt(t_x, 0),
                    pt.lt(x, 0),
                ),
                pt.gt(t_x, T),
            ),
            -np.inf,
            logp,
        )

        return check_parameters(
            logp,
            r > 0,
            alpha > 0,
            s > 0,
            beta > 0,
            msg="r > 0, alpha > 0, s > 0, beta > 0",
        )


class BetaGeoBetaBinomRV(RandomVariable):
    name = "beta_geo_beta_binom"
    signature = "(),(),(),(),()->(2)"
    dtype = "floatX"
    _print_name = ("BetaGeoBetaBinom", "\\operatorname{BetaGeoBetaBinom}")

    def __call__(self, alpha, beta, gamma, delta, T, size=None, **kwargs):
        return super().__call__(alpha, beta, gamma, delta, T, size=size, **kwargs)

    @classmethod
    def rng_fn(cls, rng, alpha, beta, gamma, delta, T, size) -> np.ndarray:
        if size is None:
            size = np.broadcast_shapes(
                alpha.shape, beta.shape, gamma.shape, delta.shape, T.shape
            )

        alpha = np.broadcast_to(alpha, size)
        beta = np.broadcast_to(beta, size)
        gamma = np.broadcast_to(gamma, size)
        delta = np.broadcast_to(delta, size)
        T = np.broadcast_to(T, size)

        output = np.zeros(shape=(*size, 2))

        purchase_prob = rng.beta(a=alpha, b=beta, size=size)
        churn_prob = rng.beta(a=delta, b=gamma, size=size)

        def sim_data(purchase_prob, churn_prob, T):
            t_x = 0
            x = 0
            active = True
            recency = 0

            # Simulate opportunities 1, ..., T; recency stays 0 without purchases.
            while t_x < T and active:
                t_x += 1
                active = rng.binomial(1, churn_prob)
                purchase = rng.binomial(1, purchase_prob)
                if active and purchase:
                    recency = t_x
                    x += 1
            return np.array([recency, x])

        for index in np.ndindex(*size):
            output[index] = sim_data(purchase_prob[index], churn_prob[index], T[index])

        return output


beta_geo_beta_binom = BetaGeoBetaBinomRV()


class BetaGeoBetaBinom(Discrete):
    r"""Population-level distribution class for a discrete, non-contractual, Beta-Geometric/Beta-Binomial process.

    It is based on equation(5) from Fader, et al. in [1]_.

    .. math::

        \mathbb{L}(\alpha, \beta, \gamma, \delta  | x, t_x, n) &=
        \frac{B(\alpha+x,\beta+n-x)}{B(\alpha,\beta)}
        \frac{B(\gamma,\delta+n)}{B(\gamma,\delta)} \\
        &+ \sum_{i=0}^{n-t_x-1}\frac{B(\alpha+x,\beta+t_x-x+i)}{B(\alpha,\beta)} \\
        &\cdot \frac{B(\gamma+1,\delta+t_x+i)}{B(\gamma,\delta)}

    ========  ===============================================
    Support   :math:`t_j >= 0` for :math:`j = 1, \dots,x`
    Mean      :math:`\mathbb{E}[X(n) | \alpha, \beta, \gamma, \delta] =  (\frac{\alpha}{\alpha+\beta})(\frac{\delta}{\gamma-1}) \cdot{1-\frac{\Gamma(\gamma+\delta)}{\Gamma(\gamma+\delta+n)}\frac{\Gamma(1+\delta+n)}{\Gamma(1+ \delta)}}`
    ========  ===============================================

    References
    ----------
    .. [1] Fader, Peter S., Bruce G.S. Hardie, and Jen Shang (2010),
       "Customer-Base Analysis in a Discrete-Time Noncontractual Setting,"
       Marketing Science, 29 (6), 1086-1108. https://www.brucehardie.com/papers/020/fader_et_al_mksc_10.pdf

    """  # noqa: E501

    rv_op = beta_geo_beta_binom

    @classmethod
    def dist(cls, alpha, beta, gamma, delta, T, **kwargs):
        """Get the distribution from the parameters."""
        return super().dist([alpha, beta, gamma, delta, T], **kwargs)

    def logp(value, alpha, beta, gamma, delta, T):
        """Log-likelihood of the distribution."""
        t_x = pt.atleast_1d(value[..., 0])
        x = pt.atleast_1d(value[..., 1])

        for param in (t_x, x, alpha, beta, gamma, delta, T):
            if param.type.ndim > 1:
                raise NotImplementedError(
                    f"BetaGeoBetaBinom logp only implemented for vector parameters, got ndim={param.type.ndim}"
                )

        # Broadcast all the parameters so they are sequences.
        # Potentially inefficient, but otherwise ugly logic needed to unpack arguments in the scan function,
        # since sequences always precede non-sequences.
        # `x` must be broadcast too: it comes from `value`, whose length may
        # differ from the parameter batch. If it keeps a shorter length (e.g. a
        # single customer against a batch of parameter draws), `scan` truncates
        # to the shortest sequence and the logp silently computes over a
        # prefix of the data (see #2919).
        t_x, x, alpha, beta, gamma, delta, T = pt.broadcast_arrays(
            t_x, x, alpha, beta, gamma, delta, T
        )

        def logp_customer_died(t_x_i, x_i, alpha_i, beta_i, gamma_i, delta_i, T_i):
            i = pt.scalar("i", dtype=int)
            died = pt.lt(t_x_i + i, T_i)

            unnorm_logprob_customer_died_at_tx_plus_i = betaln(
                alpha_i + x_i, beta_i + t_x_i - x_i + i
            ) + betaln(gamma_i + died, delta_i + t_x_i + i)

            # Maximum prevents invalid T - t_x values from crashing logp
            i_vec = pt.arange(pt.maximum(T_i - t_x_i, 0) + 1)
            unnorm_logprob_customer_died_at_tx_plus_i_vec = vectorize_graph(
                unnorm_logprob_customer_died_at_tx_plus_i, replace={i: i_vec}
            )

            return pt.logsumexp(unnorm_logprob_customer_died_at_tx_plus_i_vec)

        unnorm_logp = scan(
            fn=logp_customer_died,
            outputs_info=[None],
            sequences=[t_x, x, alpha, beta, gamma, delta, T],
            return_updates=False,
        )

        logp = unnorm_logp - betaln(alpha, beta) - betaln(gamma, delta)

        logp = pt.switch(
            pt.or_(
                pt.or_(
                    pt.lt(t_x, 0),
                    pt.lt(x, 0),
                ),
                pt.gt(t_x, T),
            ),
            -np.inf,
            logp,
        )

        if value.ndim == 1:
            logp = pt.specify_shape(logp, 1).squeeze(0)

        return check_parameters(
            logp,
            alpha > 0,
            beta > 0,
            gamma > 0,
            delta > 0,
            msg="alpha > 0, beta > 0, gamma > 0, delta > 0",
        )


class BetaGeoNBDRV(RandomVariable):
    name = "bg_nbd"
    signature = "(),(),(),(),()->(2)"

    dtype = "floatX"
    _print_name = ("BetaGeoNBD", "\\operatorname{BetaGeoNBD}")

    def __call__(self, a, b, r, alpha, T, size=None, **kwargs):
        return super().__call__(a, b, r, alpha, T, size=size, **kwargs)

    @classmethod
    def rng_fn(cls, rng, a, b, r, alpha, T, size):
        if size is None:
            size = np.broadcast_shapes(a.shape, b.shape, r.shape, alpha.shape, T.shape)

        a = np.asarray(a)
        b = np.asarray(b)
        r = np.asarray(r)
        alpha = np.asarray(alpha)
        T = np.asarray(T)

        if size == ():
            size = np.broadcast_shapes(a.shape, b.shape, r.shape, alpha.shape, T.shape)

        a = np.broadcast_to(a, size)
        b = np.broadcast_to(b, size)
        r = np.broadcast_to(r, size)
        alpha = np.broadcast_to(alpha, size)
        T = np.broadcast_to(T, size)

        lam = rng.gamma(shape=r, scale=1 / alpha, size=size)
        p = rng.beta(a=a, b=b, size=size)

        # rng.geometric requires p in (0, 1], but Beta can underflow to 0.0
        p_safe = np.clip(p, np.finfo(np.float64).tiny, 1.0)

        # Exact sampling identity for the BG/NBD process: the purchase count is
        # X = min(K, N_T), where K ~ Geometric(p) is the churn-limited count
        # and N_T ~ Poisson(lam * T) the time-limited one. The recency is the
        # arrival time of the X-th purchase, which is:
        #   * churn-limited (K <= N_T): an Erlang(K, lam) truncated to [0, T),
        #     sampled exactly by inverse CDF
        #   * time-limited (K > N_T): the maximum of N_T Uniform(0, T) order
        #     statistics, i.e. T * Beta(N_T, 1)
        #   * X == 0 implies recency == 0
        K = rng.geometric(p_safe, size=size)
        N_T = rng.poisson(lam * T, size=size)
        X = np.minimum(K, N_T)

        u = rng.random(size=size)
        recency = np.zeros(size, dtype=np.float64)

        churn_limited = (K <= N_T) & (X > 0)
        if np.any(churn_limited):
            K_churn = np.maximum(K[churn_limited], 1)
            cdf_T = gammainc(K_churn, (lam * T)[churn_limited])
            recency[churn_limited] = (
                gammaincinv(K_churn, u[churn_limited] * cdf_T) / lam[churn_limited]
            )

        time_limited = (K > N_T) & (X > 0)
        if np.any(time_limited):
            recency[time_limited] = T[time_limited] * rng.beta(
                np.maximum(N_T[time_limited], 1), 1.0
            )

        return np.stack([recency, X], axis=-1)


bg_nbd = BetaGeoNBDRV()


class BetaGeoNBD(PositiveContinuous):
    r"""Population-level distribution class for a discrete, non-contractual, Beta-Geometric/Negative-Binomial process.

    Based on Fader, et al. in [1]_, [2]_ and enhancements for numerical stability in [3]_.

    .. math::

        \begin{aligned}
        \mathbb{LL}(r, \alpha, a, b \mid x, t_x, T) &=
        D_1 + D_2 + \ln(C_3 + \delta_{x>0} C_4) \text{, where:} \\
        D_1 &= \ln \left[ \Gamma(r+x) \right] - \ln \left[ \Gamma(r) \right] + \ln \left[ \Gamma(a+b) \right] + \ln \left[ \Gamma(b+x) \right] \\
        D_2 &= r \ln(\alpha) - (r+x) \ln(\alpha + t_x) \\
        C_3 &= \left(\frac{\alpha + t_x}{\alpha + T} \right)^{r+x} \\
        C_4 &= \left(\frac{a}{b+x-1} \right)
        \end{aligned}

    ========  ===============================================
    Support   :math:`t_j >= 0` for :math:`j = 1, \dots,x`
    Mean      :math:`\mathbb{E}[X(n) | r, \alpha, a, b] = \frac{a+b-1}{a-1} \left[ 1 - \left(\frac{\alpha}{\alpha + T}\right)^r {}_2F_1\left(r,b;a+b-1;\frac{t}{\alpha + t}\right) \right]`
    ========  ===============================================

    Notes
    -----
    Following the Fader, Hardie, Lee (2005) convention (also used by
    ``lifetimes``), the logp is the joint density of (recency, frequency)
    up to the data-dependent factor :math:`t_x^{x-1}/\Gamma(x)`: ``exp(logp)``
    is proportional to that joint density, not equal to it. Integrating
    ``exp(logp)`` over recency does not recover :math:`P(X = x)`; the
    integrand needs the :math:`t^{x-1}/\Gamma(x)` factor. Inference is
    unaffected because the factor is constant with respect to the
    parameters, as are within-family ``elpd_diff`` comparisons. Absolute
    log-likelihood and ELPD values are shifted by a data-dependent constant.


    References
    ----------
    .. [1] Fader, Peter S., Bruce G.S. Hardie, and Jen Shang (2010),
       "Counting Your Customers" the Easy Way: An Alternative to the Pareto/NBD Model
       Marketing Science, 24 (Spring), 275-284

    .. [2] Implementing the BG/NBD Model for Customer Base Analysis in Excel http://brucehardie.com/notes/004/bgnbd_spreadsheet_note.pdf
    .. [3] Overcoming the BG/NBD Model's #NUM! Error Problem https://brucehardie.com/notes/027/bgnbd_num_error.pdf

    """  # noqa: E501

    rv_op = bg_nbd

    @classmethod
    def dist(cls, a, b, r, alpha, T, **kwargs):
        """Get the distribution from the parameters."""
        return super().dist([a, b, r, alpha, T], **kwargs)

    def logp(value, a, b, r, alpha, T):
        """Log-likelihood of the distribution."""
        t_x = pt.atleast_1d(value[..., 0])
        x = pt.atleast_1d(value[..., 1])

        for param in (t_x, x, a, b, r, alpha, T):
            if param.type.ndim > 1:
                raise NotImplementedError(
                    f"BetaGeoNBD logp only implemented for vector parameters, got ndim={param.type.ndim}"
                )

        x_non_zero = x > 0

        d1 = (
            pt.gammaln(r + x)
            - pt.gammaln(r)
            + pt.gammaln(a + b)
            + pt.gammaln(b + x)
            - pt.gammaln(b)
            - pt.gammaln(a + b + x)
        )

        d2 = r * pt.log(alpha) - (r + x) * pt.log(alpha + t_x)
        c3 = ((alpha + t_x) / (alpha + T)) ** (r + x)
        c4 = a / (b + x - 1)

        logp = d1 + d2 + pt.log(c3 + pt.switch(x_non_zero, c4, 0))

        logp = pt.switch(
            pt.or_(
                pt.or_(
                    pt.lt(t_x, 0),
                    pt.lt(x, 0),
                ),
                pt.gt(t_x, T),
            ),
            -np.inf,
            logp,
        )

        return check_parameters(
            logp,
            a > 0,
            b > 0,
            alpha > 0,
            r > 0,
            msg="a > 0, b > 0, alpha > 0, r > 0",
        )


class ModifiedBetaGeoNBDRV(RandomVariable):
    name = "mbg_nbd"
    signature = "(),(),(),(),()->(2)"

    dtype = "floatX"
    _print_name = ("ModifiedBetaGeoNBD", "\\operatorname{ModifiedBetaGeoNBD}")

    def __call__(self, a, b, r, alpha, T, size=None, **kwargs):
        return super().__call__(a, b, r, alpha, T, size=size, **kwargs)

    @classmethod
    def rng_fn(cls, rng, a, b, r, alpha, T, size):
        if size is None:
            size = np.broadcast_shapes(a.shape, b.shape, r.shape, alpha.shape, T.shape)

        a = np.asarray(a)
        b = np.asarray(b)
        r = np.asarray(r)
        alpha = np.asarray(alpha)
        T = np.asarray(T)

        if size == ():
            size = np.broadcast_shapes(a.shape, b.shape, r.shape, alpha.shape, T.shape)

        a = np.broadcast_to(a, size)
        b = np.broadcast_to(b, size)
        r = np.broadcast_to(r, size)
        alpha = np.broadcast_to(alpha, size)
        T = np.broadcast_to(T, size)

        output = np.zeros(shape=size + (2,))  # noqa:RUF005

        lam = rng.gamma(shape=r, scale=1 / alpha, size=size)
        p = rng.beta(a=a, b=b, size=size)

        def sim_data(lam, p, T):
            t = 0  # recency
            n = 0  # frequency

            churn = (
                rng.random() < p
            )  # MBG/NBD customer active with probability p at time 0
            wait = rng.exponential(scale=1 / lam)

            while t + wait < T and not churn:
                churn = rng.random() < p
                n += 1
                t += wait
                wait = rng.exponential(scale=1 / lam)

            return np.array([t, n])

        for index in np.ndindex(*size):
            output[index] = sim_data(lam[index], p[index], T[index])

        return output


mbg_nbd = ModifiedBetaGeoNBDRV()


class ModifiedBetaGeoNBD(PositiveContinuous):
    r"""Population-level distribution for a discrete, non-contractual Modified-Beta-Geometric/Negative-Binomial process.

    In MBG/NBD, a customer may drop out at time zero. This is in contrast with the BG/NBD model,
    which assumes all non-repeat customers are still active.
    Based on Batislam, et al. in [1]_, and Wagner & Hopper in [2]_ .

    .. math::

        \begin{aligned}
        \mathbb{LL}(a, b, \alpha, r \mid x, t_x, T) &= \ln \left[
        A_1 \cdot A_2 \cdot (A_3 + \delta_{x>0} A_4) \right] \text{, where:} \\
        A_1 &= \frac{\Gamma(r+x) \alpha^r}{\Gamma(r)} \\
        A_2 &= \frac{\Gamma(a+b) \Gamma(b+x+1)}{\Gamma(b) \Gamma(a+b+x+1)} \\
        A_3 &= \left( \frac{1}{\alpha + T} \right)^{r+x} \\
        A_4 &= \left( \frac{a}{b+x} \right) \left( \frac{1}{\alpha + t_x} \right)^{r+x}
        \end{aligned}

    ========  ===============================================
    Support   :math:`t_j >= 0` for :math:`j = 1, \dots,x`
    Mean      :math:`\mathbb{E}[X(n) | r, \alpha, a, b] = \frac{a+b-1}{a-1} \left[ 1 - \left(\frac{\alpha}{\alpha + T}\right)^r {}_2F_1\left(r,b;a+b-1;\frac{t}{\alpha + t}\right) \right]`
    ========  ===============================================

    Notes
    -----
    Following the Fader, Hardie, Lee (2005) convention (also used by
    ``lifetimes``), the logp is the joint density of (recency, frequency)
    up to the data-dependent factor :math:`t_x^{x-1}/\Gamma(x)`: ``exp(logp)``
    is proportional to that joint density, not equal to it. Integrating
    ``exp(logp)`` over recency does not recover :math:`P(X = x)`; the
    integrand needs the :math:`t^{x-1}/\Gamma(x)` factor. Inference is
    unaffected because the factor is constant with respect to the
    parameters, as are within-family ``elpd_diff`` comparisons. Absolute
    log-likelihood and ELPD values are shifted by a data-dependent constant.


    References
    ----------
    .. [1] Batislam, E.P., M. Denizel, A. Filiztekin (2007),
       "Empirical validation and comparison of models for customer base
       analysis,"
       International Journal of Research in Marketing, 24 (3), 201-209.
    .. [2] Wagner, U. and Hoppe D. (2008), "Erratum on the MBG/NBD Model,"
       International Journal of Research in Marketing, 25 (3), 225-226.
    """  # noqa: E501

    rv_op = mbg_nbd

    @classmethod
    def dist(cls, a, b, r, alpha, T, **kwargs):
        """Get the distribution from the parameters."""
        return super().dist([a, b, r, alpha, T], **kwargs)

    def logp(value, a, b, r, alpha, T):
        """Log-likelihood of the distribution."""
        t_x = pt.atleast_1d(value[..., 0])
        x = pt.atleast_1d(value[..., 1])

        for param in (t_x, x, a, b, r, alpha, T):
            if param.type.ndim > 1:
                raise NotImplementedError(
                    f"ModifiedBetaGeoNBD logp only implemented for vector parameters, got ndim={param.type.ndim}"
                )

        a1 = pt.gammaln(r + x) - pt.gammaln(r) + r * pt.log(alpha)
        a2 = (
            pt.gammaln(a + b)
            + pt.gammaln(b + x + 1)
            - pt.gammaln(b)
            - pt.gammaln(a + b + x + 1)
        )
        a3 = -(r + x) * pt.log(alpha + T)
        a4 = (
            pt.log(a)
            - pt.log(b + x)
            + (r + x) * (pt.log(alpha + T) - pt.log(alpha + t_x))
        )

        logp = a1 + a2 + a3 + pt.logaddexp(a4, 0)

        logp = pt.switch(
            pt.or_(
                pt.or_(
                    pt.lt(t_x, 0),
                    pt.lt(x, 0),
                ),
                pt.gt(t_x, T),
            ),
            -np.inf,
            logp,
        )

        return check_parameters(
            logp,
            a > 0,
            b > 0,
            alpha > 0,
            r > 0,
            msg="a > 0, b > 0, alpha > 0, r > 0",
        )


class ShiftedBetaGeometricRV(RandomVariable):
    name = "sbg"
    signature = "(),()->()"

    dtype = "int64"
    _print_name = ("ShiftedBetaGeometric", "\\operatorname{ShiftedBetaGeometric}")

    @classmethod
    def rng_fn(cls, rng, alpha, beta, size):
        if size is None:
            size = np.broadcast_shapes(alpha.shape, beta.shape)

        alpha = np.broadcast_to(alpha, size)
        beta = np.broadcast_to(beta, size)

        p_samples = rng.beta(a=alpha, b=beta, size=size)

        # prevent log(0) by clipping small p samples
        p = np.clip(p_samples, 1e-100, 1)
        # TODO: Consider returning np.float64 types instead of np.int64
        #       See relevant PR comment: https://github.com/pymc-labs/pymc-marketing/pull/2010#discussion_r2444116986
        return rng.geometric(p, size=size)


sbg = ShiftedBetaGeometricRV()


class ShiftedBetaGeometric(Discrete):
    r"""Shifted Beta-Geometric distribution.

    This mixture distribution extends the Geometric distribution to support heterogeneity across observations.

    Hardie and Fader describe this distribution with the following PMF and survival functions in [1]_:

    .. math::
        \begin{aligned}
        \mathbb{P}(T=t \mid \alpha,\beta) &= \frac{B(\alpha+1,\beta+t-1)}{B(\alpha,\beta)}, \quad t=1,2,\dots \\
        \mathbb{S}(t \mid \alpha,\beta) &= \frac{B(\alpha,\beta+t)}{B(\alpha,\beta)}, \quad t=1,2,\dots
        \end{aligned}

    ========  ===============================================
    Support   :math:`t \in \mathbb{N}_{>0}`
    ========  ===============================================

    Parameters
    ----------
    alpha : tensor_like of float
        Scale parameter (alpha > 0).
    beta : tensor_like of float
        Scale parameter (beta > 0).

    References
    ----------
    .. [1] Fader, P. S., & Hardie, B. G. (2007). How to project customer retention.
           Journal of Interactive Marketing, 21(1), 76-90.
           https://faculty.wharton.upenn.edu/wp-content/uploads/2012/04/Fader_hardie_jim_07.pdf
    """

    rv_op = sbg

    @classmethod
    def dist(cls, alpha, beta, *args, **kwargs):
        alpha = pt.as_tensor_variable(alpha)
        beta = pt.as_tensor_variable(beta)

        return super().dist([alpha, beta], *args, **kwargs)

    def logp(value, alpha, beta):
        """From Expression (5) on p.6 of Fader & Hardie (2007)."""
        logp = betaln(alpha + 1, beta + value - 1) - betaln(alpha, beta)

        logp = pt.switch(
            pt.or_(
                pt.lt(value, 1),
                pt.or_(
                    alpha <= 0,
                    beta <= 0,
                ),
            ),
            -np.inf,
            logp,
        )

        return check_parameters(
            logp,
            alpha > 0,
            beta > 0,
            msg="alpha > 0, beta > 0",
        )

    def logcdf(value, alpha, beta):
        """Adapted from Expression (6) on p.6 of Fader & Hardie (2007)."""
        # survival function from paper
        logS = (
            pt.gammaln(beta + value)
            - pt.gammaln(beta)
            + pt.gammaln(alpha + beta)
            - pt.gammaln(alpha + beta + value)
        )
        return pt.log1mexp(logS)

    def support_point(rv, size, alpha, beta):
        """Calculate a reasonable starting point for sampling.

        For the Shifted Beta-Geometric distribution, we use a point estimate based on
        the expected value of the mixture components.
        """
        geo_mean = pt.ceil(
            pt.reciprocal(
                alpha / (alpha + beta)  # expected value of the beta distribution
            )  # expected value of the geometric distribution
        )
        if not rv_size_is_none(size):
            geo_mean = pt.full(size, geo_mean)
        return geo_mean


class ParetoGGGRV(RandomVariable):
    name = "pareto_ggg"
    signature = "(),(),(),()->(3)"
    dtype = "floatX"
    _print_name = ("ParetoGGG", "\\operatorname{ParetoGGG}")

    def __call__(self, k, lam, mu, T, size=None, **kwargs):
        return super().__call__(k, lam, mu, T, size=size, **kwargs)

    @classmethod
    def rng_fn(cls, rng, k, lam, mu, T, size):
        if size is None:
            size = np.broadcast_shapes(k.shape, lam.shape, mu.shape, T.shape)

        k = np.broadcast_to(k, size)
        lam = np.broadcast_to(lam, size)
        mu = np.broadcast_to(mu, size)
        T = np.broadcast_to(T, size)

        output = np.zeros(shape=size + (3,))  # noqa:RUF005

        def sim_data(k, lam, mu, T):
            t = 0.0
            n = 0
            litt = 0.0

            final_t = min(rng.exponential(scale=1 / mu), T)
            wait = rng.gamma(shape=k, scale=1 / (k * lam))
            while (t + wait) < final_t:
                t += wait
                n += 1
                litt += np.log(wait)
                wait = rng.gamma(shape=k, scale=1 / (k * lam))

            return np.array([t, n, litt])

        for index in np.ndindex(*size):
            output[index] = sim_data(k[index], lam[index], mu[index], T[index])

        return output


pareto_ggg = ParetoGGGRV()


class ParetoGGG(Continuous):
    r"""Individual-level distribution class for a continuous, non-contractual, Pareto/GGG process.

    It is based on Platzer and Reutterer in [1]_. While alive, a customer's
    intertransaction times are :math:`\text{Gamma}(k, k\lambda)` distributed, with
    mean :math:`1/\lambda` and regularity :math:`k`. The customer's lifetime is
    :math:`\text{Exponential}(\mu)` distributed. For :math:`k = 1` this is the
    individual-level Pareto/NBD process.

    The value has three entries: the time of the last purchase :math:`t_x`, the number
    of repeat purchases :math:`x`, and the sum of the logarithms of the :math:`x`
    intertransaction times, :math:`\ell = \sum_{j=1}^{x} \log \Delta t_j`.

    Integrating over the unobserved lifetime gives the likelihood in closed form.
    With :math:`c = k\lambda / (k\lambda + \mu)` and :math:`Q` the regularized upper
    incomplete gamma function:

    .. math::

        \begin{aligned}
        \mathbb{L}(k, \lambda, \mu \mid x, t_x, \ell, T) &=
        \frac{(k\lambda)^{kx}}{\Gamma(k)^x} e^{(k-1)\ell - (k\lambda + \mu) t_x} \\
        &\quad \times \left[ 1 - c^k + c^k \, Q\left(k, (k\lambda + \mu)(T - t_x)\right) \right]
        \end{aligned}

    ========  ========================================    ========  ===============================================

    Parameters
    ----------
    k : tensor_like of float
        Regularity of the purchase process (:math:`k > 0`).
    lam : tensor_like of float
        Purchase rate while alive (:math:`\lambda > 0`).
    mu : tensor_like of float
        Dropout rate (:math:`\mu > 0`).
    T : tensor_like of float
        Length of the observation period.

    References
    ----------
    .. [1] Platzer, Michael, and Thomas Reutterer (2016).
           "Ticking Away the Moments: Timing Regularity Helps to Better Predict
           Customer Activity." Marketing Science, 35(5), 779-799.
           https://doi.org/10.1287/mksc.2015.0963

    """

    rv_op = pareto_ggg

    @classmethod
    def dist(cls, k, lam, mu, T, **kwargs):
        """Get the distribution from the parameters."""
        # Python scalars become float32 constants when they fit, and gammaln and
        # gammaincc would then be evaluated in single precision.
        k, lam, mu, T = (
            pt.cast(pt.as_tensor_variable(param), config.floatX)
            for param in (k, lam, mu, T)
        )
        return super().dist([k, lam, mu, T], **kwargs)

    def logp(value, k, lam, mu, T):
        """Log-likelihood of the distribution."""
        checks = (k > 0, lam > 0, mu > 0)
        # The likelihood of one customer is computed with xtensor ops on scalars,
        # and then vectorized over the batch axes, which broadcast as in numpy.
        # xtensor broadcasts by dim name instead, and would not broadcast the
        # length-1 axes that the random variable op pads scalar parameters to.
        tensors = (value[..., 0], value[..., 1], value[..., 2], k, lam, mu, T)
        scalars = [pt.tensor(dtype=tensor.dtype, shape=()) for tensor in tensors]
        t_x, x, litt, k, lam, mu, T = (ptx.as_xtensor(s) for s in scalars)

        a = T - t_x
        kl = k * lam

        log_itt = (
            k * x * ptx.math.log(kl)
            - x * ptx.math.gammaln(k)
            + (k - 1) * litt
            - (kl + mu) * t_x
        )

        log_c = -ptx.math.log1p(mu / kl)
        log_1m_ck = ptx.math.log1mexp(k * log_c)

        # Q(k, z) underflows for z >> k, and so does its gradient with respect to k.
        # Where a Chernoff bound puts log Q below the cutoff, drop the term and
        # evaluate gammaincc at a harmless point; the same goes for the removable
        # case a = 0. The cutoff stays clear of the smallest float of the precision
        # in use: exp(-708) in double and exp(-87) in single precision.
        cutoff = 600.0 if config.floatX == "float64" else 60.0
        zero = a <= 0
        z = ptx.math.where(zero, 1.0, (kl + mu) * a)
        tiny = (z > k) & (z - k - k * ptx.math.log(z / k) > cutoff)
        log_q = ptx.math.log(ptx.math.gammaincc(k, ptx.math.where(tiny, k, z)))
        # pytensor.xtensor has no logaddexp, so pt.logaddexp is applied to the
        # operands as tensors. A max shift written out by hand would be rewritten
        # differently and change the gradient in the last bits.
        log_sum = pt.logaddexp(log_1m_ck.values, (k * log_c + log_q).values)
        log_bracket = ptx.math.where(
            zero, 0.0, ptx.math.where(tiny, log_1m_ck, ptx.as_xtensor(log_sum))
        )

        logp = log_itt + log_bracket

        logp = ptx.math.where((t_x < 0) | (x < 0) | (t_x > T), -np.inf, logp)

        # Lower to tensor ops in place, as pm.logp returns the graph unlowered and
        # pytensor.grad cannot differentiate xtensor ops, then vectorize.
        # vectorize_graph may wrap pt.logaddexp in a Blockwise loop, which changes
        # logp and its gradient in the last bits, so pt.logaddexp is applied anew to
        # the vectorized operands.
        logp = rewrite_graph(logp.values, include=("lower_xtensor",), clone=False)
        logp, log_sum = vectorize_graph(
            [logp, log_sum], dict(zip(scalars, tensors, strict=True))
        )
        logp = graph_replace(logp, {log_sum: pt.logaddexp(*log_sum.owner.inputs)})

        return check_parameters(logp, *checks, msg="k > 0, lam > 0, mu > 0")


class CensoredShiftedBetaGeometricRV(RandomVariable):
    name = "censored_sbg"
    signature = "(),(),(),()->()"

    dtype = "int64"
    _print_name = (
        "CensoredShiftedBetaGeometric",
        "\\operatorname{CensoredShiftedBetaGeometric}",
    )

    @classmethod
    def rng_fn(cls, rng, alpha, beta, T, weights, size):
        # ``weights`` only scale the log-likelihood; a draw is one customer's recency.
        if size is None:
            size = np.broadcast_shapes(alpha.shape, beta.shape, T.shape, weights.shape)

        alpha = np.broadcast_to(alpha, size)
        beta = np.broadcast_to(beta, size)
        T = np.broadcast_to(T, size)

        p = np.clip(rng.beta(a=alpha, b=beta, size=size), 1e-100, 1)
        return np.minimum(rng.geometric(p, size=size), T).astype("int64")


censored_sbg = CensoredShiftedBetaGeometricRV()


class CensoredShiftedBetaGeometric(Discrete):
    r"""Right-censored, count-weighted Shifted Beta-Geometric distribution.

    This is the likelihood row of :class:`~pymc_marketing.clv.ShiftedBetaGeoModel`.
    A customer observed for ``T`` periods either churned at period ``t < T`` or was
    still active at the end of the observation window, which is recorded as
    ``t = T`` and right-censored:

    .. math::
        \begin{aligned}
        \mathbb{P}(T=t \mid \alpha,\beta) &= \frac{B(\alpha+1,\beta+t-1)}{B(\alpha,\beta)},
            \quad t = 1, \dots, T-1 \\
        \mathbb{P}(X \geq T \mid \alpha,\beta) &= S(T-1) = \frac{B(\alpha,\beta+T-1)}{B(\alpha,\beta)}
        \end{aligned}

    which is exactly what ``pm.Censored(ShiftedBetaGeometric, upper=T)`` evaluates.
    The log-probability of each row is multiplied by ``weights`` so that one row can
    stand for every customer sharing the same ``(alpha, beta, T, value)``; the
    posterior is identical to the customer-level model.

    ========  ===============================================
    Support   :math:`t \in \{1, \dots, T\}`
    ========  ===============================================

    Parameters
    ----------
    alpha : tensor_like of float
        Shape parameter of the dropout Beta distribution (alpha > 0).
    beta : tensor_like of float
        Shape parameter of the dropout Beta distribution (beta > 0).
    T : tensor_like of int
        Number of observed periods; values equal to ``T`` are right-censored.
    weights : tensor_like of float, optional
        Multiplier of each row's log-probability (default 1). Random draws ignore it.

    References
    ----------
    .. [1] Fader, P. S., & Hardie, B. G. (2007). How to project customer retention.
           Journal of Interactive Marketing, 21(1), 76-90.
           https://faculty.wharton.upenn.edu/wp-content/uploads/2012/04/Fader_hardie_jim_07.pdf
    """

    rv_op = censored_sbg

    @classmethod
    def dist(cls, alpha, beta, T, weights=None, *args, **kwargs):
        alpha = pt.as_tensor_variable(alpha)
        beta = pt.as_tensor_variable(beta)
        T = pt.as_tensor_variable(T)
        weights = pt.as_tensor_variable(
            1.0 if weights is None else weights, dtype="float64"
        )
        return super().dist([alpha, beta, T, weights], *args, **kwargs)

    def logp(value, alpha, beta, T, weights):
        """Weighted log-probability; Expressions (5) and (6) of Fader & Hardie (2007)."""
        log_norm = betaln(alpha, beta)
        log_pmf = betaln(alpha + 1, beta + value - 1) - log_norm
        log_sf = betaln(alpha, beta + T - 1) - log_norm

        logp = pt.switch(pt.lt(value, T), log_pmf, log_sf)
        logp = pt.switch(
            pt.or_(pt.lt(value, 1), pt.gt(value, T)),
            -np.inf,
            logp,
        )

        return check_parameters(
            weights * logp,
            alpha > 0,
            beta > 0,
            msg="alpha > 0, beta > 0",
        )
