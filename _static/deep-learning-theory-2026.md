<p class="eyebrow">Research notes · updated 11 December 2026</p>

What happened to deep learning theory after *The Principles of Deep Learning
Theory*? The most interesting development is our growing ability to describe
how a network's representations change during training, and to connect those
changes to measurable outcomes: training speed, scaling with compute, and the
usefulness of depth.

Roberts, Yaida and Hanin's book offers a particular starting point. Treat a neural
network as a system with many interacting degrees of freedom, identify a
tractable Gaussian limit, then calculate the finite-width corrections that make
the system interesting. That statistical-physics perspective remains productive,
and it connects directly to random matrix theory and free probability. At the
same time, frontier models operate in regimes where internal features move by
$O(1)$—far beyond small perturbations around initialization. This article traces
eight developments bridging the book's perturbative framework to the 2026
research frontier, paired with small reproducible PyTorch experiments.

The dates below distinguish publication venues from the first appearance of
preprints. A 2026 publication may develop work first circulated earlier. Each
result also comes with a scope: which architecture, training procedure or limit
makes its conclusions possible. The companion plots come from controlled toy
experiments run in PyTorch to illustrate the mechanisms rather than to benchmark
production language models.

<nav aria-label="Article contents">
<ol>
<li><a href="#starting-point">The book's starting point: Gaussian perturbations, <em>L/n</em> and random matrices</a></li>
<li><a href="#feature-dynamics">Following feature learning through time</a></li>
<li><a href="#depth-data-width">Depth, data and width together</a></li>
<li><a href="#parameterization">Scaling rules and modular norms that guide training</a></li>
<li><a href="#scaling-laws">Explaining scaling-law exponents</a></li>
<li><a href="#optimization">Optimization at the edge of stability</a></li>
<li><a href="#in-context">When depth helps in-context learning and serial computation</a></li>
<li><a href="#compositional">Compositional hierarchies and why depth beats fixed kernels</a></li>
<li><a href="#singular-geometry">Singular learning theory, developmental stages and geometry</a></li>
<li><a href="#reading">Reproducing the experiments &amp; what to read next</a></li>
</ol>
</nav>

<h2 id="starting-point">The book's starting point: Gaussian perturbations, <em>L/n</em> and random matrices</h2>

In the book's setting, infinitely wide networks supply a Gaussian starting
description. Finite-width corrections introduce interactions, while depth
amplifies their accumulated effect. The depth-to-width ratio controls departures
from the Gaussian description, yielding a perturbative theory of representation
learning, signal propagation and architectural inductive bias.
[The Principles of Deep Learning Theory, Cambridge University Press, 2022](https://arxiv.org/abs/2106.10165).

One distinction matters for everything that follows. A **Gaussian process**
describes a distribution over functions at initialization. A **neural tangent
kernel**, or NTK, describes how parameter changes affect predictions. They are
related objects in wide-network theory, but they answer different questions.

For a scalar-output network, the empirical NTK is

$$
K_t(x,x') = \nabla_\theta f_{\theta_t}(x)^\top
             \nabla_\theta f_{\theta_t}(x').
$$

With the summed squared loss $\mathcal{L}=\frac12\sum_j(f(x_j)-y_j)^2$ and
Euclidean gradient flow $\dot\theta=-\nabla_\theta\mathcal{L}$, the training
predictions satisfy

$$
\frac{d f_t(x_i)}{dt}
= -\sum_j K_t(x_i,x_j)\bigl(f_t(x_j)-y_j\bigr).
$$

This identity follows directly from the chain rule. Approximating $K_t$ by a
fixed $K_0$ makes the dynamics much easier to solve, but freezes internal
features. Averaging the loss over $P$ samples would add a factor of $1/P$ on the
right-hand side; a preconditioned optimizer changes the kernel governing these
dynamics.

### Small Gaussian perturbations and the four-point vertex

To go beyond the frozen infinite-width limit, Roberts, Yaida and Hanin expand
the layer-$\ell$ preactivation distribution in powers of $1/n$ around the
Gaussian fixed point. The leading non-Gaussian interaction is captured by the
connected **four-point vertex** $V^{(\ell)}$, measuring how squared preactivations
of distinct neurons become statistically correlated. Treated as a discrete
renormalization-group recursion across layers at criticality ($\chi_\parallel = 1$),
each layer adds an $O(1/n)$ non-Gaussian kick:

$$
V^{(\ell+1)} = \chi_\parallel^2\, V^{(\ell)} + \frac{1}{n_\ell}\,\mathrm{Var}\!\bigl[\phi(z)\phi(z)\bigr] + \mathcal{O}\!\left(\frac{1}{n^2}\right)
\;\overset{\chi_\parallel = 1}{\Longrightarrow}\;
\frac{V^{(L)}}{\bigl(K^{(L)}\bigr)^2} \propto \frac{L}{n}.
$$

For ReLU networks tuned to criticality ($\sigma_w^2 = 2$, $\sigma_b = 0$), the
leading constant equals $5$, predicting $V^{(\ell)}/K^2 \approx 5(\ell - 1)/n$
for small $r = (\ell - 1)/n$. When $0 < L/n \ll 1$, perturbation theory yields
an analytic $O(L/n)$ drift in the NTK ($dK_t/dt \neq 0$). When $L/n$ becomes
order one, higher cumulants accumulate and perturbative expansions around the
Gaussian limit break down.

The same aspect ratio emerges independently from **random matrix theory (RMT)**
and **free probability**. Because the input–output Jacobian of a depth-$L$
network is a product of random matrices $J = \prod_{\ell=1}^L D^{(\ell)} W^{(\ell)}$,
Pennington, Schoenholz and Ganguli used Voiculescu's free multiplicative
S-transform to show that even at criticality, i.i.d. Gaussian weights broaden
the Jacobian spectrum with depth, whereas orthogonal weights paired with smooth
saturating activations can achieve **dynamical isometry** (all singular values
concentrated near 1)
([NeurIPS 2017](https://arxiv.org/abs/1711.04735)). In the joint large-width and
large-depth limit, Hanin and Nica proved that finite-width fluctuations of deep
ReLU random-matrix products are likewise governed by $L/n$
([Commun. Math. Phys. 2020; preprint Dec 2018](https://arxiv.org/abs/1812.05994)).

We can observe the $L/n$ data collapse directly in PyTorch by measuring the
empirical cross-neuron connected four-point correlator across $M = 3{,}000$
independent critical ReLU networks per width ($n \in \{32, 64, 128, 256, 512\}$,
depths up to $L = 24$):

```python
import math, torch, torch.nn.functional as F

for n in [32, 64, 128, 256, 512]:
    M, max_L = 3000, 24
    x = torch.randn(1, n, device=device)
    x = x / x.norm() * math.sqrt(n)
    h = x.expand(M, n).clone()
    for l in range(max_L):
        std = (1.0 / math.sqrt(n)) if l == 0 else math.sqrt(2.0 / n)
        W = torch.randn(M, n, n, device=device) * std
        z = torch.bmm(W, h.unsqueeze(-1)).squeeze(-1)
        z2 = z * z
        K = z2.mean().item()
        V_norm = ((z2[:, 0::2] * z2[:, 1::2]).mean().item() - K * K) / (K * K)
        h = F.relu(z)
```

<figure class="figure">
<img src="../assets/dlt-four-point-collapse.svg" width="760" height="360" loading="lazy" alt="Empirical connected four-point vertex V^(l)/K^2 across five network widths n=32 to 512 collapsing onto a single curve versus aspect ratio r=(l-1)/n, matching the leading slope 5r at small r before curving upward.">
<figcaption class="cap">Empirical four-point vertex across \(M = 3{,}000\) critical ReLU networks per width (PyTorch, local RTX 3090). Raw depth curves (left) separate by width, then collapse onto one universal curve against \(r = (\ell - 1)/n\) (right): the small-\(r\) empirical slope (\(r \le 0.06\)) is \(5.44\) versus the leading-order prediction \(5.00\), curving upward as higher-order non-Gaussian terms grow.</figcaption>
</figure>

<h2 id="feature-dynamics">1. Following feature learning through time</h2>

**Dynamical mean-field theory (DMFT)** replaces the description of every parameter
with equations for collective quantities, including correlations of activations
and gradients across examples and training times. These quantities determine
the evolution of representations and predictions together.

Bordelon and Pehlevan derived self-consistent equations for infinite-width
networks that retain feature learning. Their analysis includes regimes where
the static NTK approximation and leading-order perturbation theory fail while
the self-consistent description remains accurate.
[Foundational work, first posted in 2022](https://arxiv.org/abs/2205.09653).

This is a useful correction to the intuition that infinite width necessarily
eliminates feature learning: the outcome depends on how the network and its
updates are scaled as width grows.

The approach has also reached transformers. Bordelon, Chaudhry and Pehlevan
analyze training limits obtained by increasing attention-head dimension, head
count or depth. These limits can have different statistical descriptions and
different learned features. Their model allows attention to change throughout
training, and they test convergence to the predicted limits numerically.
[Infinite Limits of Multi-head Transformer Dynamics, NeurIPS 2024](https://arxiv.org/abs/2405.15712).

**What advances beyond the book:** collective descriptions can follow substantial
$O(1)$ representation changes non-perturbatively. The limits and
parameterizations remain part of the claim; the equations are not an exact
simulator of any finite transformer.

<h2 id="depth-data-width">2. Depth, data and width together</h2>

A particularly direct continuation is Hanin and Zlokapa's **Gibbs Measures from
Deep Shaped Multilayer Perceptrons**, published in *Physical Review Letters* in
February 2026. It studies Bayesian posteriors in networks with specially scaled
nonlinearities using a diagrammatic, perturbative calculation.

With depth $L$, sample count $P$ and width $N$, a controlling quantity is

$$
\rho = \frac{LP}{N}.
$$

When $\rho$ tends to zero, the posteriors coincide with those of a kernel method.
When it approaches a positive value, the analysis produces data-dependent
deformations of the kernels and explicit first-order feature corrections. The
large-depth, large-width and large-data limits do not generally commute.
[Hanin and Zlokapa, PRL 136, 067301](https://doi.org/10.1103/xm8d-v66z).

The [May 2024 preprint](https://arxiv.org/abs/2405.16630) is freely available under
the title *Bayesian Inference with Deep Weakly Nonlinear Networks*. It describes
the calculation as a physics-level perturbative analysis and states its data
assumptions explicitly, including fewer training samples than input dimensions.

**What advances beyond the book:** sample count joins architecture in determining
the learning regime. This ratio is a result for the paper's shaped-network
Bayesian setting, not a universal feature-learning threshold for SGD or Adam.

<h2 id="parameterization">3. Scaling rules and modular norms that guide training</h2>

The choice of a large-network limit has practical consequences. **Maximal-update
parameterization**, usually written $\mu$P, scales initialization and training
hyperparameters with width so that feature updates remain $\Theta(1)$. It also
motivates tuning hyperparameters on smaller networks and transferring them to
larger ones. Yang and Hu's underlying feature-learning construction appeared as
a November 2020 preprint and at ICML 2021, so it predates the book's publication.
[Feature Learning in Infinite-Width Neural Networks](https://arxiv.org/abs/2011.14522).
The practical hyperparameter-transfer method was developed in
[Tensor Programs V, 2022](https://arxiv.org/abs/2203.03466).

Recent work asks how to preserve useful learning when **depth also changes**.
Consider a Pre-LayerNorm residual stream with a depth-dependent branch multiplier:

$$
h^{(\ell+1)} = h^{(\ell)} + \frac{1}{L^{\alpha}}\,\mathcal{F}_\ell\!\left(\mathrm{LN}\bigl(h^{(\ell)}\bigr);\, W^{(\ell)}\right).
$$

Without attenuation ($\alpha = 0$), residual variance accumulates linearly with
$L$. Setting $\alpha = \tfrac{1}{2}$ stabilizes initialization variance through a
diffusive limit, yet can drift deep blocks back toward lazy dynamics or disrupt
depth-wise learning-rate transfer. In **CompleteP**, Dey and colleagues study a
parameterization ($\alpha = 1$, i.e., $1/L$ residual scaling paired with matched
per-module learning-rate and AdamW scaling) that combines depth-wise
hyperparameter transfer with non-lazy learning across all layers. For models with
about 1.5 billion non-embedding parameters, the authors report 11.8% and 34.4%
FLOP savings over $\mu$P for an optimized model shape and a 179-layer model,
respectively. These estimates use fitted loss-versus-compute curves; they are not
measured wall-clock speedups.
[Don't be lazy: CompleteP enables compute-efficient deep transformers, NeurIPS 2025](https://arxiv.org/abs/2505.01618).

A closely related geometric viewpoint comes from the **modular norm** and
**modular duality**. Large and colleagues define a recursive architecture-wide
norm from atomic layer norms, proving Lipschitz gradient bounds and learning-rate
transfer across width and depth
([Scalable Optimization in the Modular Norm, NeurIPS 2024; preprint May 2024](https://arxiv.org/abs/2405.14813)).
Bernstein and Newhouse recast common optimizers (without exponential moving
averages) as exact non-Euclidean steepest descent under operator norms tailored
to each layer's role
([Old Optimizer, New Norm: An Anthology, Sep 2024](https://arxiv.org/abs/2409.20325)).
For a linear weight matrix mapping unit-RMS inputs to unit-RMS outputs, steepest
descent under the **RMS-to-RMS operator norm** yields the orthogonal polar factor
$\mathrm{msign}(G) = U V^\top$:

$$
\Delta W = \arg\min_{\Delta W}\!\left[\langle G, \Delta W\rangle + \frac{\lambda}{2}\|\Delta W\|_{\mathrm{RMS}\to\mathrm{RMS}}^2\right]
= -\frac{1}{\lambda}\sqrt{\frac{n_{\mathrm{out}}}{n_{\mathrm{in}}}}\,\mathrm{msign}(G),
$$

which can be approximated cheaply on GPUs with quintic Newton–Schulz iterations
(the spectral update behind optimizers such as **Muon**).

To see depth-and-width hyperparameter transfer in practice, we train Pre-LN
residual MLPs across four joint scales—from $(n=64, L=4)$ up to $(n=384, L=24)$—on
a nonlinear synthetic teacher task under both Standard Parameterization ($\alpha=0$)
and $\mu$P + CompleteP ($\alpha=1$):

```python
class ResBlockMLP(nn.Module):
    def __init__(self, d_in, width, depth, mode="completep"):
        super().__init__()
        self.width, self.depth, self.mode = width, depth, mode
        self.emb = nn.Linear(d_in, width, bias=False)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(width, elementwise_affine=False),
                          nn.Linear(width, width, bias=False), nn.GELU(),
                          nn.Linear(width, width, bias=False))
            for _ in range(depth)
        ])
        self.head = nn.Linear(width, 1, bias=False)
        if mode == "completep":
            nn.init.zeros_(self.head.weight)

    def forward(self, x):
        h = self.emb(x)
        gain = (1.0 / self.depth) if self.mode == "completep" else 1.0
        for blk in self.blocks:
            h = h + gain * blk(h)
        return (self.head(h) / self.width).squeeze(-1) if self.mode == "completep" else self.head(h).squeeze(-1)
```

<figure class="figure">
<img src="../assets/dlt-completep-transfer.svg" width="760" height="360" loading="lazy" alt="Validation MSE versus base learning rate across four joint width and depth scales from n=64 L=4 to n=384 L=24. Standard parameterization shifts optimal learning rate leftward by 128x and diverges at n=384 L=24, while muP plus CompleteP aligns deep scales on log2 learning rate -4 with roughly fourfold lower MSE.">
<figcaption class="cap">Joint width-and-depth learning-rate sweep on a nonlinear synthetic teacher (PyTorch AdamW, 80 steps, local RTX 3090). Under Standard Parameterization (left), the best \(\log_2(\eta)\) drifts from \(-8\) to \(-15\) and the deepest network diverges across the grid. Under \(\mu\)P + CompleteP with \(1/L\) branch scaling (right), scales \((128,8)\), \((256,16)\) and \((384,24)\) all share the same optimum at \(\log_2(\eta) = -4\) with validation MSE \(0.27\)–\(0.31\).</figcaption>
</figure>

**Why this matters:** the theory suggests concrete scaling and preconditioning
rules. The Cerebras CS-3 FLOP savings belong to CompleteP's specific transformer
experiments, and the toy plot above illustrates the mechanism on residual MLPs
rather than guaranteeing a universal speedup on every architecture.

<h2 id="scaling-laws">4. Explaining scaling-law exponents</h2>

A measured relation such as

$$
\mathcal{E}(C) \approx \mathcal{E}_{\infty} + A C^{-\alpha}
$$

summarizes how error changes with compute $C$. A mechanism should also explain
what determines $\alpha$, and when the relation changes.

In **How Feature Learning Can Improve Neural Scaling Laws**, Bordelon, Atanasov
and Pehlevan analyze a solvable model beyond the fixed-kernel regime. The outcome
depends on the target's difficulty relative to the initial kernel. For hard
targets outside its reproducing kernel Hilbert space—the function space
associated with that kernel—feature learning can improve the training-time and
compute exponents. For easier targets, the exponents need not change.
[ICLR 2025; preprint first posted in 2024](https://arxiv.org/abs/2409.17858).

**What advances beyond fitting curves:** representation learning can change the
rate at which extra compute pays off. The analytical result is established in
a simplified model, with supporting experiments on nonlinear networks. It does
not identify one universal exponent for language-model training.

<h2 id="optimization">5. Optimization at the edge of stability</h2>

For gradient descent on a positive-curvature quadratic, stability requires the
step size to be sufficiently small. Along a direction with curvature $\lambda$,
the relevant threshold is $\eta\lambda=2$.

Neural-network training often approaches this boundary:

$$
\eta\,\lambda_{\max}(H) \approx 2,
$$

where $\eta$ is the learning rate and $H$ the loss Hessian. Loss can rise during
individual steps as the parameters oscillate, even while longer-term training
makes progress. Changes in curvature can feed back on those oscillations.

**Understanding Optimization in Deep Learning with Central Flows**, by Cohen,
Damian and colleagues, develops differential equations for the time-averaged
trajectory $\bar\theta(t)$ of oscillatory optimizers. Once sharpness
$S(\theta) = \lambda_{\max}(H(\theta))$ reaches the stability boundary $2/\eta$,
the oscillation variance $\sigma^2(t) \ge 0$ acts as an implicit regularizer
steering the averaged trajectory toward flatter regions:

$$
\frac{d\bar{\theta}}{dt} = -\eta\left(\nabla \mathcal{L}(\bar{\theta}) + \frac{1}{2}\,\sigma^2(t)\,\nabla S(\bar{\theta})\right),
\qquad S(\bar{\theta}) = \frac{2}{\eta}.
$$

Their predictions capture long-term trajectories numerically and explain how
adaptive optimizers interact with local loss geometry.
[ICLR 2025 paper and illustrated explanation](https://centralflows.github.io/).

The experiment below measures the exact top Hessian eigenvalue via autograd
Hessian–vector products during full-batch GD on a 3-layer `tanh` MLP, alongside
a 5-step Newton–Schulz **Muon** comparison on anisotropic power-law regression
data:

```python
def top_hessian_eig(net, X, y, n_iter=14):
    params = list(net.parameters())
    grads = torch.autograd.grad(F.mse_loss(net(X), y), params, create_graph=True)
    v = [torch.randn_like(p) for p in params]
    v = [vi / math.sqrt(sum((u * u).sum().item() for u in v)) for vi in v]
    for _ in range(n_iter):
        gv = sum((g * vi).sum() for g, vi in zip(grads, v))
        hv = torch.autograd.grad(gv, params, retain_graph=True)
        eig = sum((hvi * vi).sum().item() for hvi, vi in zip(hv, v))
        norm = math.sqrt(sum((hvi * hvi).sum().item() for hvi in hv)) + 1e-12
        v = [hvi.detach() / norm for hvi in hv]
    return abs(eig)

def newton_schulz_msign(G, steps=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float() / (G.norm() + 1e-7)
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * (A @ A)) @ X
    return X.T if transposed else X
```

<figure class="figure">
<img src="../assets/dlt-eos-muon.svg" width="760" height="360" loading="lazy" alt="Left panel shows exact top Hessian eigenvalue during PyTorch full-batch GD rising and oscillating around 2/eta for eta=0.14 (threshold 14.3) and eta=0.22 (threshold 9.1). Right panel shows log10 MSE on anisotropic power-law data where Newton-Schulz Muon outperforms AdamW and SGD with momentum.">
<figcaption class="cap">Left: exact autograd HVP sharpness \(\lambda_{\max}(H)\) during deterministic GD on a 3-layer <code>tanh</code> MLP; both learning rates sharpen past and self-regulate near their \(2/\eta\) thresholds (\(14.3\) and \(9.1\)) while loss drops non-monotonically (\(0.98 \to 0.11\)). Right: on anisotropic data (\(\lambda_k \propto k^{-1.3}\)), 5-step Newton–Schulz Muon reaches \(0.023\) MSE versus \(0.033\) for AdamW and \(0.179\) for SGD+momentum.</figcaption>
</figure>

**Connection to effective theory:** averaging over fast oscillations exposes
slower dynamics that small-step gradient flow misses. The strongest demonstrations
concern deterministic optimization; realistic stochastic training introduces
additional noise effects, and the threshold $\eta\lambda_{\max}=2$ applies to
ordinary gradient descent rather than every preconditioned optimizer.

<h2 id="in-context">6. When depth helps in-context learning and serial computation</h2>

In-context learning adapts predictions using examples supplied in the input,
without updating model weights. Explaining which resources make it effective
requires separating width, depth, context length and training time.

Bordelon, Letey and Pehlevan do this for regression in a deep linear
self-attention model. Under isotropic or fixed-covariance task settings, their
analysis finds that depth helps only when context length is limited. When
structured covariances vary across contexts through random rotations, depth
can remain helpful even with unlimited context. Their joint asymptotic analysis
connects risk to model shape and computational resources.
[Theory of Scaling Laws for In-Context Regression, ICLR 2026; preprint first posted in October 2025](https://proceedings.iclr.cc/paper_files/paper/2026/hash/24d36eee157559e0d2549455fba28f6a-Abstract-Conference.html).

From a complementary circuit-complexity angle, Merrill and Sabharwal prove that
fixed-depth log-precision transformers sit inside the parallel complexity class
$\mathsf{TC}^0$, which limits inherently sequential state tracking unless vertical
depth grows or autoregressive **chain-of-thought** tokens supply serial
intermediate steps ([ICLR 2024; preprint Oct 2023](https://arxiv.org/abs/2310.07923)).

**Why it matters:** the benefit of depth is tied both to task covariance
structure and to sequential computational depth. Both results analyze idealized
transformer abstractions rather than full natural-language reasoning.

<h2 id="compositional">7. Compositional hierarchies and why depth beats fixed kernels</h2>

Static kernel limits (including infinite-width NTK) struggle to explain why deep
networks avoid the curse of dimensionality on natural data. A sharper answer
comes from modeling data as **hierarchically compositional**.

In **How Deep Neural Networks Learn Compositional Data: The Random Hierarchy
Model**, Cagnetta, Petrini, Tomasini, Favero and Wyart build a tree-structured
synthetic grammar of depth $L$, branching factor $s$, vocabulary size $v$, and
$m$ synonymous production rules per symbol
([Physical Review X, July 2024; preprint July 2023](https://arxiv.org/abs/2307.02129)).
Because synonyms substitute independently at every node, the space of valid
inputs grows doubly exponentially in $L$. Fixed kernels cannot learn internal
synonym invariances and require exponentially many samples, whereas deep
feature-learning networks recover local invariances layer by layer once
input–label correlations exceed sampling noise:

$$
P_{\mathrm{kernel}} \sim m^{s^L}
\qquad \text{versus} \qquad
P_{\mathrm{deep}} \sim v\, m^{s+1}
\quad (\text{or } n_c m^L \text{ under class-level hierarchy}).
$$

On the dynamical side, Abbe, Boix-Adserà and Misiakiewicz characterize how SGD
traverses compositional targets sequentially via **leap complexity** and
**saddle-to-saddle dynamics**: low-degree interactions are learned first and
unlock higher-degree leaps in stages rather than all at once
([COLT 2023; preprint Feb 2023](https://arxiv.org/abs/2302.11055)).

A small PyTorch test on a 24-dimensional compositional target
$y = 0.75\,x_0 x_1 x_2 x_3 + 0.25\,x_0 x_1$ illustrates the separation against the
exact analytical infinite-width ReLU arc-cosine NTK:

```python
def relu_ntk_gram(A, B, d=24):
    c = torch.clamp((A @ B.T) / d, -0.9999, 0.9999)
    theta = torch.acos(c)
    return (torch.sin(theta) + (math.pi - theta) * c) / math.pi + c * ((math.pi - theta) / math.pi)
```

<figure class="figure">
<img src="../assets/dlt-compositional-vs-ntk.svg" width="680" height="340" loading="lazy" alt="Test MSE versus training sample size P from 64 to 2048 on a 24-dimensional compositional target. At P=2048, the frozen ReLU NTK stalls at 0.566 MSE while a 4-layer feature-learning MLP reaches 0.029 MSE, 19.6x lower.">
<figcaption class="cap">Empirical sample complexity on a 24-D hierarchical compositional target (\(N_{\text{test}} = 1{,}500\), PyTorch). At \(P = 2{,}048\), the exact frozen analytical ReLU NTK ridge regressor stays at \(0.566\) MSE, while the shallow MLP reaches \(0.054\) and the 4-layer feature-learning MLP drops to \(0.029\) MSE (\(19.6\times\) lower than the frozen kernel).</figcaption>
</figure>

**Scope:** synthetic hierarchies and Boolean staircases isolate compositionality
cleanly; real language and image distributions mix compositional syntax with
sparse factual memorization and heavy-tailed Zipfian frequencies.

<h2 id="singular-geometry">8. Singular learning theory, developmental stages and geometry</h2>

Classical statistical asymptotics (such as BIC) assume a **regular** parameter
space with an invertible Fisher information matrix. Neural networks violate this
assumption everywhere: neuron permutations, rescaling symmetries, dead units and
low-rank bottlenecks make the parameter-to-function map highly **singular**.

In Sumio Watanabe's **Singular Learning Theory (SLT)**, algebraic geometry
(resolution of singularities) replaces the raw parameter count $d/2$ in the
Bayesian free energy with a geometric invariant—the **real log canonical
threshold (RLCT)** $\lambda$:

$$
F_n = -\ln Z_n = n\, L_n(w^*) + \lambda \ln n - (m - 1)\ln\ln n + \mathcal{O}_p(1),
\qquad \lambda_{\mathrm{singular}} \ll \frac{d}{2}.
$$

Degenerate, lower-$\lambda$ solutions occupy vastly larger local parameter volume,
inducing a geometric Occam's razor even in heavily overparameterized models. To
measure this quantity in finite neural networks, Lau, Murfet, Wei and colleagues
introduced the **Local Learning Coefficient (LLC)** $\hat\lambda(w^*)$, estimated
via localized Stochastic Gradient Langevin Dynamics (SGLD) around any checkpoint
([Quantifying Degeneracy in Singular Models via the Learning Coefficient, Aug 2023](https://arxiv.org/abs/2308.12108)):

$$
\hat{\lambda}(w^*) = n\beta\left(\mathbb{E}_{w \mid w^*,\,\gamma}\!\bigl[\hat{L}_n(w)\bigr] - \hat{L}_n(w^*)\right),
\qquad p(w \mid w^*,\gamma) \propto \exp\!\left(-n\beta \hat{L}_n(w) - \frac{\gamma}{2}\|w - w^*\|^2\right).
$$

Applied to transformers during training, tracking $\hat\lambda$ reveals discrete
**developmental stages**—plateaus punctuated by geometric reorganizations as
internal circuits form
([The Developmental Landscape of In-Context Learning, Feb 2024](https://arxiv.org/abs/2402.02364)).
This geometric perspective sits naturally alongside **neural collapse** at the
classification head (where last-layer class means converge to a symmetric simplex
equiangular tight frame) and **superposition** in intermediate layers (packing
more sparse features than ambient dimensions as nearly orthogonal directions).

We can observe a developmental LLC transition directly on the standard modular
addition grokking benchmark $(a + b) \bmod 59$ trained with AdamW and weight
decay:

```python
def estimate_llc_sgld(net, a_tr, b_tr, y_tr, n_steps=45, eps=1.5e-4, gamma=12.0, nbeta=120.0):
    w_star = [p.detach().clone() for p in net.parameters()]
    base_loss = F.cross_entropy(net(a_tr, b_tr), y_tr).item()
    w_cur = [w.clone().requires_grad_(True) for w in w_star]
    losses = []
    for s in range(n_steps):
        h = F.relu(F.linear(w_cur[0][a_tr] + w_cur[0][b_tr], w_cur[1]))
        loss = F.cross_entropy(F.linear(h, w_cur[2]), y_tr)
        if s >= 12:
            losses.append(loss.item())
        grads = torch.autograd.grad(loss, w_cur)
        with torch.no_grad():
            for w, ws, g in zip(w_cur, w_star, grads):
                w.add_(nbeta * g + gamma * (w - ws), alpha=-0.5 * eps)
                w.add_(torch.randn_like(w), alpha=math.sqrt(eps))
    return max(0.0, nbeta * (sum(losses) / len(losses) - base_loss))
```

<figure class="figure">
<img src="../assets/dlt-grokking-llc.svg" width="760" height="360" loading="lazy" alt="Left panel shows train and test accuracy on modular addition mod 59: train reaches 100 percent by step 120 while test groks from 45 percent to 99.7 percent. Right panel shows SGLD Local Learning Coefficient spiking to 102.4 during memorization and collapsing 12x to 8.5 during generalization alongside effective spectral rank falling from 59.0 to 33.0.">
<figcaption class="cap">Modular addition \((a+b)\bmod 59\) trained with AdamW (\(\text{wd} = 0.8\), PyTorch RTX 3090). At step 120 the network memorizes \(100\%\) of training pairs (\(45\%\) test) and its SGLD LLC peaks at \(102.4\). As test accuracy groks to \(99.7\%\) by step 1800, the empirical LLC collapses \(12\times\) to \(8.5\) while the effective spectral rank of the hidden weight matrix compresses from \(59.0\) to \(33.0\).</figcaption>
</figure>

**Honest limitation:** Watanabe's theorem characterizes exact Bayesian posteriors
as $n \to \infty$, whereas real training uses non-equilibrium SGD or AdamW, and
finite-step SGLD LLC estimates depend sensitively on the localization scale
$\gamma$ and inverse temperature $n\beta$. Bridging singular Bayesian geometry
with non-equilibrium optimization remains an active open problem.

<h2 id="reading">Reproducing the experiments &amp; what to read next</h2>

All five empirical SVG figures above were generated by the self-contained
companion script `code/dl_theory_experiments.py` in this repository (about 40
seconds end-to-end on a single RTX 3090, or a few minutes on CPU):

```bash
python3 code/dl_theory_experiments.py --run
```

The following map connects the questions in this post to a manageable reading path.

| If you want to understand… | Start with… | Keep track of… |
| --- | --- | --- |
| The book's perturbative starting point | [Roberts–Yaida–Hanin](https://arxiv.org/abs/2106.10165) | Criticality, $1/n$ expansion and the $L/n$ four-point vertex |
| Random matrix products &amp; isometry | [Pennington–Schoenholz–Ganguli](https://arxiv.org/abs/1711.04735) &amp; [Hanin–Nica](https://arxiv.org/abs/1812.05994) | Free S-transform at init and finite-$L/n$ Jacobian fluctuations |
| The closest Bayesian continuation | [Hanin–Zlokapa](https://doi.org/10.1103/xm8d-v66z) | Shaped nonlinearities and joint $\rho = LP/N$ limits |
| Strong feature-learning dynamics | [Bordelon–Pehlevan DMFT](https://arxiv.org/abs/2205.09653) | Parameterization and evolving collective kernels |
| Practical scaling &amp; operator norms | [CompleteP](https://arxiv.org/abs/2505.01618) &amp; [Modular Norm](https://arxiv.org/abs/2405.14813) | $1/L$ residual scaling, RMS-to-RMS norms and experimental scope |
| Why scaling exponents change | [Feature learning and scaling laws](https://arxiv.org/abs/2409.17858) | Target difficulty relative to the initial kernel |
| Oscillatory optimization | [Central flows](https://centralflows.github.io/) | Finite learning rates and deterministic versus stochastic dynamics |
| Why transformer depth helps | [In-context regression scaling](https://arxiv.org/abs/2510.01098) &amp; [CoT expressivity](https://arxiv.org/abs/2310.07923) | Task covariance, context length and $\mathsf{TC}^0$ serial depth |
| Compositional depth advantage | [Random Hierarchy Model](https://arxiv.org/abs/2307.02129) &amp; [Leap complexity](https://arxiv.org/abs/2302.11055) | Synthetic tree grammars and saddle-to-saddle training stages |
| Singular geometry &amp; grokking | [Local Learning Coefficient](https://arxiv.org/abs/2308.12108) &amp; [Developmental landscape](https://arxiv.org/abs/2402.02364) | Bayesian RLCT asymptotics versus localized SGLD diagnostics |

For a broader map, Simon and colleagues' April 2026 perspective
**[There Will Be a Scientific Theory of Deep Learning](https://arxiv.org/abs/2604.21691)**
brings together solvable models, tractable limits, macroscopic laws,
hyperparameter theories and recurring phenomena under the proposed name
*learning mechanics*. It is a research perspective and guide to open problems,
rather than a completed unified theory.

My reading of these results is that the field is making steady progress toward
quantitative explanations of the learning process. The remaining challenge is
to connect those explanations across regimes: from perturbative $L/n$ expansions
to $O(1)$ feature learning, from Bayesian singular geometry to non-equilibrium
SGD and spectral optimizers, and from simplified compositional tasks to the
representations and algorithms learned by pretrained models.

Related on this blog: the
[Random Matrices Meet Deep Learning series roadmap](rmt-deep-learning-series.html)
and the [Free Probability &amp; Deep Learning draft](free-probability-deep-learning.html)
develop the spectral tools behind several of these questions.
