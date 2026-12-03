---
title: Why RL makes LLMs less creative: it's the direction of the KL divergence.
date: 2026-12-03
summary: Higher pass@1, lower pass@k. An information-theoretic look at entropy collapse, and how to fix it.
---

## 1. Introduction

We know that RL fine tuning of LLMs undergoes something called entropy collapse, which is that models start preferring certain responses over diverse ones... that is they are not able to generate a variety of solutions for problems and end up only repeating a few solutions, the diversity in solutions collapses. This also has connection with the observed result of improvement in pass@1 over the base models but a decrease in the pass@k compared to base models ([Yue et al., 2025](https://arxiv.org/abs/2504.13837))[^yue]. This type of entropy collapse is far more pronounced in RL fine tuning than in SFT or pretraining ([Kirk et al., 2024](https://arxiv.org/abs/2310.06452); [Li et al., 2025](https://arxiv.org/abs/2408.16673))[^kirk][^lizhen]. In this blog I would like to discuss, based on many papers that I have read, as to why the entropy collapse happens in RL from an information-theoretic perspective and what might we do to mitigate it.

## 2. Two directions of KL

### 2.1 What KL divergence measures

To understand the entropy collapse, we must first understand how loss functions of SFT and RL can be viewed as minimizing a KL divergence.

KL divergence is the relative entropy between two distributions. Think of it as some sort of distance between two distributions which tells us how far apart (or different) these distributions are from each other. For two distributions $p$ and $q$, the KL divergence is given by the formula:

$$
D_{\mathrm{KL}}(p\,\|\,q)=\sum_x p(x)\log\frac{p(x)}{q(x)}=\mathbb{E}_{x\sim p}\left[\log\frac{p(x)}{q(x)}\right]
$$

It is always $\ge 0$, and equals $0$ only when $p=q$.

Notice that, $D_{\mathrm{KL}}(p\|q)$ is different from $D_{\mathrm{KL}}(q\|p)$, this means that calling it distance would be a little sloppy as it is asymmetric, that is:

$$
D_{\mathrm{KL}}(p\,\|\,q)\neq D_{\mathrm{KL}}(q\,\|\,p)
$$

### 2.2 SFT and pretraining minimize forward KL

Generally, when we try to learn something in deep learning, we try to approximate the probability distribution using our models. In LLMs we try to approximate the distribution of natural language. In robotics we try to approximate the distribution over actions given states, and so on. Many objectives can be shown to simply be minimizing the KL divergence between two distributions.

For example, in SFT, or pretraining, we use the cross entropy loss, where we try to approximate the distribution of natural language (say $p$) given by the data consisting of trillions of tokens, with a neural network that is our LLM (say $q$) and we try to make sure that $q$ is very similar to $p$. The ideal choice here is using KL divergence, and that's what we do.

Let's say our loss is $D_{\mathrm{KL}}(p\,\|\,q)$, then:

$$
D_{\mathrm{KL}}(p\,\|\,q)=\sum_x p(x)\log\frac{p(x)}{q(x)}=\sum_x p(x)\log p(x)-\sum_x p(x)\log q(x)=-H(p)+H(p,q)
$$

This is the negative entropy of $p$ plus the cross-entropy between $p$ and $q$.

Notice here that $p$ is the distribution of natural language that we do not know, we only control $q$, that is our LLM. So we can drop the first term (negative entropy of $p$, as it does not depend on $q$) and then just try to minimize the second term containing $q$. Notice that this is exactly the cross entropy loss we use in SFT. We use only the $-\log q$ term, but since the samples that is our data comes from the underlying distribution of language $p$, when we sum the losses from every token, means basically taking an expectation over $p$, that is: $\mathbb{E}_{x\sim p}[-\log q(x)]=H(p,q)$ which is exactly the cross entropy loss. Hence, pretraining and SFT, are minimizing the KL divergence between $p$ and $q$. Note that when using finite data for our training, we are minimizing the KL to empirical data distribution $\hat p$ and not the true language distribution $p$, but for simplicity I am assuming it to be $p$.

### 2.3 KL-regularized RL minimizes reverse KL

Now let's talk about RL:

In RL, it is tricky, because it is not exactly clear how the policy is approximating a distribution. All we are given is state, actions, rewards and we have to train a policy that maximizes the rewards. For RL the standard objective is this:

$$
\max_{\pi}\;\mathbb{E}_{x\sim\mathcal{D},\;y\sim\pi(\cdot\mid x)}\big[r(x,y)\big]-\beta\,\mathbb{E}_{x\sim\mathcal{D}}\Big[D_{\mathrm{KL}}\big(\pi(\cdot\mid x)\,\|\,\pi_{\text{ref}}(\cdot\mid x)\big)\Big]\qquad\text{(eqn 1)}
$$

Here we maximize the rewards while making sure the policy does not drift away too much from the reference policy $\pi_{\text{ref}}$ which is generally the SFT model. This objective does have a closed form solution for the policy (see Levine's beautiful paper on control as inference [Levine (2018)](https://arxiv.org/abs/1805.00909)[^levine]) and we have also seen this before in DPO [Rafailov et al. (2023)](https://arxiv.org/abs/2305.18290)[^dpo].

The optimal policy that we want is this:

$$
\pi^*(y\mid x)=\frac{1}{Z(x)}\,\pi_{\text{ref}}(y\mid x)\,\exp\!\Big(\frac{r(x,y)}{\beta}\Big),\qquad Z(x)=\sum_y\pi_{\text{ref}}(y\mid x)\,\exp\!\Big(\frac{r(x,y)}{\beta}\Big)
$$

$Z(x)$ is the normalizing constant (partition function) that makes $\pi^*(\cdot\mid x)$ sum to 1.

This policy is the same SFT model, where each action (response) in the policy is reweighted by the exponential of reward it gets. Thus probability of good actions (responses) increases relative to the bad ones. This is a soft policy where it also gives some probability to suboptimal actions (response) rather than putting the full weight on just one action.

Now consider a new loss function, where we train a model to approximate this $\pi^*$ policy using KL divergence:

$$
\begin{aligned}
\mathcal{L}&=D_{\mathrm{KL}}(\pi\,\|\,\pi^*)=D_{\mathrm{KL}}\Big(\pi\;\Big\|\;\tfrac{1}{Z}\,\pi_{\text{ref}}\,e^{r/\beta}\Big)\\
&=\mathbb{E}_{y\sim\pi}\Big[\log\pi-\log\pi_{\text{ref}}-\frac{r}{\beta}+\log Z\Big]\\
&=\mathbb{E}_{y\sim\pi}\Big[\log\frac{\pi}{\pi_{\text{ref}}}\Big]-\frac{1}{\beta}\,\mathbb{E}_{y\sim\pi}[r]+\log Z\\
&=-\frac{1}{\beta}\Big(\mathbb{E}_{y\sim\pi}[r]-\beta\,D_{\mathrm{KL}}(\pi\,\|\,\pi_{\text{ref}})\Big)+\log Z
\end{aligned}
$$

$\log Z$ does not depend on $\pi$, and $\beta>0$, look inside the bracket, minimizing $\mathcal{L}$ is the same as maximizing equation 1. So maximizing eqn 1 is the same as minimizing the KL divergence from $\pi$ to $\pi^*$.

So this is same as maximizing eqn 1. that is minimizing the KL divergence between the $\pi$ and $\pi^*$.

We actually get the greedy objective of maximizing the expected reward like in standard RL by setting the temperature $\beta$ really close to zero in the above equations, giving us objectives whose policy gradient is vanilla REINFORCE.

### 2.4 Same divergence, opposite direction

But here is the thing to notice. Let's say our LLM is $q$. In SFT we minimize $D_{\mathrm{KL}}(p\,\|\,q)$ but in RL objective we minimize $D_{\mathrm{KL}}(q\,\|\,p)$. Where $p$ is the target policy, in SFT it's the natural language distribution, in RL it's the reward maximizing soft policy $\pi^*$. Notice the direction of the KL is different, one is forward KL and another is reverse KL objective. So is there any difference in these objectives? that is forward and reverse KL, that affect the policy, or cause the models to learn different distributions? This observation is not new: [Korbak, Perez & Buckley (2022)](https://arxiv.org/abs/2205.11275)[^korbak] showed that KL-regularized RL minimizes $D_{\mathrm{KL}}(\pi_\theta\|\pi^*)$, and [Go et al. (2023)](https://arxiv.org/abs/2302.08215)[^go] and [Kruszewski et al. (2026)](https://arxiv.org/abs/2512.05962)[^krusz] build on it to propose alternatives.

## 3. Mass-covering vs mode-seeking

### 3.1 A thought experiment: fitting a simple q to a complex p

Say we have a distribution $p$, and we want to approximate it with a neural network distribution $q$. In practice we generally don't know $p$, but for the sake of this example, let's say we do. $p$ is generally much more complex than $q$ (approximating distribution of natural language using an LLM).

We train the $q$ twice using two different losses, that is one time using forward KL and one time using reverse KL, would the resultant two distributions $q$ trained using these different losses be same? we know forward KL and reverse KL are different quantities, but still it is something to ponder about... would they be different? and if yes how so?

### 3.2 Forward KL covers every mode

Let's first look at the forward KL objective, $D_{\mathrm{KL}}(p\,\|\,q)$, expanding the formula we get:

$$
D_{\mathrm{KL}}(p\,\|\,q)=\sum_x p(x)\log\frac{p(x)}{q(x)}
$$

**Now notice when this term blows up to infinity...**

When $p$ gives even a small non zero mass somewhere let's say at $x_1$, while $q$ gives zero mass there, then the resultant log term blows up. So $q$ tries to cover all the points where $p$ has mass, no matter how small, i.e. it spreads out to cover everything. Where $p$ is zero, the forward KL does not care what $q$ does, since the term $p\log(p/q)$ vanishes. But because $q$ must cover every mode of $p$, a $q$ of limited capacity ends up spreading mass over the regions between modes too, including places where $p$ is (near) zero. The following image explains this, a $q$ trying to cover a complex distribution $p$ :

![Forward KL: q spreads to cover both modes of p](images/kl-forward.png)

*In this figure $p$ has two modes of different sizes: a bigger one on the left and a smaller one on the right. Forward KL makes $q$ cover both of them, even the smaller one, and so $q$ ends up putting a lot of mass in the gap between them, where $p$ is almost zero.*

### 3.3 Reverse KL locks onto one mode

Now, let's look at the reverse KL objective: $D_{\mathrm{KL}}(q\,\|\,p)$. Expanding it we get:

$$
D_{\mathrm{KL}}(q\,\|\,p)=\sum_x q(x)\log\frac{q(x)}{p(x)}
$$

Now notice when this loss blows up: when, for some $x_1$ the distribution $p$ gives zero mass, but our distribution $q$ gives a small non zero mass, the log term blows up. So $q$ wants to make sure that wherever $p$ gives a zero mass, it wants to keep it zero too. Unlike forward KL, it can afford giving zero mass to $x$ where $p$ is non zero, but it cannot afford giving non zero probability density where $p$ is zero. So it just concentrates on the region of $x$ where the density is maximum, and then puts (almost) zero mass everywhere else. We call this "mode seeking", whereas we call the forward KL one "mass covering" or "mode covering". Look at the below image for better understanding:

![Reverse KL: q locks onto the bigger mode of p](images/kl-reverse.png)

*Here $p$ is the same two-mode distribution as above, with one bigger and one smaller mode. Reverse KL makes $q$ lock onto the bigger mode and almost completely ignore the smaller one: the mode it picks is the one where $p$ has the most mass. (That is the best fit. Depending on where $q$ starts, gradient descent can also get stuck on the smaller mode, but either way $q$ commits to just one.)*

### 3.4 What this means for entropy

It may now be clear how entropy changes under both the objectives. The forward KL objective makes the $q$ distribution have high entropy as it spreads over all possible states. However the reverse KL objective makes the resultant distribution have low entropy.

Forward KL objective trades accuracy for entropy and reverse KL does the opposite. In my view this largely explains why pretraining, SFT and RL fine tuning behave the way they do.

Pretraining and SFT minimize a forward KL, whereas KL-regularized RL minimizes a reverse KL. I argue that this difference in direction is one of the main reasons RL fine-tuning loses diversity much faster.

## 4. RLVR is reverse KL too

### 4.1 RLVR as reverse KL to an energy-based target

Following [Kruszewski et al. (2026, Lemma 1)](https://arxiv.org/abs/2512.05962)[^krusz], who reproduce the argument of [Korbak et al. (2022)](https://arxiv.org/abs/2205.11275)[^korbak], KL-regularized RLVR maximizes the expected _pseudo reward_ $R_\theta(y,x)$ (RLVR: [Lambert et al., 2024](https://arxiv.org/abs/2411.15124))[^tulu]:

$$
J(\theta) = \mathbb{E}_{x,\; y\sim\pi_\theta}\Big[\underbrace{v(y,x) - \beta \log\frac{\pi_\theta(y\mid x)}{\pi_{\text{base}}(y\mid x)}}_{R_\theta(y,x)}\Big]
$$

As already discussed, the target distribution is:

$$
p_{x,\beta}(y) = \frac{1}{Z_x(\beta)}\,\pi_{\text{base}}(y\mid x)\, e^{v(y,x)/\beta},
\qquad
Z_x(\beta) = \sum_y \pi_{\text{base}}(y\mid x)\, e^{v(y,x)/\beta}
$$

Taking the log we get:

$$
\log p_{x,\beta}(y) = \log \pi_{\text{base}}(y\mid x) + \frac{v(y,x)}{\beta} - \log Z_x(\beta)
$$

Now if we take the reverse KL divergence from the policy to the target:

$$
\mathrm{KL}(\pi_\theta \,\|\, p_{x,\beta}) = \mathbb{E}_{y\sim\pi_\theta}\big[\log \pi_\theta(y\mid x) - \log p_{x,\beta}(y)\big]
$$

$$
= \mathbb{E}_{\pi_\theta}\Big[\log \pi_\theta - \log\pi_{\text{base}} - \frac{v}{\beta} + \log Z_x(\beta)\Big]
$$

$$
= -\frac{1}{\beta}\,\mathbb{E}_{\pi_\theta}\Big[v - \beta\log\frac{\pi_\theta}{\pi_{\text{base}}}\Big] + \log Z_x(\beta)
$$

where the thing inside the expectation is the RLVR pseudo reward $R_\theta(y,x)$. Notice the negative sign. This means that minimizing the KL divergence is same as maximizing the pseudo reward of RLVR, since $\log Z_x(\beta)$ does not depend on $\theta$, we ignore it.

### 4.2 The gradient is the policy gradient: PPO, GRPO, DAPO

If we take gradients on both sides, it can be shown that:

$$
\nabla_\theta\,\mathbb{E}_x\big[\mathrm{KL}(\pi_\theta\|p_{x,\beta})\big] = -\frac{1}{\beta}\,\mathbb{E}_{x,\,y\sim\pi_\theta}\Big[\underbrace{\Big(v - \beta\log\frac{\pi_\theta}{\pi_{\text{base}}}\Big)}_{\text{RLVR pseudo-reward}}\nabla_\theta\log\pi_\theta\Big]
$$

This is exactly the form of policy gradient algorithms. PPO ([Schulman et al., 2017](https://arxiv.org/abs/1707.06347))[^ppo] and GRPO ([Shao et al., 2024](https://arxiv.org/abs/2402.03300))[^grpo] add a few more things on top like a baseline, importance sampling to reuse the trajectories, and clipping, etc. but the main form remains the same, i.e. both of them are minimizing the reverse KL divergence to the target distribution. Also note that GRPO does not use pseudo reward but adds a KL term in the loss itself, used as a loss under on-policy sampling, the k3 estimator's gradient is that of the forward KL $D_{\mathrm{KL}}(\pi_{\text{ref}}\|\pi_\theta)$ ([Tang & Munos, 2025](https://arxiv.org/abs/2506.09477); [Zhang et al., 2025](https://arxiv.org/abs/2505.17508))[^tang][^zhang]. However, that term is minimizing the forward KL to the base model and not the target distribution and ignoring that, the main objective is still minimizing the reverse KL to the target distribution. The later algorithms like DAPO ([Yu et al., 2025](https://arxiv.org/abs/2503.14476))[^dapo] completely ignore the KL loss and hence do the similar reverse KL minimization.

## 5. Beyond reverse KL: f-divergences

### 5.1 The f-divergence family

One obvious thing that we can do from the above discussion is to pose RL as a forward KL minimization problem rather than a reverse KL one. But other than just KL divergences, we also have a family of divergences, called $f$-divergences, of which KL divergence is a member. $f$-divergences measure how different two distributions are.

The definition is:

$$
D_f(P\,\|\,Q)=\sum_x Q(x)\,f\!\left(\frac{P(x)}{Q(x)}\right)
$$

Here, $f(t)$ is called the generator function, putting in different generator functions gives different divergences.

There are two conditions $f$ must satisfy:

1. $f(1) = 0$, so when $P(x) = Q(x)$, for all $x$, the divergence is zero.
2. $f$ is a convex function.

Now, taking $P$ as target and $Q$ as the model, we can get forward KL divergence when we put $f$ as $f(t)=t\log t$ :

$$
f(t)=t\log t\;\Rightarrow\;D_f(P\,\|\,Q)=\sum_x Q\,\frac{P}{Q}\log\frac{P}{Q}=\sum_x P\log\frac{P}{Q}=D_{\mathrm{KL}}(P\,\|\,Q)
$$

And reverse KL when $f(t)=-\log t$:

$$
f(t)=-\log t\;\Rightarrow\;D_f(P\,\|\,Q)=-\sum_x Q\log\frac{P}{Q}=\sum_x Q\log\frac{Q}{P}=D_{\mathrm{KL}}(Q\,\|\,P)
$$

### 5.2 A tour of common divergences

There are many $f$-divergences, but we want ones that will make the objective so that it can preserve the entropy of a model while also giving it good accuracy. Here is a list of divergences and their generator functions:

`Note: You don't need to remember every divergence, these are just listed to show what they are and how they act.`

| Divergence | Generator $f(t)$ | Behaviour as $t\to0$ | Behaviour as $t\to\infty$ / mode behaviour |
| --- | --- | --- | --- |
| Forward KL $D_{\mathrm{KL}}(P\Vert Q)$ | $t\log t$ | $f(0)=0$: finite, no penalty for extra mass | $f(t)/t=\log t\to\infty$: dropping any mode is infinitely costly. **Mass-covering** |
| Reverse KL $D_{\mathrm{KL}}(Q\Vert P)$ | $-\log t$ | $f(t)\to+\infty$: mass where $P=0$ is forbidden | $f(t)/t\to0$: dropping a mode is free. **Mode-seeking** |
| Total variation (TV) | $\tfrac12\lvert t-1\rvert$ | $f(0)=\tfrac12$: finite | $f(t)/t\to\tfrac12$: finite cost. Bounded, in between |
| Pearson $\chi^2$ | $(t-1)^2$ | $f(0)=1$: finite | $f(t)/t\sim t\to\infty$: very harsh on missing modes. **Strongly mass-covering** |
| Squared Hellinger | $(\sqrt t-1)^2$ | $f(0)=1$: finite | $f(t)/t\to1$: finite cost. Balanced (the $\alpha=\tfrac12$ α-divergence, up to a constant) |
| Jensen–Shannon (JS) | $\tfrac12\Big[t\log t-(t+1)\log\tfrac{t+1}{2}\Big]$ | $f(0)=\tfrac12\log2$: finite | $f(t)/t\to\tfrac12\log2$: finite cost. Bounded, in between |

Convention: $D_f(P\,\|\,Q)=\sum_x Q(x)\,f(t)$ with $t=P(x)/Q(x)$. Read $P$ as the target and $Q$ as the model: $t\to0$ means the model puts mass where the target has (almost) none, e.g. on wrong answers, and the cost there is $Q\,f(0)$. $t\to\infty$ means the model drops mass the target wants, e.g. forgets a correct answer, and the cost there is $P\lim_{t\to\infty}f(t)/t$.

<small>*Scaling conventions vary: Hellinger² is sometimes defined with a factor $\tfrac12$, and JS is sometimes defined without the $\tfrac12$ (the plot below uses that version, with $f(0)=\log2$). Positive constant factors do not change which $Q$ minimizes the divergence.*</small>

**Here is the graph of $f(t)$ vs. $t$, where $t = P(x)/Q(x)$ is the likelihood ratio:**

![Generator functions f(t) of common f-divergences plotted against the likelihood ratio t](images/f-divergence-generators.png)

### 5.3 What we want from a divergence?

1. Look at the reverse KL graph here, as $t\to0$, the divergence blows up to infinity. Which means that the objective severely punishes bad answers. However, the $f(0)$ for forward KL, TV and Hellinger are finite (zero for forward KL), so mass on bad answers is penalized mildly, or only through normalization, rather than infinitely, but they do not induce the extreme mode seeking behaviour of reverse KL where the $f(0)$ is infinity. So to avoid entropy collapse, we want $f(t)$ to have a finite value as $t\to0$, where $t$ is the likelihood ratio.

2. Look at the right side now, it represents how much the model is punished for not giving weight to correct answers. As $Q\to0$, the penalty in this case i.e. $Q\,f\!\left(\frac{P}{Q}\right)$ turns out to be roughly equal to $P\,\frac{f(t)}{t}$ with $t=P/Q\to\infty$ as $Q\to0$. Now, if $f(t)$ grows faster than linearly, then the penalty blows to infinity and if it grows slower than linearly then the penalty tends to zero. Also, if it grows linearly, the penalty tends to a finite constant. This explains the behaviour of reverse KL, forward KL, etc. at infinity. Forward KL blows up to infinity as $t\to\infty$, other $f$-divergences like TV, Hellinger and JS remain at a constant value. Reverse KL does not care if the model forgets a correct answer, because the penalty is very small (it comes from renormalizing). So we (generally) want that our selected generator function $f(t)$ to grow linearly because we don't want an infinite penalty for forgetting the right answer.

Here is a table explaining this for all the divergences:

| Divergence | $f(t)/t$ as $t\to\infty$ | Cost of dropping a valid mode |
| --- | --- | --- |
| Reverse KL, $f(t)=-\log t$ | $\to0$ | **Almost zero.** Dropping solutions is very cheap, so it collapses. |
| TV $\tfrac12\lvert t-1\rvert$, Hellinger² $(\sqrt t-1)^2$, JS | $\to$ a constant | Finite. Some pressure to keep modes. |
| Forward KL, $f(t)=t\log t$ | $\to\infty$ (grows like $\log t$) | Infinite. Must cover everything. |
| Pearson $\chi^2$, $f(t)=(t-1)^2$ | $\to\infty$ (grows like $t$) | Infinite and very harsh. Covers aggressively. |

## 6. α-divergences and α-DPG

### 6.1 Prior work that replaces reverse KL

I further went on to look at the existing literature on this topic, if there are papers who have replaced the reverse KL objectives with other different ones, and there are. Several papers replace the reverse KL with other f-divergences: f-DPG ([Go et al., 2023](https://arxiv.org/abs/2302.08215))[^go], f-DPO ([Wang et al., 2024](https://arxiv.org/abs/2309.16240))[^fdpo], DPH-RL ([Li et al., 2025](https://arxiv.org/abs/2509.07430))[^dphrl] and α-DPG ([Kruszewski et al., 2026](https://arxiv.org/abs/2512.05962))[^krusz]. The following idea, which I discuss, of using α-divergences instead of reverse KL is from [Kruszewski et al](https://arxiv.org/abs/2512.05962):

To understand the results, first we need to understand the α-divergences.

### 6.2 α-divergences: one knob from forward to reverse KL

$\alpha$-divergences are a class of $f$-divergences with the following generator function $f$ :

$$
f_\alpha(t) = \frac{t^\alpha - \alpha t - (1-\alpha)}{\alpha(\alpha - 1)}, \qquad \alpha \in (0,1)
$$

It satisfies all the properties of a valid $f$-divergence. Here is something interesting to know about α-divergences:

Look at the α term, it is the term we can vary between 0 and 1. It can't exactly be 0 or 1, because the denominator $\alpha(\alpha-1)$ would become zero, but as $\alpha\to0$ or $\alpha\to1$ both the numerator and the denominator go to 0, so we can apply L'Hôpital's rule to then evaluate the limit. So at the endpoints, that is zero and one, we differentiate the numerator and denominator with respect to $\alpha$ :

$$
\frac{d}{d\alpha}\big[t^\alpha - \alpha t - 1 + \alpha\big] = t^\alpha \ln t - t + 1
$$

$$
\frac{d}{d\alpha}\big[\alpha^2 - \alpha\big] = 2\alpha - 1
$$

So the limit would be:

$$
\lim_{\alpha\to\alpha_0}f_\alpha(t)=\frac{t^{\alpha_0}\ln t-t+1}{2\alpha_0-1},\qquad \alpha_0\in\{0,1\}
$$

Case $\alpha\to1$:

$$
f_1(t)=\frac{t\ln t-t+1}{2-1}=t\ln t-t+1
$$

Following [Kruszewski et al.](https://arxiv.org/abs/2512.05962), from here on $t=\pi_\theta/p$ (model over target), i.e. $D_{f_\alpha}(\pi_\theta\|p)=\sum_y p\,f_\alpha(\pi_\theta/p)$. This is the reverse of the plot's convention that we followed above (target over model), so here $t\log t$ corresponds to the *reverse* KL and $-\log t$ to the *forward* KL.

$$
D = \sum_y p\left[\frac{\pi}{p}\ln\frac{\pi}{p} - \frac{\pi}{p} + 1\right]
= \sum_y \pi \ln\frac{\pi}{p} \;-\; \sum_y \pi \;+\; \sum_y p
$$

Notice that the last two terms are sum of probabilities of a distribution, so they each equal 1 and cancel out. And hence we are only left with:

$$
D = \sum_y \pi \ln\frac{\pi}{p} = \mathrm{KL}(\pi\,\|\,p) \quad \text{(Reverse KL)}
$$

Similarly, it can be shown that at $\alpha \to 0$ :

$$
D = \sum_y p \ln\frac{p}{\pi} = \mathrm{KL}(p\,\|\,\pi) \quad \text{(Forward KL)}
$$

So we can vary the divergences in α-divergences by varying the $\alpha$ in the $f$ function.

As we push $\alpha$ towards zero, the distribution becomes "mass covering" and as we push $\alpha$ towards 1, the distribution becomes "mode seeking". In between at $\alpha=\tfrac12$, the divergence is symmetric, where the divergence becomes proportional to the squared Hellinger distance (remember that its penalties are finite and equal at both ends: $f(0)=1$ and $f(t)/t\to1$ as $t\to\infty$):

$$
f(t) = 2t - 4\sqrt{t} + 2 \;\Rightarrow\; D = 2\sum_y \left(\sqrt{\pi(y)} - \sqrt{p(y)}\right)^2
$$

### 6.3 Results: precision vs coverage as α varies

[Kruszewski et al.](https://arxiv.org/abs/2512.05962) train DeepSeek-Prover-V1.5-SFT (7B) on Lean 4 theorem proving with α-DPG for several α, and report pass@k ($n=256$, $T=1$) on 200 held-out problems. Pass@1 measures precision; pass@k at large $k$ measures coverage, a proxy for how much diversity survives training.

We know that as we vary $\alpha$ parameter in the generator function of the $\alpha$-divergences, we get different $f$-functions giving different behaviours on the downstream divergences. As $\alpha\to0$, we get forward KL, which we have learnt is mass covering, while as we tend $\alpha\to1$, the objective tends to reverse KL and becomes mode seeking. While in between there is a tradeoff between these both behaviours (accuracy and entropy). So [Kruszewski et al.](https://arxiv.org/abs/2512.05962) conducted experiments on different values of $\alpha$. They vary the $\alpha$ then check the pass@k performances at different $k$. Pass@1 tells us the raw performance of the model (precision) compared to the base model, and pass@k measures the coverage (proxy for diversity/entropy). Here are the results:

![pass@k of α-DPG at several values of α, against the base model](images/alpha-dpg-passk.png)

*Figure from [Kruszewski et al. (2026)](https://arxiv.org/abs/2512.05962)*

Here we can see that as $\alpha\to1$, we get the reverse KL objective of RLVR. This is similar to the pass@k collapse results that have been observed in previous papers ([Yue et al., 2025](https://arxiv.org/abs/2504.13837))[^yue] which tells us about the diversity collapse, i.e. higher pass@1 than the base model, but lower pass@k at large $k$. As we move the objective towards forward KL by setting $\alpha\to0$, pass@1 drops compared with $\alpha\to1$, but pass@256 increases, even relative to the base model, meaning that the diversity in solutions does not collapse. $\alpha=0.25$ achieves the best coverage (pass@256), above the base model, while still clearly improving precision (pass@1).

This is how this method compares to other methods:

![α-DPG compared with other methods](images/alpha-dpg-comparison.png)

*Figure from [Kruszewski et al. (2026)](https://arxiv.org/abs/2512.05962)*

## 7. MaxRL: forward KL to a moving target

### 7.1 What MaxRL changes

So far our target was fixed: the SFT model, filtered to its correct answers. MaxRL ([Tajwar et al., 2026](https://arxiv.org/abs/2602.02710))[^maxrl] comes at the problem from a different angle. With a binary verifier, the pass rate $Z_\theta(x)$ is just the probability that the model produces a correct answer, i.e. the likelihood of "being correct". In SFT we would simply maximize the log-likelihood, $\log Z_\theta(x)$. RL maximizes $Z_\theta(x)$ itself, and the authors argue this is only a workaround, because we cannot differentiate through sampling. Expanding the log makes the difference clear: $\log Z=-\sum_{k\ge1}\frac{(1-Z)^k}{k}$, where $(1-Z)^k$ is the chance that all $k$ samples fail. So maximum likelihood optimizes pass@k for every $k$ at once, while standard RL keeps only the first term, pass@1. In practice the change is one line: average the gradient over the correct samples only, instead of over all samples. They report that MaxRL beats GRPO on both pass@1 and pass@k across all their models and tasks, with up to 20× better test-time scaling efficiency. Below I show how MaxRL fits into the forward/reverse KL picture.

Maximum Likelihood RL (MaxRL) ([Tajwar et al., 2026](https://arxiv.org/abs/2602.02710)) swaps the reinforcement learning objective with a maximum likelihood one. The gradients of two objectives are as follows:

$$
\nabla_\theta J_{\mathrm{RL}} = \mathbb{E}_{x \sim \rho}\left[\nabla_\theta Z_\theta(x)\right]
$$

$$
\nabla_\theta J_{\mathrm{ML}} = \mathbb{E}_{x \sim \rho}\left[\nabla_\theta \log Z_\theta(x)\right] = \mathbb{E}_{x \sim \rho}\left[\frac{1}{Z_\theta(x)}\,\nabla_\theta Z_\theta(x)\right]
$$

Here $\rho$ is the prompt distribution and $Z_\theta(x)$ is the pass rate of the current policy on prompt $x$.

### 7.2 Forward KL to the filtered policy

Here (in MaxRL) our target distribution is (the distribution over responses that we want to achieve):

$$
p_x(y)=\frac{\pi_\theta(y\mid x)\,v(y,x)}{Z_\theta(x)},\qquad Z_\theta(x)=\sum_y\pi_\theta(y\mid x)\,v(y,x)
$$

where, $Z_\theta(x)$ is the sum over all the possible trajectories (responses) given that prompt $x$ (pass rate). Here $v(y,x)$ is a binary verifier, which gives 0 for wrong answers and 1 for correct ones. So the $p_x(y)$ is just the current policy filtered to contain only the correct answers, renormalized using $Z_\theta(x)$. The target policy is only defined for the prompts the policy solves i.e. $Z_\theta(x)>0$.

If you remember our energy based policy earlier:

$$
p_{x,\beta}(y) = \frac{1}{Z_x(\beta)}\,\pi_{\text{base}}(y\mid x)\, e^{v(y,x)/\beta}
$$

The MaxRL $p_x(y)$ is exactly the policy you get when you take the limit $\beta\to0$ in the above equation, except that MaxRL uses $\pi_\theta$ (current policy) whereas we used $\pi_{\text{base}}$. MaxRL renormalizes the policy after every iteration.

Now let us take this policy above and then train our model to match this correct-answer-only policy. We define pass rate of the model as:

$$
Z_\theta(x)=\sum_y \pi_\theta(y \mid x)\,v(y,x)
$$

Following the [MaxRL paper](https://arxiv.org/abs/2602.02710), the two objectives are:

$$
J_{\text{RL}}=Z_\theta(x), \qquad J_{\text{ML}}=\log Z_\theta(x)
$$

When we take the gradient of the RL objective we get the usual REINFORCE gradient:

$$
\nabla_\theta Z_\theta(x)=\mathbb{E}_{y\sim\pi_\theta}\big[v(y,x)\nabla_\theta\log\pi_\theta(y \mid x)\big]
$$

Now let's set the ML objective aside for a while. We have discussed what kind of policy we want: a filtered model which contains only the correct answers. Let's define that policy $q_\theta$ as (this is same as the target distribution above):

$$
q_\theta(y)=\frac{\pi_\theta(y \mid x)\,v(y,x)}{Z_\theta(x)} \qquad \text{(filtered current model)}
$$

where, $\pi_\theta$ is the current model and $Z_\theta(x)$ is the pass rate, which by the definition above is also the normalizing constant.

Based on what we have discussed so far in the blog, we want to minimize the KL divergence between our current policy and the target policy. Ideally we would like to choose the forward KL divergence as the divergence of choice because it preserves diversity and improves pass@k. So let us write down our objective as:

$$
\min_\theta\;D_{\text{KL}}(q_\theta\,\|\,\pi_\theta)
$$

As we will see later, this intuition only partly survives here, and it does fail here.

On correct answers, $q_\theta(y)/\pi_\theta(y\mid x)=1/Z_\theta(x)$, which is the same for every correct answer. And for wrong ones this ratio is 0, as $v(y, x)= 0$. And hence the wrong answers contribute nothing to the KL, since $\lim_{q\to0}q\log\frac{q}{\pi}=0$ (the convention $0\log0=0$). Hence:

$$
D_{\text{KL}}(q_\theta\|\pi_\theta)=\sum_y q_\theta(y)\log\frac{q_\theta(y)}{\pi_\theta(y \mid x)}=\sum_y q_\theta(y)\log\frac{1}{Z_\theta(x)}=-\log Z_\theta(x)
$$

Minimizing the $D_{\text{KL}}(q_\theta\|\pi_\theta)=-\log Z_\theta(x)$, is same as maximizing the objective $\log Z_\theta(x)$.

This gives us exactly the ML objective given by MaxRL.

So minimizing forward KL to the filtered model is exactly maximizing the log pass rate, which is the MaxRL objective of [Tajwar et al. (2026)](https://arxiv.org/abs/2602.02710). They arrive at it from maximum likelihood; here it falls out of a KL divergence.

Rewriting the ML gradient as an expectation under $q_\theta$ gives:

$$
\nabla_\theta\log Z_\theta(x)=\sum_y\frac{\pi_\theta(y \mid x)v(y,x)}{Z_\theta(x)}\nabla_\theta\log\pi_\theta(y \mid x)=\mathbb{E}_{y\sim q_\theta}\big[\nabla_\theta\log\pi_\theta(y \mid x)\big]
$$

<details class="derivation">
<summary>Derivation</summary>

$$
Z_\theta(x)=\sum_y \pi_\theta(y\mid x)\,v(y,x)
$$

The maximum-likelihood objective is $J_{\text{ML}}(x)=\log Z_\theta(x)$. We assume $Z_\theta(x)>0$.

$$
\begin{aligned}
\nabla_\theta \log Z_\theta(x)
&= \frac{\nabla_\theta Z_\theta(x)}{Z_\theta(x)}
&& \text{(chain rule)}\\[4pt]
&= \frac{1}{Z_\theta(x)}\sum_y v(y,x)\,\nabla_\theta \pi_\theta(y\mid x)
&& (v \text{ does not depend on } \theta)\\[4pt]
&= \sum_y \frac{\pi_\theta(y\mid x)\,v(y,x)}{Z_\theta(x)}\,\nabla_\theta \log \pi_\theta(y\mid x)
&& (\nabla\pi=\pi\,\nabla\log\pi)\\[4pt]
&= \mathbb{E}_{y\sim q_\theta}\big[\nabla_\theta \log \pi_\theta(y\mid x)\big],
\end{aligned}
$$

where

$$
q_\theta(y)=\frac{\pi_\theta(y\mid x)\,v(y,x)}{Z_\theta(x)}=\pi_\theta(y\mid x,\,v=1)
$$

So $q_\theta$ is just the policy restricted to correct answers. That gives

$$
\nabla_\theta J_{\text{ML}}(x)=\mathbb{E}_{y\sim\pi_\theta}\big[\nabla_\theta\log\pi_\theta(y\mid x)\,\big|\,v(y,x)=1\big]
$$

</details>

This gradient is exactly the Theorem 1 of MaxRL paper ([Tajwar et al., 2026](https://arxiv.org/abs/2602.02710)).

### 7.3 Reverse KL to the filtered policy

Let's take our EBM again:

$$
p_\beta(y)=\frac{1}{Z_\beta}\,\pi_{\text{ref}}(y\mid x)\,e^{v(y,x)/\beta},\qquad Z_\beta=\sum_y \pi_{\text{ref}}(y\mid x)\,e^{v(y,x)/\beta}
$$

As $\beta\to 0$, the ratio between the weight of a correct answer and that of a wrong answer, $e^{1/\beta}/e^{0}=e^{1/\beta}$, goes to infinity (please check yourself what happens to correct answer probabilities when $v(y,x) = 1$, and when the answer is wrong $v(y,x) = 0$, in the above equation), so wrong answers are crushed to zero and $p_\beta$ becomes exactly the filtered model:

$$
\lim_{\beta\to 0}p_\beta(y)=\frac{\pi_{\text{ref}}(y\mid x)\,v(y,x)}{Z_{\text{ref}}(x)}
$$

Here, $Z_{\text{ref}}(x)=\sum_y\pi_{\text{ref}}(y\mid x)\,v(y,x)$ is the pass rate of $\pi_{\text{ref}}$. This is our target model. It is same as the forward KL target above if $\pi_{\text{ref}}=\pi_\theta$.

If we take the log of this target model we get:

$$
\log p_\beta(y)=\log\pi_{\text{ref}}(y\mid x)+\frac{v(y,x)}{\beta}-\log Z_\beta
$$

Now, if we take our new objective of minimizing the reverse KL to this target policy we get:

$$
D_{\text{KL}}(\pi_\theta\,\|\,p_\beta)=\mathbb{E}_{y\sim\pi_\theta}\Big[\log\pi_\theta-\log\pi_{\text{ref}}-\frac{v}{\beta}+\log Z_\beta\Big]
$$

$$
=\underbrace{\mathbb{E}_{\pi_\theta}\Big[\log\frac{\pi_\theta}{\pi_{\text{ref}}}\Big]}_{D_{\text{KL}}(\pi_\theta\|\pi_{\text{ref}})}-\frac{1}{\beta}\,\mathbb{E}_{\pi_\theta}[v]+\log Z_\beta
$$

Multiply both sides by $\beta$. Since $\beta>0$, this doesn’t change which $\pi_\theta$ minimizes the loss:

$$
\beta\,D_{\text{KL}}(\pi_\theta\,\|\,p_\beta)=-\,\mathbb{E}_{\pi_\theta}[v(y,x)]+\beta\,D_{\text{KL}}(\pi_\theta\|\pi_{\text{ref}})+\underbrace{\beta\log Z_\beta}_{\text{no }\theta\text{, drop it}}
$$

So, minimizing the reverse KL is the same as maximizing:

$$
\mathbb{E}_{y\sim\pi_\theta}[v(y,x)]-\beta\,D_{\text{KL}}(\pi_\theta\|\pi_{\text{ref}})
$$

This is our general RL objective, where we don't want the model to drift too far from the reference model (generally the SFT model).

To match the previous target policy (the target policy in the forward KL part), we can take $\pi_{\text{ref}}=\text{stopgrad}(\pi_\theta)$.

Then, the $\beta\,D_{\text{KL}}(\pi_\theta\|\pi_{\text{ref}})$ above is zero and so is its gradient. What we are left with is exactly:

$$
\max_\theta\;\mathbb{E}_{y\sim\pi_\theta}[v(y,x)]=\sum_y\pi_\theta(y\mid x)\,v(y,x)=Z_\theta(x)=J_{\text{RL}}
$$

This is exactly the RL objective in the MaxRL paper.

This holds true at the level of gradients, since the target moves with $\theta$. Also, the plain reverse KL to the filtered model is infinite (it is zero on wrong answers, $\pi_\theta$ isn't), so this only works for $\beta\,D_{\text{KL}}(\pi_\theta\|p_\beta)$ as $\beta\to0$.

Its gradient is the usual REINFORCE gradient:

$$
\nabla_\theta Z_\theta(x)=\mathbb{E}_{y\sim\pi_\theta}\big[v(y,x)\,\nabla_\theta\log\pi_\theta(y\mid x)\big]
$$

So, I wanted to show that MaxRL's objective can be read as the forward KL to the (moving) filtered policy (i.e. $\beta\to 0$ of our EBM model, which gives $q_\theta(y)=\frac{\pi_\theta(y \mid x)\,v(y,x)}{Z_\theta(x)}$), and the standard RL objective is the reverse KL to it. There is one difference though... in the energy based policy the reference policy in the $\alpha$-DPG papers was the SFT model; however, here reference policy is the current policy itself, refitted at each update.

### 7.4 MaxRL results

Here are the results of MaxRL: (from the paper)

![MaxRL results compared with GRPO](images/maxrl-results.png)

*Figure from the [MaxRL paper](https://arxiv.org/abs/2602.02710)*

Here we can similarly see the same increase in pass@k performance as seen in the $\alpha$-DPG paper.

### 7.5 Why a moving target doesn't cover modes

But there is one interesting thing going on here, based on what we have discussed, it may be easy to assume that the gains of MaxRL are coming from forward KL to the target policy instead of reverse KL, but there is one thing to note here, that is our target is moving, it is our filtered current policy, refitted after every iteration. So the mode covering properties of forward KL do not apply here, they only apply when the target is fixed. To understand what happens in case of a moving target, let's take $\alpha$-divergence between the current model and the moving filtered target:

$$
D_\alpha(\pi_\theta\|q_\theta)=\sum_y q_\theta f_\alpha(\pi_\theta/q_\theta)
$$

where the generator function $f$ for $\alpha$-divergence is:

$$
f_\alpha(t)=\frac{t^\alpha-\alpha t-(1-\alpha)}{\alpha(\alpha-1)}
$$

Here $t$ is the ratio between the current model and the target model.

<details class="derivation">
<summary>Derivation</summary>

Now, let us calculate the divergence:

The calculation below is a special case of the support-decomposition theorem of [Kruszewski et al. (2026, App. H.3, Thm. 5)](https://arxiv.org/abs/2512.05962). I re-derive it here for the MaxRL setting, where the target is the filtered current policy.

1. For correct answers:

   the ratio $t$ is constant:

   $$
   t(y)=\frac{\pi_\theta(y\mid x)}{q_\theta(y)}=\frac{\pi_\theta(y\mid x)}{\pi_\theta(y\mid x)/Z_\theta(x)}=Z_\theta(x)
   $$

   It is the same number for every correct answer.

   $$
   \sum_{\text{correct}} q\,f_\alpha(Z)=f_\alpha(Z)\underbrace{\sum_{\text{correct}} q}_{=\,1}=f_\alpha(Z)=\frac{Z^\alpha-\alpha Z-(1-\alpha)}{\alpha(\alpha-1)}
   $$

   (The sum over all $q$ is 1 because $q_\theta$ is a distribution that lives only on correct answers.)

2. For incorrect answers:

   Here $q = 0$, so $t$ is undefined, so we let $q \to 0$ and then evaluate the limit. First multiply $q$ into $f_\alpha$, using $q\,(\pi/q)^\alpha=q^{1-\alpha}\pi^\alpha$ and $q\,(\pi/q)=\pi$:

   $$
   q\,f_\alpha\!\Big(\frac{\pi}{q}\Big)=\frac{q^{1-\alpha}\pi^\alpha\;-\;\alpha\pi\;-\;(1-\alpha)\,q}{\alpha(\alpha-1)}
   $$

   as we then evaluate the limit as $q \to 0$:

   $$
   q\,f_\alpha\!\Big(\frac{\pi}{q}\Big)\;\to\;\frac{-\alpha\pi}{\alpha(\alpha-1)}=\frac{-\pi}{\alpha-1}=\frac{\pi}{1-\alpha}
   $$

   Sum over all wrong answers. Their total probability under the model is $1-Z$:

   $$
   \sum_{\text{wrong}}\frac{\pi}{1-\alpha}=\frac{1-Z}{1-\alpha}
   $$

3. Summing both the correct and incorrect terms gives us:

   $$
   D_\alpha(\pi_\theta\|q_\theta)=\frac{Z^\alpha-1}{\alpha(\alpha-1)}=\frac{1-Z^\alpha}{\alpha(1-\alpha)}
   $$

   In their terms, this is pure leakage penalty: with the moving target $q_\theta$ the shape term vanishes, so the divergence depends only on the pass rate $Z_\theta(x)$. What I want to point out is that this pass-rate term is exactly the objective family that interpolates between RL ($\alpha=1$) and MaxRL ($\alpha\to0$).

   If we further split the fraction into 2 pieces:

   $$
   D_\alpha=\frac{1-Z^\alpha}{\alpha(1-\alpha)}=-\underbrace{\frac{1}{1-\alpha}}_{B\,>\,0}\cdot\underbrace{\frac{Z_\theta(x)^\alpha-1}{\alpha}}_{J_\alpha}
   $$

   Here B does not depend on $\theta$, and B > 0, so we can ignore it. So our objective of minimizing the divergence between the two distributions becomes maximizing the following:

   $$
   \arg\min_\theta D_\alpha(\pi_\theta\|q_\theta)=\arg\max_\theta \frac{Z_\theta(x)^\alpha-1}{\alpha}
   $$

   Here, subtracting 1 and dividing by the constant $\alpha>0$ does not change the maximizer, and it gives us a clean limit: $\frac{Z^\alpha-1}{\alpha}\to\log Z$ as $\alpha \to 0$.

</details>

Our objective in case of using $\alpha$-divergence is:

$$
\arg\min_\theta D_\alpha(\pi_\theta\|q_\theta)=\arg\max_\theta \frac{Z_\theta(x)^\alpha-1}{\alpha}
$$

Now let's take the gradient of this objective:

$$
\nabla_\theta\frac{Z^\alpha-1}{\alpha}=\frac{\alpha Z^{\alpha-1}}{\alpha}\nabla_\theta Z=Z^{\alpha-1}\,\nabla_\theta Z .
$$

Making a quick check:

- $\alpha \to 0$: $\;Z^{-1}\,\nabla_\theta Z = \dfrac{\nabla_\theta Z}{Z} = \nabla_\theta \log Z$, which is the MaxRL gradient.
- $\alpha \to 1$: $\;Z^{0}\,\nabla_\theta Z = \nabla_\theta Z$, which is the RL gradient.

### 7.6 α as a "focus on hard prompts" knob

Here we can see a generalized case of the MaxRL and RL gradient:

$$
\nabla_\theta J_\alpha
=Z^{\alpha-1}\,\nabla_\theta Z
=\underbrace{Z_\theta(x)^{\alpha-1}}_{\text{prompt weight}}\;\mathbb{E}_{y\sim\pi_\theta}\big[v(y,x)\,\nabla_\theta\log\pi_\theta(y\mid x)\big].
$$

Which is the RL gradient, weighted by a factor that only depends on the prompt x.

So, the prompt weight depends only on the prompt, and gives a higher weight to the prompts with low pass rate and a lower weight to prompts with high pass rates and that weight depends on $\alpha$, a lower value of $\alpha$ means more weight on low pass rate prompts, and a higher value of $\alpha$ means a lower weight on low pass rate prompts. We can think of $\alpha$ as a "focus on hard prompts (questions) knob". MaxRL gradient lies in the extreme side of it with $\alpha\to0$, meaning a very high weight on low pass rate prompts. This mechanism is similar to how the results are explained in the [MaxRL paper](https://arxiv.org/abs/2602.02710) itself, but I think the $\alpha$-divergence here gives a fuller view of the picture. We can also tune $\alpha$ to a lower value to give a moderate weight to low pass rate prompts:

| α | objective | weight on a prompt with pass rate $Z$ | $Z=0.5$ | $Z=0.01$ |
| --- | --- | --- | --- | --- |
| 1 (RL) | $Z-1$ | $1$ | 1 | 1 |
| ½ | $2(\sqrt Z-1)$ | $Z^{-1/2}$ | 1.4 | 10 |
| 0 (MaxRL) | $\log Z$ | $Z^{-1}$ | 2 | 100 |

### 7.7 Two kinds of diversity: within a prompt vs across prompts

So, till here we have seen two cases: minimizing KL divergence to a stationary target ($\alpha$-DPG section), and minimizing KL divergence to a moving target (MaxRL). Both methods preserve diversity, but both work in different ways. $\alpha$-DPG works because the target is stationary, and a forward KL to a prompt preserves different modes, i.e. it maintains diversity within a prompt (maintaining diverse set of answers for a question). In case of MaxRL, nothing really pushes maintaining diversity within a prompt, but its objective makes sure that training focuses on prompts with low pass rates, so it maintains diversity across prompts (i.e. it can solve a wide range of questions(prompts)). So both methods increase pass@k of evals in different ways, one by making sure that it has a wide range of solutions for a question and the other by making sure that it can solve a wide range of questions in an eval. The next section shows how the two views fit together:

### 7.8 MaxRL with a fixed target

If we want to take a stationary target in MaxRL, let's take the SFT model in the previous derivations:

$$
q_{\text{sft}}(y)=\frac{\pi_{\text{sft}}(y\mid x)\,v(y,x)}{Z_{\text{sft}}(x)},\qquad Z_{\text{sft}}(x)=\sum_y \pi_{\text{sft}}(y\mid x)\,v(y,x)
$$

$$
D_{\text{KL}}(q_{\text{sft}}\,\|\,\pi_\theta)=\sum_y q_{\text{sft}}(y)\log\frac{q_{\text{sft}}(y)}{\pi_\theta(y\mid x)}
$$

**Trick: let's put $q_\theta$ in the middle.** Multiply and divide inside the log by the filtered current model $q_\theta$:

$$
\frac{q_\theta(y)}{\pi_\theta(y\mid x)}=\frac{1}{Z_\theta(x)}
$$

$$
D_{\text{KL}}(q_{\text{sft}}\,\|\,\pi_\theta)=\sum_y q_{\text{sft}}\log\frac{q_{\text{sft}}}{q_\theta}+\sum_y q_{\text{sft}}\log\frac{1}{Z_\theta(x)}
$$

The first sum is a KL divergence. In the second sum, $\log\frac{1}{Z_\theta}$ doesn’t depend on $y$ and $\sum_y q_{\text{sft}}=1$. So the final equation is:

$$
D_{\text{KL}}(q_{\text{sft}}\,\|\,\pi_\theta)=\underbrace{-\log Z_\theta(x)}_{\text{MaxRL objective}}+\underbrace{D_{\text{KL}}(q_{\text{sft}}\,\|\,q_\theta)}_{\text{extra KL term}}
$$

This is the $\alpha\to0$ case of the same theorem ([Kruszewski et al., 2026, Thm. 5](https://arxiv.org/abs/2512.05962)), with $-\log Z_\theta$ as the leakage term and $D_{\text{KL}}(q_{\text{sft}}\|q_\theta)$ as the shape term. My point is how to read it: the first term is the MaxRL objective, and the second is what a fixed target adds on top.

Minimizing this forward KL is the same as maximizing its negative. So the final objective is:

$$
J(\theta)=\log Z_\theta(x)\;-\;D_{\text{KL}}(q_{\text{sft}}\,\|\,q_\theta)
$$

This is just α-DPG at α→0 (DPG), rewritten ([Kruszewski et al., 2026, Thm. 5](https://arxiv.org/abs/2512.05962)). It is not a new objective: in the gradient the MaxRL part cancels, leaving $\nabla_\theta J=\mathbb{E}_{y\sim q_{\text{sft}}}[\nabla_\theta\log\pi_\theta]$, i.e. training on the SFT model's correct answers. So it keeps many answers per question, but it cannot learn questions the SFT model never solves ($Z_{\text{sft}}=0$). MaxRL can, once the current model starts solving them. Getting both at once is still an open question.

## 8. Other interesting reasons for entropy collapse

Only a few tokens matter: [Wang et al. (NeurIPS 2025)](https://arxiv.org/abs/2506.01939)[^8020], "Beyond the 80/20 Rule: High-Entropy Minority Tokens Drive Effective Reinforcement Learning for LLM Reasoning". This paper looks at the entropy of each token in Qwen3-8B's CoT output. They found that most tokens have very low entropy (over half the tokens have entropy below 0.01). These are tokens where the model is basically just finishing a word or a mathematical statement. Only a small number of tokens have high entropy (The authors call the top 20% "high entropy"), and these act as **“forks”**: tokens like "assume", "wait", "since", “however”, “suppose”, “thus”, etc. where the model decides which reasoning path to take next. One interesting experiment: they trained Qwen3 base models with DAPO and kept policy gradient updates only for the top 20% highest entropy tokens and masked the other 80% low entropy tokens. On the 8B model this matched the performance of full training and the performance actually got better on the bigger models (14B, 32B) (+3.0 points on average for 14B, and +7.7 on AIME'24 and +11.0 on AIME'25 for 32B). Training only on the low entropy 80% made the performance much worse. The authors attribute this to better exploration; one intuitive reading is that the forks are where the model picks which mathematical solution branch the model goes down in, so that is where learning matters most.

I would like to explain my interpretation on this using a simple problem:

`Shannon has 6 apples, Neumann comes up to Shannon and gives 4 more apples, how many apples does Shannon have now?`

```text
example CoT:
    1. Claude has 6 apples,
    2. Neumann comes and gives him 4 more apples,
    3. thus we add, the total of apples, 6 from Claude and 4 from Neumann, giving us 6+4 = 10 apples
```

Look at this example CoT, here in the 3rd line, `thus we add` tokens contain the maximum information, because they are the ones which decide what branch of the mathematical steps or reasoning our solution goes down, it could have been `subtract`, `multiply`, `divide`, `exponentiate`, etc. these 3 words or tokens have the highest uncertainty as they decide what we are going to do amongst all the possible mathematical branches of reasoning (in this simple case, math operations), and hence these tokens have the highest entropy, and hence these tokens are also the ones which give us the highest information. Once we have decided upon the operation, which in this case is `add` the rest of the CoT is obvious, you have a question and you have decided upon the operation of addition, the obvious thing that you are going to do is to add the apples of Claude and Neumann, there is absolutely no uncertainty in this compared to the wide variety of operations you have to choose from which are the ones which decide if you fail or pass.

RL acts mostly on the high-entropy tokens because they are the ones that decide what reasoning tree your model goes down on. In Pretraining and SFT, our objective is to mimic the underlying distribution of Language, but RL is the only part of training where the objective that we give our model directly matches our objective, which is solving the problem, or writing a code that passes tests (RLVR). So RL tries to affect only those tokens that have the largest influence over this objective which is to solve the questions, which happen to be the high-entropy ones that we have discussed. In pretraining and SFT, the training objective and our objective differ, so the model also spends training understanding language, that is something like the structure of language, etc. it spends time training the low-entropy tokens as well because even though they do not affect the reasoning branch it goes down and are irrelevant to our final objective which is to solve the question, they still affect the model's objective, like what pronouns to use for Claude Shannon, which in this case, it uses `him` in line 2 of the CoT (note that Shannon's pronouns are not mentioned in the question, but still the model understands this due to pretraining and SFT because they are very relevant to their objective of mimicking the distribution of natural language, but it serves no purpose on actually solving the math problem) This all is also one of the reasons why RL despite having sparse signals performs so well, because its updates directly align with our objective. However pretraining and SFT have to learn a lot more than that so despite having dense signals, it does not directly align with our objective and the updates we want, and I think this explains the big jump in performance we get from RL in LLMs.

### 8.1 Side note: what SFT learns that RL doesn't need

Also fun side note:

If we paste this question in an LLM:
`Shannon has 6 apples, Neumann comes up to Shannon and gives 4 more apples, how many apples does Shannon have now?`
and then ask it:
`what do you think is the full name of Shannon?`

then it will most likely answer `Claude Shannon`, because of `Neumann` in the question. So this tells us one more thing SFT and pretraining have to understand, the connection between Claude Shannon and information theory, and their connection with John von Neumann, which really isn’t relevant to solving this math problem. But this helps understanding English language, math theory and their history, which the RL objective never optimizes for, in the case of RLVR on math problems.

## 9. New directions: distillation

This blog explored the way of looking at RL as chasing a target distribution. One other place where this distribution matching matters perhaps more is distillation. Where we are quite literally trying to match the distribution of a larger model using a much smaller model.

Methods like [OPD](https://thinkingmachines.ai/blog/on-policy-distillation/)[^opd] use reverse KL to the teacher, some methods tackling the entropy collapse like Entropy-aware OPD ([EOPD](https://arxiv.org/abs/2603.07079))[^eopd] adds a forward-KL term to the reverse-KL objective at positions where the teacher's entropy is high. One interesting paper I found while researching for this blog is [ABKD](https://arxiv.org/abs/2505.04560)[^abkd] which uses $\alpha-\beta$-divergence, which is a generalization of the $\alpha$-divergences which we discussed above, to give a better control between entropy and performance. To my knowledge (as of November 2026), the two-parameter α-β-divergence has not been applied to RLVR, although single-parameter f-divergences have ([α-DPG](https://arxiv.org/abs/2512.05962); [DPH-RL](https://arxiv.org/abs/2509.07430); [f-GRPO](https://arxiv.org/abs/2602.05946)[^fgrpo]). Since the α-β family is not an f-divergence, this would first require deriving its policy-gradient form, but it could give finer control over the precision–coverage trade-off.

## References

- Korbak, T., Perez, E., Buckley, C. L. (2022). [RL with KL penalties is better viewed as Bayesian inference](https://arxiv.org/abs/2205.11275). Findings of EMNLP 2022.
- Korbak, T., Elsahar, H., Kruszewski, G., Dymetman, M. (2022). [On Reinforcement Learning and Distribution Matching for Fine-Tuning Language Models with no Catastrophic Forgetting](https://arxiv.org/abs/2206.00761). NeurIPS 2022.
- Go, D., Korbak, T., Kruszewski, G., Rozen, J., Ryu, N., Dymetman, M. (2023). [Aligning Language Models with Preferences through f-divergence Minimization](https://arxiv.org/abs/2302.08215). ICML 2023.
- Kruszewski, G., Erbacher, P., Rozen, J., Dymetman, M. (2026). [Whatever Remains Must Be True: Filtering Drives Reasoning in LLMs, Shaping Diversity](https://arxiv.org/abs/2512.05962). ICLR 2026.
- Tajwar, F., Zeng, G., Zhou, Y., Song, Y., Arora, D., Jiang, Y., Schneider, J., Salakhutdinov, R., Feng, H., Zanette, A. (2026). [Maximum Likelihood Reinforcement Learning](https://arxiv.org/abs/2602.02710). ICML 2026.
- Levine, S. (2018). [Reinforcement Learning and Control as Probabilistic Inference: Tutorial and Review](https://arxiv.org/abs/1805.00909).
- Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., Finn, C. (2023). [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290). NeurIPS 2023.
- Schulman, J. (2020). [Approximating KL Divergence](http://joschu.net/blog/kl-approx.html) (blog post).
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., Klimov, O. (2017). [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347). arXiv:1707.06347.
- Shao, Z. et al. (2024). [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300) (GRPO).
- Yu, Q. et al. (2025). [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476).
- Liu, Z. et al. (2025). [Understanding R1-Zero-Like Training: A Critical Perspective](https://arxiv.org/abs/2503.20783) (Dr. GRPO).
- Lambert, N. et al. (2024). [Tülu 3: Pushing Frontiers in Open Language Model Post-Training](https://arxiv.org/abs/2411.15124) (RLVR).
- Yue, Y. et al. (2025). [Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?](https://arxiv.org/abs/2504.13837) NeurIPS 2025.
- He, A. W. et al. (2025). [Rewarding the Unlikely: Lifting GRPO Beyond Distribution Sharpening](https://arxiv.org/abs/2506.02355).
- Cui, G. et al. (2025). [The Entropy Mechanism of Reinforcement Learning for Reasoning Language Models](https://arxiv.org/abs/2505.22617).
- Wang, S. et al. (2025). [Beyond the 80/20 Rule: High-Entropy Minority Tokens Drive Effective Reinforcement Learning for LLM Reasoning](https://arxiv.org/abs/2506.01939). NeurIPS 2025.
- Zhu, X., Xia, M., Wei, Z., Chen, W.-L., Chen, D., Meng, Y. (2025). [The Surprising Effectiveness of Negative Reinforcement in LLM Reasoning](https://arxiv.org/abs/2506.01347). NeurIPS 2025.
- Ren, Y., Sutherland, D. J. (2025). [Learning Dynamics of LLM Finetuning](https://arxiv.org/abs/2407.10490). ICLR 2025.
- Li, Z. et al. (2025). [Preserving Diversity in Supervised Fine-Tuning of Large Language Models](https://arxiv.org/abs/2408.16673). ICLR 2025.
- Kirk, R. et al. (2024). [Understanding the Effects of RLHF on LLM Generalisation and Diversity](https://arxiv.org/abs/2310.06452). ICLR 2024.
- Wang, C. et al. (2024). [Beyond Reverse KL: Generalizing Direct Preference Optimization with Diverse Divergence Constraints](https://arxiv.org/abs/2309.16240). ICLR 2024.
- Li, L. et al. (2025). [The Choice of Divergence: A Neglected Key to Mitigating Diversity Collapse in Reinforcement Learning with Verifiable Reward](https://arxiv.org/abs/2509.07430) (DPH-RL).
- Lu, K. and Thinking Machines Lab (2025). [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/) (blog post).
- Jin, W. et al. (2026). [Entropy-Aware On-Policy Distillation of Language Models](https://arxiv.org/abs/2603.07079).
- Wang, G., Yang, Z., Wang, Z., Wang, S., Xu, Q., Huang, Q. (2025). [ABKD: Pursuing a Proper Allocation of the Probability Mass in Knowledge Distillation via α-β-Divergence](https://arxiv.org/abs/2505.04560). ICML 2025.
- Cichocki, A., Cruces, S., Amari, S. (2011). [Generalized Alpha-Beta Divergences and Their Application to Robust Nonnegative Matrix Factorization](https://www.mdpi.com/1099-4300/13/1/134). Entropy.
- Bishop, C. M. (2006). [Pattern Recognition and Machine Learning](https://www.microsoft.com/en-us/research/publication/pattern-recognition-machine-learning/), §10.1.2 (forward vs. reverse KL).
- Haldar, R. et al. (2026). [f-GRPO and Beyond: Divergence-Based Reinforcement Learning Algorithms for General LLM Alignment](https://arxiv.org/abs/2602.05946).
- Tang, Y., Munos, R. (2025). [On a Few Pitfalls in KL Divergence Gradient Estimation for RL](https://arxiv.org/abs/2506.09477).
- Zhang, Y. et al. (2025). [On the Design of KL-Regularized Policy Gradient Algorithms for LLM Reasoning](https://arxiv.org/abs/2505.17508).

[^yue]: [Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?](https://arxiv.org/abs/2504.13837) (Yue et al., 2025)
[^kirk]: [Understanding the Effects of RLHF on LLM Generalisation and Diversity](https://arxiv.org/abs/2310.06452) (Kirk et al., 2024)
[^lizhen]: [Preserving Diversity in Supervised Fine-Tuning of Large Language Models](https://arxiv.org/abs/2408.16673) (Li et al., 2025)
[^levine]: [Reinforcement Learning and Control as Probabilistic Inference: Tutorial and Review](https://arxiv.org/abs/1805.00909) (Levine, 2018)
[^dpo]: [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290) (Rafailov et al., 2023)
[^korbak]: [RL with KL penalties is better viewed as Bayesian inference](https://arxiv.org/abs/2205.11275) (Korbak et al., 2022)
[^go]: [Aligning Language Models with Preferences through f-divergence Minimization](https://arxiv.org/abs/2302.08215) (Go et al., 2023)
[^krusz]: [Whatever Remains Must Be True: Filtering Drives Reasoning in LLMs, Shaping Diversity](https://arxiv.org/abs/2512.05962) (Kruszewski et al., 2026)
[^tulu]: [Tülu 3: Pushing Frontiers in Open Language Model Post-Training](https://arxiv.org/abs/2411.15124) (Lambert et al., 2024)
[^ppo]: [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) (Schulman et al., 2017)
[^grpo]: [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300) (Shao et al., 2024)
[^tang]: [On a Few Pitfalls in KL Divergence Gradient Estimation for RL](https://arxiv.org/abs/2506.09477) (Tang & Munos, 2025)
[^zhang]: [On the Design of KL-Regularized Policy Gradient Algorithms for LLM Reasoning](https://arxiv.org/abs/2505.17508) (Zhang et al., 2025)
[^dapo]: [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476) (Yu et al., 2025)
[^fdpo]: [Beyond Reverse KL: Generalizing Direct Preference Optimization with Diverse Divergence Constraints](https://arxiv.org/abs/2309.16240) (Wang et al., 2024)
[^dphrl]: [The Choice of Divergence: A Neglected Key to Mitigating Diversity Collapse in Reinforcement Learning with Verifiable Reward](https://arxiv.org/abs/2509.07430) (Li et al., 2025)
[^maxrl]: [Maximum Likelihood Reinforcement Learning](https://arxiv.org/abs/2602.02710) (Tajwar et al., 2026)
[^8020]: [Beyond the 80/20 Rule: High-Entropy Minority Tokens Drive Effective Reinforcement Learning for LLM Reasoning](https://arxiv.org/abs/2506.01939) (Wang et al., 2025)
[^opd]: [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/) (Lu & Thinking Machines Lab, 2025)
[^eopd]: [Entropy-Aware On-Policy Distillation of Language Models](https://arxiv.org/abs/2603.07079) (Jin et al., 2026)
[^abkd]: [ABKD: Pursuing a Proper Allocation of the Probability Mass in Knowledge Distillation via α-β-Divergence](https://arxiv.org/abs/2505.04560) (Wang et al., 2025)
[^fgrpo]: [f-GRPO and Beyond: Divergence-Based Reinforcement Learning Algorithms for General LLM Alignment](https://arxiv.org/abs/2602.05946) (Haldar et al., 2026)
