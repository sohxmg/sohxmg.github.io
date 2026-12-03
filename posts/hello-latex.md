---
title: A cheat sheet for writing posts
date: 2026-10-17
summary: Everything this blog can render, in one place. Delete me whenever.
draft: true
---

This is a **draft**, so it only shows up when you preview locally. Flip `draft: true` to `false` when it's ready.

Each `##` heading becomes an entry in the contents list on the left, and the entry for the section you're reading lights up as you scroll. Text before the first heading is listed as *Introduction*.

## Footnotes

Footnotes sit in the right margin beside the line that cites them, the way a good textbook does it.[^sutton] Write `[^name]` where the number should go, and put the note itself on its own line anywhere in the post, like `[^name]: The note.` Notes can hold links, *emphasis* and math too.[^gae] On narrower screens they drop into the text instead.

[^sutton]: Richard Sutton and Andrew Barto, [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html) (2018).
[^gae]: GAE mixes $n$-step advantages with weight $(\gamma\lambda)^n$; see [Schulman et al.](https://arxiv.org/abs/1506.02438) (2015).

## Math

Inline math goes between single dollars: the policy $\pi_\theta(a \mid s)$ maps states to action probabilities, and $\gamma \in [0, 1)$ discounts the future.

Display math goes between double dollars:

$$
\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\left[ \sum_{t=0}^{T} \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, \hat{A}_t \right]
$$

Multi-line derivations use `aligned`:

$$
\begin{aligned}
\operatorname{softmax}(x)_i &= \frac{e^{x_i}}{\sum_j e^{x_j}} \\
&= \frac{e^{x_i - m}}{\sum_j e^{x_j - m}}, \qquad m = \max_j x_j
\end{aligned}
$$

Need a literal dollar sign? Write `\$`, like this: it costs \$5.

## Code

```python
def discounted_returns(rewards, gamma=0.99):
    G, out = 0.0, []
    for r in reversed(rewards):
        G = r + gamma * G
        out.append(G)
    return out[::-1]
```

Inline code like `torch.no_grad()` works too, and dollars inside code are left alone: `echo $HOME`.

## Everything else

> Quotes look like this.

- Lists
- with **bold**, *italics* and [links](https://github.com/sohxmg)

| Method | ProcessBench F1 |
| ------ | --------------- |
| PQM    | 0.27            |
| Ours   | 0.26            |

Images go in `posts/images/` and are written as `![alt text](images/figure.png)`. A line written entirely in italics straight after an image becomes its caption, in small grey text:

```
![alt text](images/figure.png)

*This is the caption.*
```

For a small side remark anywhere else, wrap the paragraph in `<small>…</small>`.

## Derivation boxes

A derivation only curious readers need goes in a box that stays closed until clicked. Leave a blank line after `<summary>` and before `</details>`; math, lists and everything else work inside.

<details class="derivation">
<summary>Derivation</summary>

$$
\nabla_\theta \log Z_\theta = \frac{\nabla_\theta Z_\theta}{Z_\theta}
$$

</details>

```
<details class="derivation">
<summary>Derivation</summary>

…Markdown and $$math$$ here…

</details>
```

## Citations

Link the cited words to the paper and add a margin note with the full title, so it reads like a Thinking Machines post: `([Yue et al., 2025](https://arxiv.org/abs/2504.13837))[^yue]` with `[^yue]: [Does RL Really Incentivize …](https://arxiv.org/abs/2504.13837) (Yue et al., 2025)`.
