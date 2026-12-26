"""Design sensitivity only. Exact sign test rejection under independent Bernoulli draws."""

from math import comb


def power(n, p, q, alpha):
    win, loss = p * (1 - q), q * (1 - p)
    prob = 0
    for m in range(1, n + 1):
        tail = 0
        for i in range((m + 1) // 2):
            tail += comb(m, i) / 2**m
            if 2 * tail > alpha:
                break
            prob += (
                comb(n, m)
                * (1 - win - loss) ** (n - m)
                * comb(m, i)
                * (win**i * loss ** (m - i) + loss**i * win ** (m - i))
            )
    return prob


if __name__ == "__main__":
    print("Assumptions only: iid arms and blocks, no carryover")
    for p, q in ((0.5, 0.5), (0.6, 0.4), (0.7, 0.3), (0.8, 0.2), (0.9, 0.1)):
        print(
            p,
            q,
            "n=10 nominal",
            round(power(10, p, q, 0.05), 6),
            "Bonferroni",
            round(power(10, p, q, 0.05 / 6), 6),
        )
