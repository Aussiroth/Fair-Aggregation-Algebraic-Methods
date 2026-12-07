# Algebraic-Fair-RA

This contains an implementation for the fair top-list aggregation with top-$k$ fairness. Instead of evaluating the determinant symbolically to obtain the resulting polynomial, this approach uses polynomial interpolation, as it allows computing only numerical determinants. However, the number of interpolations required to recover the polynomial can be extremely large as $d$, and the number of groups, increases. 

The football dataset provided here are simpler instances with 2 groups over smaller $d$ - up to around $d = 56$.

## Details
``main.py`` is the main entry point for running our algorithm, with the actual logic in ``algebraic_fair_rank_aggregation.py``. It reads the instance from standard input and runs the algorithm.

It expects the first line to give the number of rankings, $k$ and the number of groups, followed by $g$ lines, each containing the lower and upper fairness bounds for each group. Then one line per ranking, indicating the ranking over the candidates represented as 0 ... $d-1$. Lastly, $d$ lines follow, indicating the mapping of candidates to groups.