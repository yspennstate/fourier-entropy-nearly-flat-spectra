# Fourier entropy and influence when the spectrum is not far from flat

[Paper (PDF)](main.pdf) · [LaTeX source](main.tex)

For a sign f on the discrete cube let H be the Fourier entropy in bits, I the total influence and N the number of
nonzero Fourier coefficients. H is at most log2 N, with equality for plateaued functions. The paper proves

- if H >= (2/3 + eta) log2 N with 0 < eta <= 1/3, then H <= 8 eta^-2 ln(4/eta) I;
- for every f, with Gamma = log2 N - H and c0 = (1+e) ln 2, H <= 2 (sqrt(c0 Gamma) + sqrt(2I + c0 Gamma))^2,
  so H <= (4 + o(1)) I when Gamma = o(I).

The Fourier entropy-influence conjecture of Friedgut and Kalai remains open. The results are not checked by a
mathematician or a proof assistant.

## Checks

`python check_flat.py` (Python 3 with NumPy) tests the reflection lemma, the counting inequality, the parameters used
for the first bound and the formulas of the example on small cases. Its output is in `check_flat_out.txt`. No proof
relies on it.
