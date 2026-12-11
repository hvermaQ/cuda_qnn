# Adversarial and random noise on QNN inputs

## Question

Is there a relation between a QNN's accuracy, the strength of the noise on its input
data, and the resources it uses? If so, the cheapest circuit for a target accuracy
under attack can be calculated instead of searched for, as
[arXiv:2606.20153](https://arxiv.org/abs/2606.20153) does for hardware noise.

| Symbol | Meaning |
|---|---|
| `Ng` | gates per circuit; two-qubit gates count twice, idle gates are not counted |
| `Nit` | training iterations |
| `R` | number of times the data is uploaded into the circuit |
| `s` | noise strength per feature, in units of that feature's standard deviation |
| `µ` | convergence rate of training |

## Model

- **Data:** synthetic two-class problems with 4 features (`make_classification`),
  one qubit per feature.
- **Encoding:** `RY(x_i)` on qubit `i`, either once (`R = 1`) or before every layer
  (`R` = number of layers).
- **Layer:** trainable `RY` and `RZ` on each qubit, then XX, YY and ZZ couplings
  between neighbours. Each layer has 11 parameters.
- **Output:** the sign of `<Z>` on the first qubit.
- **Random noise:** each feature moves by `±s`, with random signs.
- **Adversarial noise:** each feature moves by at most `s`, in the direction that
  hurts most. It is found by projected gradient descent with full access to the model.

## Result 1: uploads matter more than depth

Models were trained on clean data and tested with `s = 0.2`. Values are mean test
accuracy over 10 seeds, each with its own dataset. The standard error on adversarial
accuracy is 0.02 to 0.04.

| Model | Layers | `Ng` | Clean | Random | Adversarial |
|---|---|---|---|---|---|
| Logistic regression | – | – | 0.82 | 0.81 | 0.68 |
| One upload | 1 | 69 | 0.73 | 0.72 | 0.61 |
| One upload | 2 | 134 | 0.85 | 0.83 | 0.66 |
| One upload | 4 | 264 | 0.92 | 0.89 | 0.67 |
| One upload | 8 | 524 | 0.92 | 0.89 | 0.68 |
| Upload every layer | 2 | 138 | 0.85 | 0.83 | 0.64 |
| Upload every layer | 4 | 276 | 0.85 | 0.82 | 0.52 |
| Upload every layer | 8 | 552 | 0.80 | 0.77 | 0.28 |

- With one upload, the accuracy lost to the attack levels off after about 4 layers.
- With an upload in every layer, it keeps growing with depth.
- Random noise of the same size costs about 3 points or less, so it does not reveal the problem.
- Depolarizing hardware noise of 10⁻³ per gate, with 1,000 shots, changes adversarial
  accuracy by about 1 point at most.

## Why one upload limits the damage

After a single upload, every later gate is the same unitary for the clean and the
perturbed input. Unitaries preserve fidelity, so extra depth cannot push the two
states further apart. `trotter_test.py` shows this directly: the fidelity stays at 0.53 for
every depth and number of chaotic layers. By the parameter-shift rule, the output also changes by at most
1 per unit change in any feature, whatever the depth.

Each further upload adds another place where the perturbation enters. The bound on
sensitivity then grows in proportion to `R`.

## Result 2: random input noise acts like dephasing

With one upload, averaging the output over Gaussian noise of standard deviation `s` is
exactly equivalent to a dephasing channel on each qubit after encoding. It shrinks the
affected Bloch components by

    exp(-s²/2)

This is the input-side counterpart of the factor `(1 - ε)^Ng` for hardware noise, but
it does not depend on `Ng`. Simulation agrees with it within sampling error at 2 and 6
layers, for `s` = 0.2 and 0.5. It describes the average output only, and does not
apply to adversarial noise.

## Planned: scaling relations

`scaling_relations.py` trains with noise on the inputs, so the noise can affect both
the convergence rate and the final loss. `fit_scaling.py` then tests these candidate
forms, which extend Eqs. 6 to 8 of the paper:

    loss(Nit)     = L∞ + α exp(-µ Nit)
    L∞(Ng, s, R)  = L0 + β exp(-κ Ng) + c s^a R^b
    µ(Ng, s)      = µ0 Ng^-λ exp(-g s)

**These are hypotheses, not results.** The converged-loss form is also tested by
predicting the strongest noise level from a fit to the weaker ones. If the forms hold,
the sweet spot follows by minimising `Nit · Ng` at a fixed target loss.

Training against an attack costs extra circuit runs to find each perturbation, and the
resource count has to include them.

## Limits

- Only 4 qubits, one circuit family and synthetic data have been tested.
- Result 1 used 300 training points. Uploading in every layer also lowered clean
  accuracy at depth, so overfitting may explain part of the drop.
- In Result 1, uploads and depth increase together for the re-uploading model. They
  still need to be varied separately.
- The attack finds a strong perturbation, not a guaranteed worst one, so true
  robustness may be lower. It also does not adapt to hardware noise.
- Whether chaos between uploads amplifies an attack has not been tested.
