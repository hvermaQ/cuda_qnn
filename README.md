# cuda_qnn

Experiments on how quantum neural networks (QNNs) behave when their **input data
is noisy or under attack**, using NVIDIA CUDA-Q and PyTorch.

A variational quantum algorithm has a sweet spot in circuit size: small circuits
are inaccurate, large ones are too noisy.
[arXiv:2606.20153](https://arxiv.org/abs/2606.20153) locates that sweet spot for
hardware noise in the variational quantum eigensolver, using scaling relations
between accuracy, gates per circuit (`Ng`) and iterations (`Nit`). This repo asks
whether similar relations hold for a QNN classifier once the strength of the input
noise is added as a variable.

**Main result so far:** with 4 qubits, vulnerability to adversarial inputs depends
on how often the data enters the circuit, more than on circuit depth. See
[docs/adversarial_inputs.md](docs/adversarial_inputs.md) for the numbers, the
theory and the limits.

**Status:** exploratory. The scaling sweep has not been completed, so there are no fits yet.

## Setup

You need Python 3.12. An NVIDIA GPU with CUDA 12 is needed only for the older
scripts; the input-noise experiments run on the CPU.

```bash
git clone https://github.com/hvermaQ/cuda_qnn.git
cd cuda_qnn
python3.12 -m venv qnn
source qnn/bin/activate
pip install cudaq torch torchvision scikit-learn scipy matplotlib
mkdir -p figs          # ignored by git; bcc_depth.py saves a figure here
```

Developed with CUDA-Q 0.12.0, PyTorch 2.8.0 and scikit-learn 1.7.2.

## Run the input-noise experiments

```bash
python adversarial_input.py    # about 3 min on 10 CPU cores
python scaling_relations.py    # 1,584 training runs on 16 processes; allow an hour or more
python fit_scaling.py          # needs the output of scaling_relations.py
```

| Script | What it does | Output |
|---|---|---|
| `adversarial_input.py` | Trains on clean data, then tests on clean, randomly perturbed and attacked inputs. Compares one data upload with one upload per layer. Checks its simulator against CUDA-Q at startup. | printed table, `adversarial_input.csv` |
| `scaling_relations.py` | Trains with noise on the inputs, over a grid of depth, noise strength and noise type. | `scaling_relations.npz` |
| `fit_scaling.py` | Fits convergence rate and converged loss against `Ng` and noise strength. | printed tables and fits |

There are no command-line flags. Parameters are constants near the top of each
script.

## Scripts

All scripts run. Those marked "reduced" were checked with fewer epochs, samples or
depths than their defaults, because a full run is long.

### Classification

| Script | Purpose | Checked |
|---|---|---|
| `bcc.py` | Binary classifier, 2 features | reduced |
| `bcc_depth.py` | The same, sweeping circuit depth | reduced |
| `bacc_opt.py` | The same on a smaller dataset, with a squared-error loss | full, 3.5 min |
| `multi-feature.py` | 4-feature classifier accuracy against field strength λ | full, 5 min |
| `multi_feature_test.py` | Longer version of the above, plus a run with a chaos penalty | reduced |
| `mnist_trial.py` | Two-digit MNIST with a quantum layer; downloads MNIST to `data/` | reduced |

### Chaos and process tensors

These use spin-chain circuits to study the butterfly effect: how far a small change
in the input moves the output state.

| Script | Purpose | Checked |
|---|---|---|
| `process_construction.py` | Fidelity between original and perturbed inputs, system plus bath | full |
| `process_construction_test.py` | The same with 20 features, plotted per sample | full |
| `trotter_test.py` | Fidelity against depth and number of chaotic layers | full, 3 min |
| `trotter_test_2.py` | Fidelity against the number of chaotic layers per step | full |
| `chaos_groked.py` | Entanglement of output states over intervention sequences | reduced |
| `diagnose_chaos.py` | Three chaos measures against field strength | full |
| `ham_gen_chaos.py` | Draws a spin-chain circuit with a tunable field | full |
| `cudaq_test.py` | Small CUDA-Q check: statevector and sampling | full |
| `cuda_drawing.py` | Compares exact and sampled probabilities | full |

### Known limits of these scripts

- **Fidelity cannot show chaos here.** The four fidelity scripts apply the same circuit
  to the original and the perturbed input, so the fidelity is fixed by the input change
  alone: `cos²(ε/2)` per feature, whatever the depth or chaos. `trotter_test.py` gives
  0.53 everywhere, as this predicts. The data would have to enter more than once, or the
  interventions differ between the two runs.
- **The chaos penalty does not train.** In `multi_feature_test.py` it is added to the
  loss as a plain number, so it has no gradient.
- **Total Z is conserved** by a Heisenberg coupling with Z fields. Measuring the sum of Z
  over all qubits gives a result that does not depend on the trainable angles.

### Earlier results are not valid

Discard output produced before these fixes:

| Problem | Effect | Scripts |
|---|---|---|
| XX and YY couplings reduced to single-qubit rotations | Little or no entanglement | all chaos scripts, `multi-feature.py`, `multi_feature_test.py` |
| `2 * theta` inside a kernel | CUDA-Q 0.12 truncates the float, so `2 * 0.3` gives 0 | `ham_gen_chaos.py`, `diagnose_chaos.py`, `multi-feature.py`, `multi_feature_test.py` |
| Gradient averaged over samples before applying the chain rule | Wrong training updates | `bcc.py`, `bcc_depth.py`, `bacc_opt.py`, `multi-feature.py`, `multi_feature_test.py` |

When adding kernels, write `2.0 * theta`, not `2 * theta`.
