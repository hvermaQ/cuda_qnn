import math, random, numpy as np, cudaq
import matplotlib.pyplot as plt
from scipy.stats import wasserstein_distance

# -----------------------------
# Parameters
# -----------------------------
n_qubits = 10  # Smaller system size for computational feasibility (paper uses L=6 to 14)
J, Delta, h, g = 1.0, 0.55, 0.6, 0.1  # XXZ parameters from paper
delta_t = 1.75  # Time between interventions
n_samples = 1000  # Reduced for speed
epsilon = 0.5
n_trot = 8  # Fixed Trotter steps (paper uses n_B=2 to 14)
n_interventions = 4  # Number of interventions (n_B)

np.random.seed(42)
features_dataset = np.random.rand(n_samples, n_qubits-1)
perturbed_dataset = features_dataset + epsilon

# Intervention angles (deterministic: sigma_z/sqrt(2))
intervention_angles = [np.pi/2] * n_interventions  # For sigma_z rotations

# -----------------------------
# Chaotic XXZ Kernel
# -----------------------------
@cudaq.kernel
def XXZ_model_chaotic(features: list[float], intervention_angles: list[float], n_trot: int, delta_t: float):
    q = cudaq.qvector(n_qubits)
    
    # Initial state: Encode features with ry gates
    for i in range(1, n_qubits):
        ry(features[i-1], q[i])
    
    # Trotterized evolution
    for t in range(n_trot):
        # XXZ interactions (nearest-neighbor)
        for i in range(n_qubits-1):
            # XX
            cx(q[i], q[i+1])
            rx(delta_t * J, q[i])
            cx(q[i], q[i+1])
            # YY
            rz(math.pi/2, q[i])
            rz(math.pi/2, q[i+1])
            cx(q[i], q[i+1])
            rx(delta_t * J, q[i])
            cx(q[i], q[i+1])
            rz(-math.pi/2, q[i])
            rz(-math.pi/2, q[i+1])
            # ZZ
            cx(q[i], q[i+1])
            rz(delta_t * Delta, q[i+1])
            cx(q[i], q[i+1])
        
        # Next-to-nearest-neighbor interactions
        for i in range(n_qubits-2):
            # ZZ
            cx(q[i], q[i+2])
            rz(h * delta_t, q[i+2])
            cx(q[i], q[i+2])
        
        # Local field on first qubit
        rz(g * delta_t, q[0])
        
        # Deterministic interventions (sigma_z/sqrt(2))
        for i in range(1, n_qubits):
            rz(intervention_angles[t % len(intervention_angles)], q[i])
    
    # Optional: Non-deterministic interventions (measurements)
    # Uncomment to use measurements instead
    # for i in range(1, n_qubits):
    #     mz(q[i])

# -----------------------------
# Partial Trace Function
# -----------------------------
def partial_trace(state, trace_out_indices, n_qubits):
    state = np.array(state)  # Statevector: (2^n_qubits,), qubit 0 is the lowest bit
    dim_total = 2**n_qubits
    dim_trace_out = 2**len(trace_out_indices)
    dim_keep = dim_total // dim_trace_out
    
    # Reshape statevector
    all_qubits = list(range(n_qubits))
    keep_indices = [i for i in all_qubits if i not in trace_out_indices]
    perm = trace_out_indices + keep_indices
    state_reshaped = state.reshape([2]*n_qubits, order='F').transpose(perm).reshape(dim_trace_out, dim_keep)
    
    # Trace out without building the full density matrix
    reduced_rho = np.einsum('ia,ib->ab', state_reshaped, state_reshaped.conj())
    return reduced_rho

# -----------------------------
# PPE Computation
# -----------------------------
def compute_ppe_entanglement(features, intervention_angles, n_trot, delta_t):
    # Generate PPE: Ensemble of output states for different intervention sequences
    intervention_basis = [(0, np.pi/2), (1, -np.pi/2)]  # {sigma_z/sqrt(2), -sigma_z/sqrt(2)}
    ppe_states = []
    ppe_probs = []
    
    # Iterate over all intervention sequences
    for seq in np.ndindex((2,)*n_interventions):  # 2^n_interventions sequences
        angles = [intervention_basis[idx][1] for idx in seq]
        sv = np.array(cudaq.get_state(XXZ_model_chaotic, features, angles, n_trot, delta_t))
        prob = np.sum(np.abs(sv)**2)  # Probability (should be ~1/d_S^n_B for unitary)
        if prob > 1e-10:  # Avoid zero-probability states
            normalized_sv = sv / np.sqrt(prob)
            ppe_states.append(normalized_sv)
            ppe_probs.append(prob)
    
    # Normalize probabilities
    ppe_probs = np.array(ppe_probs) / np.sum(ppe_probs)
    
    # Compute bipartite entanglement for each state
    entropies = []
    bipartition = list(range(n_qubits//2, n_qubits))  # Trace out second half of qubits
    for state in ppe_states:
        rho_reduced = partial_trace(state, bipartition, n_qubits)
        renyi2 = -np.log(np.trace(rho_reduced @ rho_reduced).real)
        entropies.append(renyi2)
    
    # Mean and variance of entanglement
    mean_S = np.sum(ppe_probs * entropies)
    variance_S = np.sum(ppe_probs * (entropies - mean_S)**2)
    return mean_S, np.sqrt(variance_S)

# -----------------------------
# Compute PPE Metrics
# -----------------------------
#cudaq.set_target("state-vector-cpu")  # Use statevector simulator
mean_entropies = []
std_entropies = []

for orig_features, pert_features in zip(features_dataset, perturbed_dataset):
    mean_S_orig, std_S_orig = compute_ppe_entanglement(orig_features, intervention_angles, n_trot, delta_t)
    mean_S_pert, std_S_pert = compute_ppe_entanglement(pert_features, intervention_angles, n_trot, delta_t)
    mean_entropies.append((mean_S_orig + mean_S_pert) / 2)
    std_entropies.append((std_S_orig + std_S_pert) / 2)

# -----------------------------
# Plot Results
# -----------------------------
plt.figure(figsize=(10, 6))
plt.scatter(range(n_samples), mean_entropies, label="Mean Entanglement (Rényi-2)", c='blue')
plt.scatter(range(n_samples), std_entropies, label="Std Dev Entanglement", c='red')
plt.xlabel("Dataset Sample")
plt.ylabel("Entanglement Metrics")
plt.title("PPE Entanglement for Chaotic XXZ Model")
plt.legend()
plt.show()