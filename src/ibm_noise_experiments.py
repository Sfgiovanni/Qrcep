"""Measure the effect of IBM device noise on Pauli-Z residual retrieval."""

import argparse
import json
import zlib
from copy import deepcopy
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import PTM, Operator, Pauli, Statevector
from qiskit.transpiler import CouplingMap
from qiskit_aer.noise import NoiseModel, QuantumError
from qiskit_ibm_runtime.fake_provider import FakeSherbrooke
from threadpoolctl import threadpool_limits
from torch import nn

from architecture_experiments import MODELS, learned_kernel
from datasets import chronological_splits
from forecasting import point_forecasts, standardize_history
from qlstm import QUBITS, make_windows, train_qlstm
from qlstm_experiments import LOOKBACK, SPECS, training_windows
from qrc_coherence_experiments import NEIGHBOR_K
from quantum_reservoir import QuantumReservoir
from ratl_comparison import GAIN, NEIGHBORS, TEMPERATURES
from similarity_experiments import (
    LEARNED,
    neighbor_order,
    neighborhoods,
    pair_indices,
    prepare_benchmark,
    ranked_corrections,
    write_results,
)

CONDITIONS = ("ideal_exact", "ideal_shots", "ibm_exact", "ibm_shots")
CONTRASTS = (("ideal_shots", "ideal_exact"), ("ibm_exact", "ideal_exact"),
             ("ibm_shots", "ideal_shots"), ("ibm_shots", "ideal_exact"))
PHYSICAL_QUBITS = tuple(range(10))
PAULIS = np.stack([Pauli(label).to_matrix() for label in ("I", "X", "Y", "Z")])
PAULI_TO_MATRIX = PAULIS.reshape(4, 4).T.astype(np.complex64)


@dataclass
class Device:
    quantum_errors: dict
    readout: dict
    edges: list
    basis: list
    name: str
    calibration: str


def load_device():
    backend = FakeSherbrooke()
    errors = NoiseModel.from_backend(backend).to_dict()["errors"]
    quantum_errors, readout = {}, {}
    for error in errors:
        qubits = tuple(error["gate_qubits"][0])
        if not set(qubits).issubset(PHYSICAL_QUBITS):
            continue
        if error["type"] == "qerror":
            gate = error["operations"][0]
            quantum_errors[gate, qubits] = PTM(QuantumError.from_dict(error).to_quantumchannel()).data.real
        else:
            observed_z = np.asarray(error["probabilities"]) @ np.array([1., -1.])
            readout[qubits[0]] = (observed_z.mean(), (observed_z[0] - observed_z[1]) / 2)
    edges = list(backend.coupling_map.get_edges())
    basis = sorted(set(backend.operation_names) & {"rz", "sx", "x", "id", "ecr"})
    return Device(quantum_errors, readout, edges, basis, backend.name,
                  backend.properties().last_update_date.isoformat())


def compile_circuit(circuit, device, *, restore_layout=False):
    n = circuit.num_qubits
    physical = PHYSICAL_QUBITS[:n]
    compact = {q: i for i, q in enumerate(physical)}
    coupling = CouplingMap([(compact[a], compact[b]) for a, b in device.edges
                            if a in compact and b in compact])
    settings = {"basis_gates": device.basis, "coupling_map": coupling, "initial_layout": list(range(n)),
                "seed_transpiler": 2026, "optimization_level": 3}
    compiled = transpile(circuit, **settings)
    layout = compiled.layout.final_index_layout()
    if restore_layout and layout != list(range(n)):
        # Restore the layout with actual, noisy native gates before reuse.
        permutation = np.argsort(layout).tolist()
        restoration = QuantumCircuit(n)
        for expected in range(n):
            current = permutation.index(expected)
            while current > expected:
                restoration.swap(current - 1, current)
                permutation[current - 1], permutation[current] = permutation[current], permutation[current - 1]
                current -= 1
        restored_gates = transpile(restoration, **{**settings, "optimization_level": 0})
        if restored_gates.layout.final_index_layout() != list(range(n)):
            raise ValueError("The final physical swaps must preserve their wire labels.")
        compiled = compiled.compose(restored_gates)
        layout = list(range(n))
    return compiled, layout


def transfers(circuit, device, *, noisy):
    for instruction in circuit.data:
        gate = instruction.operation
        if gate.name == "barrier":
            continue
        qubits = [circuit.find_bit(q).index for q in instruction.qubits]
        matrix = PTM(Operator(gate)).data.real
        if noisy:
            channel = device.quantum_errors.get((gate.name, tuple(PHYSICAL_QUBITS[q] for q in qubits)))
            if channel is not None:
                matrix = channel @ matrix
            elif gate.name == "ecr":
                raise ValueError(f"Missing IBM calibration for ECR on {qubits}.")
        yield tuple(circuit.num_qubits - 1 - q for q in reversed(qubits)), matrix


def apply_transfer(tensor, axes, matrix):
    """Apply the local Pauli transfer matrix over the circuit's qubit axes."""
    front = tuple(range(len(axes)))
    source = np.moveaxis(tensor, axes, front)
    result = matrix.astype(tensor.dtype, copy=False) @ source.reshape(len(matrix), -1)
    return np.moveaxis(result.reshape(source.shape), front, axes)


def observable_coefficients(n, output_wire, operations, offset, gain):
    coeffs = np.zeros((4,) * n, dtype=np.float32 if n >= 8 else np.float64)
    digits = [0] * n
    coeffs[tuple(digits)] = offset
    digits[n - 1 - output_wire] = 3
    coeffs[tuple(digits)] = gain
    for axes, matrix in reversed(operations):
        coeffs = apply_transfer(coeffs, axes, matrix.T)
    return coeffs


def operator_matrix(coefficients):
    n = coefficients.ndim
    values = coefficients
    for axis in range(n):
        moved = np.moveaxis(values, axis, 0)
        values = (PAULI_TO_MATRIX @ moved.reshape(4, -1)).reshape(moved.shape)
        values = np.moveaxis(values, 0, axis)
    interleaved = values.reshape((2, 2) * n)
    return interleaved.transpose((*range(0, 2*n, 2), *range(1, 2*n, 2))).reshape(2**n, 2**n)


def effective_readout(compiled, layout, device, measure_wires, *, noisy=True, basis=None):
    operations = list(transfers(compiled, device, noisy=noisy))
    effective = []
    for logical in measure_wires:
        output_wire = layout[logical]
        offset, gain = device.readout[PHYSICAL_QUBITS[output_wire]] if noisy else (0., 1.)
        coeffs = observable_coefficients(compiled.num_qubits, output_wire, operations, offset, gain)
        observable = operator_matrix(coeffs)
        # The inputs to these trained circuits are real amplitudes.
        if basis is not None:
            observable = basis.T @ observable @ basis
        effective.append(observable.real)
    return np.array(effective)


def sampled_z(expectations, shots, rng):
    probability = np.clip((expectations + 1) / 2, 0, 1)
    return (2 * rng.binomial(shots, probability) / shots - 1).astype(np.float32)


def qultsf_circuit(model):
    circuit = QuantumCircuit(model.qubits)
    for layer, rotations in enumerate(model.rotations.detach().numpy()):
        for j, (phi, theta, omega) in enumerate(rotations):
            q = model.qubits - 1 - j
            circuit.rz(float(phi), q)
            circuit.ry(float(theta), q)
            circuit.rz(float(omega), q)
        distance = layer % (model.qubits - 1) + 1
        for j in range(model.qubits):
            circuit.cx(model.qubits - 1 - j, model.qubits - 1 - (j + distance) % model.qubits)
    return circuit


def amplitude_basis(model):
    source = np.column_stack((model.encoder.weight.detach().numpy(), model.encoder.bias.detach().numpy(),
                              model.zero_state.numpy())).astype(float)
    return np.linalg.qr(source, mode="reduced")


def amplitude_readout(windows, upper, readout):
    coordinates = windows @ upper[:, :-2].T + upper[:, -2]
    norm = np.linalg.norm(coordinates, axis=1, keepdims=True)
    normalized = np.divide(coordinates, norm, out=np.broadcast_to(upper[:, -1], coordinates.shape).copy(),
                           where=norm > 0)
    return np.einsum("ni,qij,nj->nq", normalized, readout, normalized, optimize=True)


def qlstm_circuits(model):
    for angles in model.quantum.rotations.detach().numpy():
        circuit = QuantumCircuit(QUBITS)
        for q in range(QUBITS):
            circuit.cx(q, (q + 1) % QUBITS)
        for q, angle in enumerate(angles):
            circuit.ry(float(angle), q)
        yield circuit


class MeasuredGates(nn.Module):
    """Insert the compiled readout into the existing QLSTM recurrence."""

    def __init__(self, original, matrices, shots):
        super().__init__()
        self.original = original
        self.rotations = original.rotations
        self.operators = torch.as_tensor(matrices, dtype=original.rotations.dtype) if matrices is not None else None
        self.shots = shots
        self.generator = torch.Generator()

    def forward(self, context, cos, sin, *, return_state=False):
        if return_state:
            raise ValueError("Measured gates expose Pauli-Z expectations.")
        if self.operators is None:
            expectation = self.original(context, cos, sin)
        else:
            angles = self.original.encoded_angles(context)
            amplitudes = torch.where(self.original.bits, angles.sin().unsqueeze(-2),
                                     angles.cos().unsqueeze(-2)).prod(dim=-1)
            expectation = torch.einsum("ngi,gqij,ngj->ngq", amplitudes, self.operators, amplitudes)
        if not self.shots:
            return expectation
        prob = ((expectation + 1) / 2).clamp(0, 1)
        count = torch.binomial(torch.full_like(prob, self.shots), prob, generator=self.generator)
        return 2 * count / self.shots - 1


@dataclass
class ReservoirChannel:
    reservoir: QuantumReservoir
    propagation: np.ndarray
    readout: np.ndarray


def compile_reservoir(reservoir, device, *, noisy=True):
    n = reservoir.config.qubits
    circuit = QuantumCircuit(n)
    circuit.append(UnitaryGate(reservoir.unitary), list(range(n)))
    compiled, layout = compile_circuit(circuit, device, restore_layout=True)
    channel = np.eye(4**n).reshape((4,) * n + (4**n,))
    for axes, transfer in transfers(compiled, device, noisy=noisy):
        channel = apply_transfer(channel, axes, transfer)
    readout = np.array([device.readout[PHYSICAL_QUBITS[layout[q]]] if noisy else (0., 1.)
                        for q in reversed(range(n))])
    return ReservoirChannel(reservoir, channel.reshape(4**n, 4**n), readout), compiled


def reservoir_readout(channel, inputs):
    reservoir = channel.reservoir
    n, nodes = reservoir.config.qubits, reservoir.config.virtual_nodes
    if reservoir.config.observables != "Z" or reservoir.config.correlations:
        raise ValueError("This experiment uses single-qubit Z readouts.")
    readout_indices = 3 * 4 ** np.arange(n - 1, -1, -1)
    coefficients = np.prod(np.array([1., 0., 0., 1.])[np.array(list(np.ndindex(*([4] * n))))], axis=1)
    encoded = np.stack([reservoir.encode(x) for x in inputs])
    injections = np.einsum("pij,tji->tp", PAULIS, encoded).real
    features = np.empty((len(inputs), nodes, n))
    for t, injection in enumerate(injections):
        coefficients = np.outer(injection, coefficients[:4**(n - 1)]).ravel()
        for j in range(nodes):
            coefficients = channel.propagation @ coefficients
            features[t, j] = channel.readout[:, 0] + channel.readout[:, 1] * coefficients[readout_indices]
    return features.reshape(len(inputs), -1)


def circuit_info(circuit, layout=None):
    info = {"qubits": circuit.num_qubits, "depth": circuit.depth(), "gates": dict(circuit.count_ops())}
    if layout is not None:
        info["logical_to_physical"] = [PHYSICAL_QUBITS[q] for q in layout]
    return info


def train_for_seed(train, horizons, seed, readouts, epochs, shots, device, *, frozen_models=None):
    train_x, train_y = training_windows(train, horizons)
    batch_size = min(384, max(32, len(train_x) // 12))
    names = ("QLSTM", "QuLTSF")
    models = ({name: train_qlstm(train_x, train_y, seed, epochs, batch_size, model_type=LEARNED[name])[0]
               for name in names} if frozen_models is None else {name: frozen_models[name] for name in names})
    info = {"QRC": []}
    reservoirs = {}
    for config in dict.fromkeys(config for config, _ in readouts.values()):
        reservoir = QuantumReservoir(config, seed)
        channel, circuit = compile_reservoir(reservoir, device)
        ideal_channel, _ = compile_reservoir(reservoir, device, noisy=False)
        values = train_x[0]
        np.testing.assert_allclose(reservoir_readout(ideal_channel, values),
                                   reservoir.transform(values)[0], atol=2e-6, rtol=0)
        reservoirs[config] = channel
        info["QRC"].append({"configuration": repr(config), **circuit_info(circuit)})

    compiled_gates = [compile_circuit(circuit, device) for circuit in qlstm_circuits(models["QLSTM"])]
    noisy = np.stack([effective_readout(c, layout, device, range(QUBITS)) for c, layout in compiled_gates])
    ideal = np.stack([effective_readout(c, layout, device, range(QUBITS), noisy=False)
                      for c, layout in compiled_gates])
    qlstm = {}
    native = models["QLSTM"]
    for name, matrices, count in (("ideal_shots", None, shots), ("ibm_exact", noisy, 0), ("ibm_shots", noisy, shots)):
        updated = deepcopy(native)
        updated.quantum = MeasuredGates(updated.quantum, matrices, count)
        qlstm[name] = updated
    # Check circuit equivalence in float64. The recurrence amplifies
    # float32 roundoff differently in the two equivalent gate evaluations.
    native_check = deepcopy(native).double()
    compiled_check = deepcopy(native_check)
    compiled_check.quantum = MeasuredGates(compiled_check.quantum, ideal, 0)
    with torch.inference_mode():
        sample = torch.as_tensor(train_x[:16], dtype=torch.float64)
        _, reference = native_check(sample)
        _, compiled_reference = compiled_check(sample)
        torch.testing.assert_close(compiled_reference, reference, atol=1e-9, rtol=0)
    info["QLSTM"] = [circuit_info(c, layout) for c, layout in compiled_gates]

    qultsf = models["QuLTSF"]
    qc, layout = compile_circuit(qultsf_circuit(qultsf), device)
    basis, upper = amplitude_basis(qultsf)
    measure = reversed(range(qultsf.qubits))
    noisy_qultsf = effective_readout(qc, layout, device, measure, basis=basis.astype(np.float32))
    # Check wire ordering with the whole compiled circuit on a few real keys.
    with torch.inference_mode():
        x = torch.as_tensor(train_x[:3], dtype=torch.float32)
        _, wanted = qultsf(x)
        amplitudes = qultsf.encoder(x).numpy()
    signs = qultsf.z_sign.numpy()
    for initial, expected in zip(amplitudes, wanted.numpy()):
        vector = Statevector(initial.astype(complex) / np.linalg.norm(initial.astype(complex))).evolve(qc)
        positions = sum(((np.arange(len(initial)) >> j) & 1) << k for j, k in enumerate(layout))
        np.testing.assert_allclose(np.abs(vector.data[positions])**2 @ signs, expected, atol=5e-6, rtol=0)
    info["QuLTSF"] = circuit_info(qc, layout)
    return models, reservoirs, qlstm, (upper, noisy_qultsf), info


@dataclass
class Case:
    values: np.ndarray
    residuals: dict
    qrc_keys: dict
    learned_keys: dict


@torch.inference_mode()
def make_case(values, subject, seed, fitted, horizons, readouts, shots):
    models, reservoirs, qlstm, (upper, readout), _ = fitted
    train, _, _ = chronological_splits(len(values))
    normalized, center, scale = standardize_history(values, train)
    windows = np.ascontiguousarray(make_windows(normalized, LOOKBACK), dtype=np.float32)
    tensor = torch.from_numpy(windows)
    realization = zlib.crc32(f"{seed}:{subject}".encode())

    residuals = {h: {} for h in horizons}
    keys = {}
    for name, model in models.items():
        forecast, exact = [torch.cat(items).numpy() for items in zip(*(model(x) for x in tensor.split(1024)))]
        if name == "QLSTM":
            variants = {"ideal_exact": exact}
            for condition, measured in qlstm.items():
                measured.quantum.generator.manual_seed(realization)
                variants[condition] = torch.cat([measured(x)[1] for x in tensor.split(1024)]).numpy()
        else:
            ibm = amplitude_readout(windows, upper, readout)
            variants = readout_variants(exact, ibm, shots, realization)
        keys[name] = {mode: np.pad(key, ((LOOKBACK - 1, 0), (0, 0))) for mode, key in variants.items()}
        for column, horizon in enumerate(horizons):
            start = LOOKBACK - 1 + horizon
            point = forecast[:-horizon, column].astype(float) * scale + center
            residuals[horizon][name] = np.pad(values[start:] - point, (start, 0), constant_values=np.nan)[:, None]

    qrc = {config: readout_variants(channel.reservoir.transform(normalized)[0],
                                   reservoir_readout(channel, normalized), shots, realization)
           for config, channel in reservoirs.items()}
    for horizon, (config, alpha) in readouts.items():
        _, error, _, _ = point_forecasts(values, train, horizon, seed, "qrc",
                                          quantum_config=config, ridge_alpha=alpha,
                                          quantum_features=qrc[config]["ideal_exact"])
        residuals[horizon]["QRC"] = error[:, None]
    return Case(values, residuals, qrc, keys)


def readout_variants(ideal, ibm, shots, seed):
    return {"ideal_exact": ideal, "ibm_exact": ibm,
            "ideal_shots": sampled_z(ideal, shots, np.random.default_rng(seed)),
            "ibm_shots": sampled_z(ibm, shots, np.random.default_rng(seed))}


def retrieval_batches(case, horizons, readouts, memory_size, validation):
    batches = {(h, m): b for h, m, b in neighborhoods(case.values, horizons, memory_size, validation)}
    query, history, indices = pair_indices(batches, len(case.values))
    learned = {name: {mode: learned_kernel("rbf", features, query, history)
                      for mode, features in variants.items()}
               for name, variants in case.learned_keys.items()}
    for config, features in case.qrc_keys.items():
        group = {key: batch for key, batch in batches.items() if readouts[key[0]][0] == config}
        q, h, positions = pair_indices(group, len(case.values))
        qrc = {mode: learned_kernel("rbf", values, q, h) for mode, values in features.items()}
        for (horizon, memory), batch in group.items():
            keys = {mode: scores[positions[horizon, memory]] for mode, scores in qrc.items()}
            yield horizon, memory, "QRC", batch, keys
            for name, variants in learned.items():
                keys = {mode: scores[indices[horizon, memory]] for mode, scores in variants.items()}
                yield horizon, memory, name, batch, keys


def tune(cases, horizons, readouts, memory_size):
    totals, count = {}, 0
    gains = np.asarray(GAIN)[:, None, None]
    for _, _, case in cases:
        for h, m, model, batch, kernels in retrieval_batches(case, horizons, readouts, memory_size, True):
            residuals = case.residuals[h][model]
            base = residuals[batch.targets, 0]
            for condition, kernel in kernels.items():
                delta = ranked_corrections(batch, residuals, kernel, TEMPERATURES)[..., 0]
                cross = np.einsum("t,tkp->kp", base, delta) / len(base)
                variance = np.einsum("tkp,tkp->kp", delta, delta) / len(base)
                key = h, m, model, condition
                totals[key] = totals.get(key, 0) + np.mean(base**2) - 2 * gains * cross + gains**2 * variance
        count += 1

    choices, rows = {}, []
    for key, total in totals.items():
        g, k, t = np.unravel_index(total.argmin(), total.shape)
        choices[key] = GAIN[g], k, t
        h, m, model, condition = key
        rows.append({"horizon": h, "memory": m, "model": model, "representation": condition,
                     "gamma": GAIN[g], "neighbors": NEIGHBORS[k], "temperature": TEMPERATURES[t],
                     "validation_mse": total[g, k, t] / count})
    return choices, pd.DataFrame(rows)


def test_cases(cases, horizons, readouts, memory_size, choices):
    rows, diagnostics = [], []
    for subject, seed, case in cases:
        _, _, start = chronological_splits(len(case.values))
        observed = case.values[start:]
        scale = observed[np.isfinite(observed)].std()
        if scale <= 0 or not np.isfinite(scale):
            raise ValueError(f"Invalid observed test scale for {subject}.")
        for h, m, model, batch, kernels in retrieval_batches(case, horizons, readouts, memory_size, False):
            info = {"subject": subject, "seed": seed, "model": model, "horizon": h,
                    "memory": m, "n_test": len(batch.targets)}
            residuals = case.residuals[h][model]
            target = residuals[batch.targets, 0]
            rmse = np.sqrt(np.mean(target**2))
            rows.append({**info, "representation": "none", "similarity": "none",
                         "settings": "baseline", "rmse": rmse, "nrmse": rmse / scale})
            ideal_top = neighbor_order(batch, kernels["ideal_exact"])[:, :NEIGHBOR_K]
            ideal_mask = np.zeros(batch.labels.shape, dtype=bool)
            np.put_along_axis(ideal_mask, ideal_top, np.take_along_axis(batch.valid, ideal_top, axis=1), axis=1)
            for condition, kernel in kernels.items():
                order = neighbor_order(batch, kernel)
                top = order[:, :NEIGHBOR_K]
                valid = np.take_along_axis(batch.valid, top, axis=1)
                hits = np.take_along_axis(ideal_mask, top, axis=1) & valid
                overlap = np.divide(hits.sum(axis=1), valid.sum(axis=1), out=np.full(len(top), np.nan),
                                    where=valid.any(axis=1))
                differences = residuals[np.take_along_axis(batch.labels, top, axis=1), 0] - target[:, None]
                diagnostics.append({**info, "representation": condition, "overlap_at_32": np.nanmean(overlap),
                                    "donor_nrmse": np.sqrt(np.mean(differences[valid]**2)) / scale})
                delta = ranked_corrections(batch, residuals, kernel, TEMPERATURES, order=order)[..., 0]
                for setting, key in (("matched", "ideal_exact"), ("tuned", condition)):
                    gain, k, t = choices[h, m, model, key]
                    rmse = np.sqrt(np.mean((target - gain * delta[:, k, t])**2))
                    rows.append({**info, "representation": condition, "similarity": "rbf",
                                 "settings": setting, "rmse": rmse, "nrmse": rmse / scale})
    return pd.DataFrame(rows), pd.DataFrame(diagnostics)


def run(dataset, args):
    device = load_device()
    info = {}

    def real_provider(train, test, horizons, seeds, readouts, epochs):
        fitted = {}
        for seed in seeds:
            fitted[seed] = train_for_seed(train, horizons, seed, readouts, epochs, args.shots, device)
            info[str(seed)] = fitted[seed][-1]
            print(f"Trained and calibrated models for seed {seed}", flush=True)

        def cases(cohort):
            for i, (subject, values) in enumerate(cohort.items(), start=1):
                for seed in seeds:
                    yield subject, seed, make_case(values, subject, seed, fitted[seed], horizons, readouts, args.shots)
                if i % 8 == 0:
                    print(f"Processed {i}/{len(cohort)} records", flush=True)
        return cases(train), cases(test)

    benchmark = prepare_benchmark(dataset, args.bundles, args.epochs, real_provider=real_provider)
    settings = benchmark.horizons, benchmark.readouts, benchmark.memory_size
    print(f"Tuning retrieval on {dataset}", flush=True)
    choices, selection = tune(benchmark.validation, *settings)
    print(f"Testing frozen forecasts on {dataset}", flush=True)
    metrics, neighbors = test_cases(benchmark.holdout, *settings, choices)
    benchmark.metadata.update(backend=device.name, calibration=device.calibration,
                              physical_qubits=PHYSICAL_QUBITS, shots_per_observable=args.shots,
                              matched_reference="ideal_exact", conditions=CONDITIONS,
                              qiskit_versions={p: version(p) for p in ("qiskit", "qiskit-aer", "qiskit-ibm-runtime")})
    write_results(args.output, benchmark, selection, metrics, extra_groups=("settings",))
    neighbors["horizon"] *= benchmark.period
    neighbors["horizon_unit"] = benchmark.unit
    neighbors.to_csv(args.output / "neighbors.csv", index=False)
    (args.output / "circuits.json").write_text(json.dumps(info, indent=2) + "\n")


def paired_intervals(metrics):
    results = []
    relevant = metrics[metrics.settings.isin(("matched", "tuned"))]
    for (model, memory, setting), rows in relevant.groupby(["model", "memory", "settings"]):
        per_subject = rows.groupby(["dataset", "subject", "representation"]).nrmse.mean().unstack()
        differences = np.column_stack([per_subject[a] - per_subject[b] for a, b in CONTRASTS])
        per_subject = pd.DataFrame(differences, index=per_subject.index)
        observed, draws = {}, {}
        rng = np.random.default_rng(20261208)
        for dataset, group in per_subject.groupby(level="dataset"):
            values = group.to_numpy()
            sample = rng.integers(len(values), size=(4000, len(values)))
            observed[dataset] = values.mean(axis=0)
            draws[dataset] = values[sample].mean(axis=1)
        for scope, datasets in {**{name: (name,) for name in SPECS}, "all": tuple(SPECS)}.items():
            average = np.mean([observed[d] for d in datasets], axis=0)
            low, high = np.quantile(np.mean([draws[d] for d in datasets], axis=0), (0.025, 0.975), axis=0)
            for (condition, reference), effect, lower, upper in zip(CONTRASTS, average, low, high):
                results.append({"scope": scope, "model": model, "memory": memory, "settings": setting,
                                "condition": condition, "reference": reference, "delta_nrmse": effect,
                                "ci95_lower": lower, "ci95_upper": upper})
    return pd.DataFrame(results)


def plot_results(intervals, output):
    import matplotlib.pyplot as plt

    labels = {"glucose": "Glicose", "ptb-xl": "PTB-XL", "bidmc": "BIDMC", "chbmit": "CHB-MIT", "all": "Média"}
    data = intervals.query("memory == 'online' and condition == 'ibm_shots' and reference == 'ideal_shots'")
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(10.5, 4.2), layout="constrained")
    indices = np.arange(len(labels))
    for ax, model in zip(axes, MODELS):
        ax.set_title(model, loc="left", fontweight="bold")
        for setting, label, offset, color in (("matched", "Parâmetros fixos", -0.11, "#2d537a"),
                                              ("tuned", "Ajuste por condição", 0.11, "#be592b")):
            rows = data[data.settings.eq(setting) & data.model.eq(model)].set_index("scope").loc[list(labels)]
            err = np.maximum(0, [rows.delta_nrmse - rows.ci95_lower, rows.ci95_upper - rows.delta_nrmse])
            ax.errorbar(rows.delta_nrmse, indices + offset, xerr=err, fmt="o", color=color,
                        capsize=3, label=label)
        ax.axvline(0, color="0.5", linestyle="--", linewidth=1)
        ax.grid(axis="x", alpha=0.2)
        ax.set_yticks(indices, labels.values())
    axes[0].invert_yaxis()
    axes[-1].legend(fontsize=8, loc="best", frameon=False)
    fig.supxlabel("ΔNRMSE entre simulação IBM e ideal com o mesmo número de medições")
    for extension in ("png", "pdf"):
        fig.savefig(output / f"ibm_noise.{extension}", dpi=180)
    plt.close(fig)


def report(root):
    metrics = pd.concat([pd.read_csv(root / d / "metrics.csv", dtype={"subject": str}).assign(dataset=d)
                         for d in SPECS], ignore_index=True)
    neighbors = pd.concat([pd.read_csv(root / d / "neighbors.csv", dtype={"subject": str}).assign(dataset=d)
                           for d in SPECS], ignore_index=True)
    keys = ["dataset", "model", "horizon", "horizon_unit", "memory", "representation"]
    score_keys = [*keys, "settings"]
    if metrics.duplicated([*score_keys, "subject", "seed"]).any() or not np.isfinite(metrics.nrmse).all():
        raise ValueError("Invalid or duplicated test results.")
    scores = metrics.groupby([*score_keys, "subject"]).nrmse.mean().groupby(score_keys).mean().reset_index()
    scores.to_csv(root / "comparison.csv", index=False)
    diagnostics = neighbors.groupby([*keys, "subject"])[["overlap_at_32", "donor_nrmse"]].mean()
    diagnostics.groupby(keys).mean().reset_index().to_csv(root / "neighbor_summary.csv", index=False)
    intervals = paired_intervals(metrics)
    intervals.to_csv(root / "paired_intervals.csv", index=False)
    plot_results(intervals, root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--dataset", choices=tuple(SPECS))
    actions.add_argument("--report", type=Path)
    parser.add_argument("--bundles", type=Path, default=Path("/tmp/qrescp-qlstm"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--shots", type=int, default=1024)
    args = parser.parse_args()
    if args.report:
        report(args.report)
    elif args.output is None:
        parser.error("A dataset run requires --output.")
    elif min(args.shots, args.epochs) < 1:
        parser.error("Shot and epoch counts must be positive.")
    else:
        with threadpool_limits(limits=1):
            torch.set_num_threads(1)
            run(args.dataset, args)


if __name__ == "__main__":
    main()
