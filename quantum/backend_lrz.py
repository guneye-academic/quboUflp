"""The IQM devices at LRZ through the Munich Quantum Software Stack (MQSS) Qiskit adapter (pip install mqss-qiskit).

    python quantum/hardware_runner.py <step> --backend module:quantum/backend_lrz.py

The token is read from <repos>/_secrets/iqm_quantum.json (or iqm.json), outside the repository like the IBM token
(ibm_quantum.json): a field "apikey" (as in the
downloaded key file, with "name", "description", "createdAt"), or "token", "api_key", "apiKey"; optionally "backend",
the device name from mqss_check.py, e.g.
    {"name": "Key1", "description": "...", "createdAt": "...", "apikey": "<key>", "backend": "<device name>"}
or, if that file does not exist, from the environment variables MQSS_TOKEN and MQSS_BACKEND. This file holds no secret.

Calibration: get_backend() attaches the newest calibration file in data/hardware/calibration (fetched from qclogin with
quantum/fetch_calibration.py) to the backend's Target: the CZ error of every coupler, the error of the single-qubit gate r
and the readout error of every qubit. Qiskit's layout stage then places a circuit on the best-calibrated qubits, and the
hardware runner records the calibration day and an estimated success probability per circuit. The calibration file numbers
the qubits of the chip (54); qubits without data (NaN, no couplers) are offline, and the online numbering skips them. The
mapped couplers are checked against the backend's coupling map; a mismatch stops the run.
"""
import glob
import math
import re
from datetime import datetime, timezone
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SECRETS_DIR = os.path.join(os.path.dirname(REPO), "_secrets")
IQM_SECRETS = next((p for p in (os.path.join(_SECRETS_DIR, f) for f in ("iqm_quantum.json", "iqm.json")) if os.path.exists(p)),
                   os.path.join(_SECRETS_DIR, "iqm_quantum.json"))


def mqss_config():
    """(token, backend name or None) from the secrets file, else from the environment."""
    if os.path.exists(IQM_SECRETS):
        cfg = json.load(open(IQM_SECRETS))
        token = cfg.get("token") or cfg.get("apikey") or cfg.get("api_key") or cfg.get("apiKey")
        name = cfg.get("backend") or None
        if not token or "PASTE" in token:
            sys.exit(f"No key found in {IQM_SECRETS} (expected a field 'apikey' or 'token').")
        return token, name
    token = os.environ.get("MQSS_TOKEN")
    if not token:
        sys.exit(f"No IQM key: create {IQM_SECRETS} with a field 'apikey', or set the environment variable MQSS_TOKEN.")
    return token, os.environ.get("MQSS_BACKEND") or None


def adapter():
    from mqss.qiskit_adapter import MQSSQiskitAdapter
    return MQSSQiskitAdapter(token=mqss_config()[0])


CAL_DIR = os.path.join(REPO, "data", "hardware", "calibration")
DEFAULT_BACKEND = "EQE1"                                         # Euro-Q-Exa system 1, the resource assigned by LRZ


def newest_calibration_file():
    """The local calibration file of the newest day (the day is taken from the file name)."""
    files = glob.glob(os.path.join(CAL_DIR, "**", "calibration_data_*_active_qubits.json"), recursive=True)
    dated = [(m.group(1), f) for f in files if (m := re.search(r"_(\d{8})_", os.path.basename(f)))]
    return max(dated)[1] if dated else None


def load_calibration(path, coupling_edges):
    """The calibration of a day on the online numbering, checked against the backend's couplings."""
    d = json.load(open(path))
    nan = lambda v: v is None or (isinstance(v, float) and math.isnan(v))
    chip = range(len(d["1q_fidelity"]))
    alive = [q for q in chip if not nan(d["1q_fidelity"][q]) and not nan(d["readout_fidelity"][q])]
    online = {c: i for i, c in enumerate(alive)}
    cz = {}
    for key, f in d["two_q_fidelity"].items():
        a, b = (int(x) for x in key.split(","))
        if a in online and b in online and not nan(f):
            cz[tuple(sorted((online[a], online[b])))] = 1.0 - float(f)
    device = {tuple(sorted(e)) for e in coupling_edges}
    if set(cz) != device:
        sys.exit(f"calibration {os.path.basename(path)} does not match the device: couplers only in the calibration "
                 f"{sorted(set(cz) - device)[:5]}, only in the device {sorted(device - set(cz))[:5]}")
    day = re.search(r"_(\d{8})_", os.path.basename(path)).group(1)
    med = lambda v: float(sorted(v)[len(v) // 2])
    return {"file": os.path.relpath(path, REPO).replace(os.sep, "/"), "day": day, "timestamp": d.get("timestamp"),
            "offline_chip_qubits": [q for q in chip if q not in online],
            "r_error": {online[q]: 1.0 - float(d["1q_fidelity"][q]) for q in alive},
            "readout_error": {online[q]: 1.0 - float(d["readout_fidelity"][q]) for q in alive},
            "cz_error": cz,
            "median": {"cz_fidelity": 1 - med(list(cz.values())),
                       "r_fidelity": 1 - med([1.0 - float(d["1q_fidelity"][q]) for q in alive]),
                       "readout_fidelity": 1 - med([1.0 - float(d["readout_fidelity"][q]) for q in alive]),
                       "T1_us": med([float(d["T1"][q]) for q in alive if not nan(d["T1"][q])]),
                       "T2_echo_us": med([float(d["T2_echo"][q]) for q in alive if not nan(d["T2_echo"][q])])}}


def attach_calibration(backend, cal):
    """Write the calibration's error rates into backend.target (kept durations), so that transpilation is noise-aware."""
    from qiskit.transpiler import InstructionProperties
    t = backend.target

    def put(op, qargs, err):
        if op in t.operation_names and qargs in t[op]:
            old = t[op][qargs]
            t.update_instruction_properties(op, qargs, InstructionProperties(duration=getattr(old, "duration", None), error=err))

    for q, e in cal["r_error"].items():
        put("r", (q,), e)
    for q, e in cal["readout_error"].items():
        put("measure", (q,), e)
    for (a, b), e in cal["cz_error"].items():
        put("cz", (a, b), e); put("cz", (b, a), e)
    backend.calibration_info = {k: v for k, v in cal.items() if k not in ("r_error", "readout_error", "cz_error")}
    return backend


def get_backend(name=None, calibration=True):
    """The MQSS backend named here, in the secrets file or in MQSS_BACKEND (default EQE1, Euro-Q-Exa system 1, the
    resource LRZ assigned), with the newest local calibration attached."""
    name = name or mqss_config()[1] or DEFAULT_BACKEND
    backend = adapter().get_backend(name)
    if calibration:
        path = newest_calibration_file()
        if path is None:
            print("[lrz] no calibration file in data/hardware/calibration: transpiling without error rates "
                  "(run quantum/fetch_calibration.py first)", flush=True)
            return backend
        cal = load_calibration(path, backend.coupling_map.get_edges())
        attach_calibration(backend, cal)
        today = datetime.now(timezone.utc).strftime("%Y%m%d")
        print(f"[lrz] calibration {cal['day']} attached ({len(cal['cz_error'])} couplers, offline chip qubits "
              f"{cal['offline_chip_qubits']}; median CZ fidelity {cal['median']['cz_fidelity']:.4f})"
              + ("" if cal["day"] == today else f" -- NOT today's ({today}): fetch the newest first"), flush=True)
    return backend
