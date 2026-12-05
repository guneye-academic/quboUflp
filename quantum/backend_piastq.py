"""PIAST-Q, the AQT trapped-ion computer at PCSS Poznan (20 qubits), through the Open QAPI client (pip install pcss-qapi).

    python quantum/hardware_runner.py <step> --backend module:quantum/backend_piastq.py

Requires the PCSS VPN (OpenVPN with the LDAP login). The API token, generated in the Open QAPI dashboard under API TOKEN,
is read from <repos>/_secrets/piastq.json, outside the repository like the IBM and IQM keys:
    {"token": "<API token>"}
or, if that file does not exist, from the environment variable PIASTQ_TOKEN. This file holds no secret.

The device as pcss-qapi 0.4.1 presents it: native gates R(theta, phi), RZ and RXX (Moelmer-Soerensen), no coupling map
(all-to-all), one circuit per job, at most 2,000 shots per circuit; quota per group and member, counted in shots or in
device time (quantum/piastq_check.py prints it). The client is attached to the backend as backend.qapi_client.

Server limits found in use: at most 200 shots per job (the library allows 2,000, the server rejects more); billing about
1.7 s per job plus 84 ms per shot (30 November 2026).

Calibration: get_backend() replaces the backend's target, which has no per-qubit data, by one built from the newest PCSS
benchmark file in data/hardware/calibration/piastq (piastq_YYYY-MM-DD.json, from the dashboard's "Download benchmarks"):
the R error of each ion, the RXX (Moelmer-Soerensen) error of each of the 190 ion pairs, the SPAM error, and the gate
durations. The transpiler then places a circuit on the best-calibrated ions; the device is all-to-all, so any placement
is executable. backend.calibration_info records the file and its medians.
"""
import glob
import re
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SECRETS = os.path.join(os.path.dirname(REPO), "_secrets", "piastq.json")


def token():
    if os.path.exists(SECRETS):
        t = json.load(open(SECRETS)).get("token")
        if not t or "PASTE" in t:
            sys.exit(f"No token in {SECRETS} (expected a field 'token').")
        return t
    t = os.environ.get("PIASTQ_TOKEN")
    if not t:
        sys.exit(f"No PIAST-Q token: create {SECRETS} with a field 'token', or set the environment variable PIASTQ_TOKEN.")
    return t


def client():
    """The Open QAPI client, authenticated with the token (the token is not saved in the library's credential store)."""
    try:
        from pcss_qapi import OpenQAPI
    except ImportError:
        sys.exit("pcss-qapi is not installed in this Python: pip install pcss-qapi")
    try:
        return OpenQAPI(token=token(), use_credential_store=False)
    except Exception as e:                                   # connection refused / timeout without the VPN, or a bad token
        sys.exit(f"Could not reach Open QAPI: {type(e).__name__}: {e}\nIs the PCSS VPN connected, and is the token valid?")


def wait_result(job, poll_timeout=60, wait=5, max_wait=10800):
    """job.result() with a longer HTTP timeout per status poll (the library's 3 s times out over the VPN), retrying a
    poll that times out instead of giving up; the job keeps running on the device in any case."""
    import time
    job.timeout = poll_timeout
    deadline = time.time() + max_wait
    while True:
        try:
            return job.result(timeout=max(1, deadline - time.time()), wait=wait)
        except Exception as e:
            if "Timeout" in type(e).__name__ and "Job" not in type(e).__name__ and time.time() < deadline:
                print(f"[piastq] status poll timed out ({type(e).__name__}); retrying ...", flush=True)
                time.sleep(wait)
                continue
            raise


def reattach(backend, job_id, circuit, shots):
    """A job object for a job submitted earlier (by id), so that its result can be collected instead of resubmitting it."""
    from aqt_connector.models.arnica.response_bodies.jobs import RRQueued
    from pcss_qapi.aqt_resource import PIAST_Q_CloudJob
    from qiskit_aqt_provider._cloud.job_metadata import CloudJobMetadata
    return PIAST_Q_CloudJob(backend.open_qapi, CloudJobMetadata(job_id=job_id, shots=shots, backend_name=backend.name,
                                                               circuits=[circuit], initial_state=RRQueued(), memory=False))


CAL_DIR = os.path.join(REPO, "data", "hardware", "calibration", "piastq")
MAX_SHOTS_PER_JOB = 200


def newest_calibration_file():
    files = [(m.group(1), f) for f in glob.glob(os.path.join(CAL_DIR, "piastq_*.json"))
             if (m := re.search(r"piastq_(\d{4}-\d{2}-\d{2})\.json$", os.path.basename(f)))]
    return max(files)[1] if files else None


def calibrated_target(path, num_qubits=20):
    """A Target with the benchmark's error rates: R per ion, RXX per pair (both orders), SPAM per ion, RZ virtual."""
    from qiskit.circuit import Measure, Parameter
    from qiskit.circuit.library import RGate, RXXGate, RZGate
    from qiskit.transpiler import InstructionProperties, Target
    c = json.load(open(path))["vendor"]["characterisation"]
    us = 1e-6
    e1 = {int(q): 1 - v["value"] / 100 for q, v in c["single_qubit_gate_fidelity"].items()}
    e2 = {tuple(p["qubits"]): 1 - p["value"] / 100 for p in c["two_qubit_gate_fidelity"]}
    spam = 1 - c["spam_fidelity_lower_bound"] / 100
    t1q, t2q, tro = c["single_qubit_gate_duration_micros"] * us, c["two_qubit_gate_duration_micros"] * us, c["readout_time_micros"] * us
    target = Target(num_qubits=num_qubits)
    target.add_instruction(RZGate(Parameter("λ")), {(q,): InstructionProperties(duration=0.0, error=0.0) for q in range(num_qubits)})
    target.add_instruction(RGate(Parameter("θ"), Parameter("φ")),
                           {(q,): InstructionProperties(duration=t1q, error=e1.get(q, 1e-3)) for q in range(num_qubits)})
    pairs = {}
    for (a, b), e in e2.items():
        pairs[(a, b)] = InstructionProperties(duration=t2q, error=e)
        pairs[(b, a)] = InstructionProperties(duration=t2q, error=e)
    target.add_instruction(RXXGate(Parameter("θ")), pairs)
    target.add_instruction(Measure(), {(q,): InstructionProperties(duration=tro, error=spam) for q in range(num_qubits)})
    v = sorted(e2.values())
    info = {"file": os.path.relpath(path, REPO).replace(os.sep, "/"), "day": c.get("updated_at", "")[:10],
            "median": {"rxx_fidelity": 1 - v[len(v) // 2], "r_fidelity": 1 - sorted(e1.values())[len(e1) // 2],
                       "spam_fidelity": 1 - spam}, "pairs": len(e2)}
    return target, info


def get_backend(calibration=True):
    """The PIAST-Q backend for the hardware runner, with the authenticated client attached and, if a benchmark file
    exists, the calibrated target in place of the library's uniform one."""
    c = client()
    backend = c.piast_q_backend()
    backend.qapi_client = c
    if calibration:
        path = newest_calibration_file()
        if path:
            backend._target, backend.calibration_info = calibrated_target(path, backend.target.num_qubits)
            print(f"[piastq] calibration {backend.calibration_info['day']} attached ({backend.calibration_info['pairs']} "
                  f"pairs, median RXX fidelity {backend.calibration_info['median']['rxx_fidelity']:.3f})", flush=True)
        else:
            print("[piastq] no benchmark file in data/hardware/calibration/piastq: uniform target", flush=True)
    return backend
