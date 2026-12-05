"""Template: return a Qiskit backend for Euro-Q-Exa (IQM Radiance, LRZ) to hardware_runner.py.

Use:  python quantum/hardware_runner.py probe --backend module:quantum/backend_lrz.py
Copy this file to backend_lrz.py (not committed) and fill in the access details from the LRZ / Munich Quantum
Software Stack (MQSS) documentation you received with the allocation. Two common routes are sketched below; keep the
one that matches your access and delete the other. Never write tokens into this file: read them from the environment.
"""
import os


def get_backend():
    # --- Route A: Munich Quantum Software Stack Qiskit adapter (name and arguments per the LRZ documentation) ---
    # from mqss.qiskit_adapter import MQSSQiskitAdapter            # placeholder import: check the LRZ docs
    # adapter = MQSSQiskitAdapter(token=os.environ["MQSS_TOKEN"])
    # return adapter.get_backend("EuroQExa")                        # placeholder device name: check the LRZ docs

    # --- Route B: IQM's Qiskit provider (qiskit-iqm), if LRZ exposes an IQM server URL ---
    # from iqm.qiskit_iqm import IQMProvider
    # provider = IQMProvider(os.environ["IQM_SERVER_URL"])          # token via IQM_TOKEN or a token file, per IQM docs
    # return provider.get_backend()

    raise NotImplementedError("Fill in get_backend() with the access route from the LRZ documentation.")
