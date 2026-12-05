"""Download the daily calibration data of EQE1 (Euro-Q-Exa) from qclogin.srv.lrz.de over SSH (pip install paramiko).

LRZ pushes the data to /opt/calibration-data/eqe1 every morning at 7 am, in subfolders (2026/11/...): per day a file
calibration_data_Euro-Q-Exa_YYYYMMDD_active_qubits.json and the layout images eqe1_layout_{calibration,online}_YYYY-MM-DD.png.
All files are copied anew each morning, so their file times are equal; the day is taken from the file name. The login is
read from
<repos>/_secrets/lrz_ssh.json, outside the repository like the tokens:
    {"username": "<LRZ user>", "password": "<optional>", "key_file": "<optional path to a private key>"}
Without a password the SSH key (key_file, or the default key / SSH agent) is used. If the server asks for a one-time code
(two-factor), the script asks for it at the prompt.

    python quantum/fetch_calibration.py --list               the newest days' files, with their paths
    python quantum/fetch_calibration.py                      download the newest day's files -> data/hardware/calibration/
    python quantum/fetch_calibration.py --date 20261121      download the files of a given day (e.g. that of a run)
    python quantum/fetch_calibration.py --name <path>        download a given file, path as --list shows it
"""
import argparse
import getpass
import re
import json
import os
import stat
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SECRETS = os.path.join(os.path.dirname(REPO), "_secrets", "lrz_ssh.json")
HOST, REMOTE = "qclogin.srv.lrz.de", "/opt/calibration-data/eqe1"
OUT = os.path.join(REPO, "data", "hardware", "calibration")


def connect():
    import paramiko
    if not os.path.exists(SECRETS):
        sys.exit(f"Create {SECRETS} with a field 'username' (and optionally 'password' or 'key_file').")
    cfg = json.load(open(SECRETS))
    user, password, key_file = cfg.get("username"), cfg.get("password") or None, cfg.get("key_file") or None
    if not user:
        sys.exit(f"No 'username' in {SECRETS}.")
    transport = paramiko.Transport((HOST, 22))
    transport.start_client(timeout=30)
    authenticated = False
    if key_file or not password:                                # an SSH key: the given file, else the agent / default keys
        keys = [paramiko.PKey.from_path(key_file)] if key_file else list(paramiko.Agent().get_keys())
        if not key_file:
            for name in ("id_ed25519", "id_ecdsa", "id_rsa"):
                p = os.path.join(os.path.expanduser("~"), ".ssh", name)
                if os.path.exists(p):
                    try:
                        keys.append(paramiko.PKey.from_path(p))
                    except paramiko.PasswordRequiredException:
                        keys.append(paramiko.PKey.from_path(p, passphrase=getpass.getpass(f"Passphrase for {p}: ")))
        for k in keys:
            try:
                transport.auth_publickey(user, k)
                authenticated = transport.is_authenticated()
            except paramiko.AuthenticationException:
                continue
            if authenticated:
                break

    def answer(title, instructions, prompts):                   # password from the file, anything else (a code) asked
        return [password if (password and "password" in p.lower()) else getpass.getpass(p) for p, _ in prompts]

    if not transport.is_authenticated():
        try:
            transport.auth_interactive(user, answer)
        except paramiko.BadAuthenticationType:
            if not password:
                sys.exit("The server wants a password: add 'password' to the secrets file, or set up an SSH key.")
            transport.auth_password(user, password)
    if not transport.is_authenticated():
        sys.exit("Login to qclogin failed.")
    return paramiko.SFTPClient.from_transport(transport), transport


def walk(sftp, path, depth=0, max_depth=6):
    """All files below path, as (relative path, attributes)."""
    out = []
    for f in sftp.listdir_attr(path):
        full = f"{path}/{f.filename}"
        if stat.S_ISDIR(f.st_mode):
            if depth < max_depth:
                out += walk(sftp, full, depth + 1, max_depth)
        else:
            out.append((full[len(REMOTE) + 1:], f))
    return out


def day_of(rel):
    """The day in a file name, as YYYYMMDD (from ..._20261121_... or ..._2026-11-21...), else ''."""
    m = re.search(r"(20\d{2})-?(\d{2})-?(\d{2})", os.path.basename(rel))
    return "".join(m.groups()) if m else ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="list the newest files instead of downloading")
    ap.add_argument("--name", help="download this file (path relative to the calibration folder) instead of the newest")
    ap.add_argument("--date", help="download the files of this day (YYYYMMDD) instead of the newest")
    ap.add_argument("--count", type=int, default=20, help="files to list")
    a = ap.parse_args()
    sftp, transport = connect()
    try:
        files = walk(sftp, REMOTE)
        files.sort(key=lambda rf: (day_of(rf[0]), rf[0]), reverse=True)        # newest day first, by the file name
        if a.list or not files:
            for rel, f in files[:a.count]:
                print(f"{day_of(rel) or '?':8}  {rel:70} {f.st_size:>12,} bytes")
            if not files:
                print(f"no files below {REMOTE}")
            return
        if a.name:
            chosen = [a.name]
        else:                                                   # every file of the newest day (or of --date)
            day = a.date or day_of(files[0][0])
            chosen = [rel for rel, _ in files if day_of(rel) == day]
            if not chosen:
                sys.exit(f"no files of day {day}; see --list")
        for rel in chosen:
            local = os.path.join(OUT, *rel.split("/"))
            os.makedirs(os.path.dirname(local), exist_ok=True)
            sftp.get(f"{REMOTE}/{rel}", local)
            print(f"[calibration] {rel} -> {os.path.relpath(local, REPO)}")
    finally:
        sftp.close(); transport.close()


if __name__ == "__main__":
    main()
