"""Throwaway certificates for the mutual TLS tests, made with the openssl command line."""

import subprocess
from dataclasses import dataclass
from pathlib import Path

EC = ["-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes"]
SERVER_SAN = "subjectAltName=DNS:ground-provider,DNS:localhost,IP:127.0.0.1"


def _run(*args: str, cwd: Path) -> None:
    subprocess.run(["openssl", *args], cwd=cwd, check=True, capture_output=True)  # noqa: S603, S607


@dataclass(frozen=True)
class Cert:
    crt: Path
    key: Path


class Authority:
    def __init__(self, root: Path, name: str):
        self.root, self.name = root, name
        root.mkdir(parents=True, exist_ok=True)
        _run(
            "req", "-x509", *EC, "-keyout", f"{name}.key", "-out", f"{name}.crt",
            "-subj", f"/CN={name}", "-days", "2",
            "-addext", "basicConstraints=critical,CA:TRUE",
            "-addext", "keyUsage=critical,keyCertSign,cRLSign",
            "-addext", "subjectKeyIdentifier=hash",
            cwd=root,
        )  # fmt: skip
        self.ca = root / f"{name}.crt"

    def issue(self, name: str, *, server: bool, uri: str | None = None) -> Cert:
        san = SERVER_SAN if server else f"subjectAltName=URI:{uri}"
        usage = "serverAuth" if server else "clientAuth"
        ext = "\n".join(
            [san, f"extendedKeyUsage={usage}", "authorityKeyIdentifier=keyid",
             "subjectKeyIdentifier=hash"]
        )  # fmt: skip
        (self.root / f"{name}.ext").write_text(ext)
        _run("req", *EC, "-keyout", f"{name}.key", "-out", f"{name}.csr", "-subj", f"/CN={name}",
             cwd=self.root)  # fmt: skip
        _run(
            "x509", "-req", "-in", f"{name}.csr", "-CA", f"{self.name}.crt",
            "-CAkey", f"{self.name}.key", "-CAcreateserial", "-out", f"{name}.crt",
            "-extfile", f"{name}.ext", "-days", "1",
            cwd=self.root,
        )  # fmt: skip
        return Cert(self.root / f"{name}.crt", self.root / f"{name}.key")
