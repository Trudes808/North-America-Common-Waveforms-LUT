"""Protocol helpers shared by every Wi-Fi generation (802.11b DSSS, a/g, n, ac, ax, be and the AWDL / NAN / P2P
special emitters): pure bit and field logic used by the stage-2 verifiers and stage-3 demodulators.

Modules (import them directly, e.g. `from nacw.core.wifi import lsig, sig, mac`):
  lsig       L-SIG / RL-SIG pack and parse, RATE tables, N_DBPS, PPDU duration, spoofed TXTIME      (NumPy / CuPy)
  sig        HT-SIG, VHT-SIG-A, HE-SIG-A, U-SIG fields, SIG CRC-8                                     (NumPy / CuPy)
  detect     PPDU format (generation) decision from L-SIG, RL-SIG and QBPSK statistics                (NumPy / CuPy)
  dsss_plcp  802.11b SFDs and the 48-bit PLCP header with its CRC-16                                  (NumPy / CuPy)
  mac        MAC header, FCS (CRC-32, host and batched), security header, management bodies, AWDL /
             NAN / P2P / beacon / probe classifier                                                     (host bytes)
  ies        information element walk and parsers (SSID, rates, DS, TIM, Country, RSN, HT / VHT / HE)  (host bytes)

The channel-coding side (BCC, puncturing, interleavers, SIG coding chains) is in `nacw.core.fec.convcode`.
"""
from . import detect, dsss_plcp, ies, lsig, mac, sig  # noqa: F401

__all__ = ["detect", "dsss_plcp", "ies", "lsig", "mac", "sig"]
