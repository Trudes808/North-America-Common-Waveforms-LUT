"""ATSC 3.0 television (ATSC A/321 bootstrap, A/322 physical layer up to the L1 signalling).

tables.py      the numbers of the standards (tables.json, made by tools/dev/build_atsc3_tables.py)
bootstrap.py   the bootstrap: template, search over a cut, signalled fields, bound
ldpc.py        the two 16200-bit LDPC codes of the L1 signalling, batched decoder
l1.py          L1-Basic and L1-Detail: code word layout, soft bits, check, fields
preamble.py    the preamble symbols: carriers, pilots, equaliser, frequency de-interleaver
Every array function takes NumPy or CuPy arrays (B, ...) and works on the batch.
"""
