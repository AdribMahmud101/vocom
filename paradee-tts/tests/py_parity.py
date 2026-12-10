import os, sys
from paradee import Paradee

LINES = open("tests/sentences.txt", encoding="utf-8").read().splitlines()
p = Paradee(version="1.3", quantized=True, threads=4)
out = []
for line in LINES:
    if not line.strip():
        continue
    ph = p.phonemize(line)
    out.append(f"PARADEE\t{line}\t{ph}")
print("\n".join(out))
