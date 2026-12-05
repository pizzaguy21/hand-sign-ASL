import sys
import tarfile
from pathlib import Path

arc, dest = Path(sys.argv[1]), Path(sys.argv[2])
dest.mkdir(parents=True, exist_ok=False)
n = 0
with tarfile.open(arc, "r|bz2") as tf:
    for m in tf:
        name = Path(m.name)
        if m.isfile() and name.name.startswith("color_") and name.suffix == ".png":
            tf.extract(m, dest, filter="data")
            n += 1
            if n % 10000 == 0:
                print(f"  {n} gambar", flush=True)
print(f"DONE: {n} gambar warna diekstrak ke {dest}")
