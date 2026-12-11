"""Remove an old torchao that breaks LoRA.

Recent peft releases refuse to add LoRA layers when torchao older than 0.16 is installed, even
though nothing here uses torchao. Kaggle's image ships torchao 0.10, so fine-tuning failed in
get_peft_model with "Found an incompatible version of torchao". Removing it is safe for this repo.
"""

import subprocess
import sys
from importlib import metadata

try:
    version = metadata.version("torchao")
except metadata.PackageNotFoundError:
    version = None

if version is not None:
    parts = tuple(int(p) for p in version.split(".")[:2] if p.isdigit())
    if parts < (0, 16):
        print(f"removing torchao {version}: peft refuses LoRA with torchao < 0.16 installed, and nothing here uses it")
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=True)
