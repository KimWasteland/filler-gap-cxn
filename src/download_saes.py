"""Download Gemma Scope 16k residual SAEs (L0 closest to 100 per layer = canonical choice)."""
import json, re
from pathlib import Path
from huggingface_hub import list_repo_files, hf_hub_download

REPO = "google/gemma-scope-2b-pt-res"
OUT = Path(__file__).resolve().parent.parent / "results" / "sae_choice.json"

files = [f for f in list_repo_files(REPO) if "/width_16k/" in f and f.endswith("params.npz")]
choice = {}
for layer in range(26):
    cands = [f for f in files if f.startswith(f"layer_{layer}/")]
    l0s = [(abs(int(re.search(r"average_l0_(\d+)", f).group(1)) - 100), f) for f in cands]
    choice[layer] = min(l0s)[1]
OUT.write_text(json.dumps(choice, indent=1))
for layer, f in choice.items():
    p = hf_hub_download(REPO, f)
    print(layer, f, flush=True)
print("done")
