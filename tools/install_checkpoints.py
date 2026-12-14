"""Link downloaded compact checkpoints into the run directories."""

import argparse, json
from pathlib import Path

P = Path(__file__).resolve().parents[1]
E = P / "experiments"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=P / "checkpoints")
    a = ap.parse_args()
    for m in ["IA", "BPE", "source_only", "alignment_only"]:
        for seed in [42, 43, 44]:
            src = a.source / f"{m}_seed{seed}.pt"
            if not src.exists():
                continue
            if m in ["IA", "BPE"]:
                dst = (
                    E
                    / f'ia_bpe_validation_search/trials/trial_{7 if m=="IA" else 15:02d}/checkpoint.pt'
                    if seed == 42
                    else E / f"ia_bpe_tuned_multiseed/runs/{m}_seed{seed}/checkpoint.pt"
                )
            else:
                dst = E / f"supervision_ablations/runs/{m}_seed{seed}/checkpoint.pt"
            dst.parent.mkdir(exist_ok=True, parents=True)
            if dst.exists():
                if dst.resolve() != src.resolve():
                    raise FileExistsError(f"Refusing to replace {dst}")
            else:
                dst.symlink_to(src.resolve())
    print("Linked checkpoints for evaluation. Retrain in a fresh copy.")


if __name__ == "__main__":
    main()
