"""Run the training script of an experiment, followed by its evaluation."""

import argparse, json, os, subprocess, sys
from pathlib import Path

P = Path(__file__).resolve().parents[1]
E = P / "experiments"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "experiment",
        choices=[
            "joint",
            "source_only",
            "alignment_only",
            "asm_only",
            "mixed_view",
            "features",
            "pretrained",
            "speed",
            "label_recheck",
        ],
    )
    ap.add_argument("--model", choices=["IA", "BPE"], default="IA")
    ap.add_argument("--seed", type=int, choices=[42, 43, 44], default=42)
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cmd = []

    def add(name, *args):
        cmd.append([sys.executable, str(E / name), *map(str, args)])

    if a.experiment == "joint":
        if a.seed == 42:
            pr = json.loads((E / "ia_bpe_validation_search/promotions.json").read_text())[
                "promotions"
            ]
            slot = next(
                i for i, v in enumerate(pr) if v["trial_id"] == (7 if a.model == "IA" else 15)
            )
            add("ia_bpe_validation_search/train_search.py", "--stage", "full", "--slot", slot)
        else:
            add("ia_bpe_tuned_multiseed/train_fixed.py", "--model", a.model, "--seed", a.seed)
    elif a.experiment in ["source_only", "alignment_only"]:
        add("supervision_ablations/train.py", "--model", a.experiment, "--seed", a.seed)
    elif a.experiment == "asm_only":
        add("ipc_validation/asm_only_train.py", a.seed)
    elif a.experiment == "mixed_view":
        if not (E / "ipc_validation/strip_train_tokens.npy").exists():
            add("ipc_validation/aug_prepare.py")
        add("ipc_validation/aug_train.py", a.seed, 0.5)
    elif a.experiment == "features":
        add("ipc_validation/prepare.py")
        add("ipc_validation/features.py")
    elif a.experiment == "pretrained":
        if not 0 <= a.index < 12:
            raise ValueError("Pretrained index must be0..11: model,condition,seed.")
        add("pretrained_equal_steps/experiment.py", "final", "--index", a.index)
    elif a.experiment == "speed":
        cmd.append([sys.executable, str(P / "tools/benchmark_inference.py")])
    else:
        cmd.append([sys.executable, str(P / "tools/recheck_labels.py")])
    if a.experiment in ["joint", "source_only", "alignment_only"]:
        if a.experiment == "joint":
            ck = (
                E
                / f'ia_bpe_validation_search/trials/trial_{7 if a.model=="IA" else 15:02d}/checkpoint.pt'
                if a.seed == 42
                else E / f"ia_bpe_tuned_multiseed/runs/{a.model}_seed{a.seed}/checkpoint.pt"
            )
        else:
            ck = E / f"supervision_ablations/runs/{a.experiment}_seed{a.seed}/checkpoint.pt"
        cmd.append(
            [
                sys.executable,
                str(P / "tools/evaluate_compact.py"),
                "--checkpoint",
                str(ck),
                "--output",
                str(ck.parent / "replicated_evaluation"),
            ]
        )
    env = os.environ.copy()
    env.update(
        OMP_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="4",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
    )
    for c in cmd:
        print(" ".join(c), flush=True)
        if not a.dry_run:
            if a.experiment in ["joint", "source_only", "alignment_only", "pretrained"]:
                installed = [
                    p
                    for p in E.rglob("checkpoint.pt")
                    if p.is_symlink() and (P / "checkpoints") in p.resolve().parents
                ]
                if installed:
                    raise RuntimeError(
                        "Evaluation-only checkpoint links are installed. Retrain in a fresh package copy without install_checkpoints.py."
                    )
            subprocess.run(c, cwd=P, env=env, check=True)


if __name__ == "__main__":
    main()
