"""Write the Kaggle kernel folders for step 3 (encode, train B, train C).

    python kaggle_runs/make_kernels.py --deadline_b 6.5 --deadline_c 6.0

Each session gets its own folder with kernel-metadata.json and a copy of the
script with CONFIG filled in. Deadlines are hard stops inside the script, set
from the remaining GPU-hour budget at push time.
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
USER = "huanlvpeise"
DATASET = USER + "/prm-rerun-inputs"

# Queues balanced on the reported RTX 4060 training times (results_final/*_efficiency.json):
# attention_pe 6914 s, gru 6322, attention 6185, mlp 3760, cnn 2849, linear 1203.
SESSIONS = {
    "B": {"slug": "prm-train-heads-b",
          "gpu_queues": [["attention_pe", "mlp", "cnn"], ["gru", "attention", "linear"]],
          "eval_groups": [], "sources": [USER + "/prm-encode-grouped"]},
    "C": {"slug": "prm-train-heads-c",
          "gpu_queues": [["attention_pe_causal", "cnn_causal"], ["attention_causal", "gru_causal"]],
          "eval_groups": ["main_eval", "causal_eval"], "previous_session": True,
          "sources": [USER + "/prm-encode-grouped", USER + "/prm-train-heads-b"]},
}


def metadata(slug, code_file, kernel_sources):
    return {"id": "{0}/{1}".format(USER, slug), "title": slug, "code_file": code_file,
            "language": "python", "kernel_type": "script", "is_private": "true",
            "enable_gpu": "true", "enable_internet": "true", "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": [DATASET], "competition_sources": [],
            "kernel_sources": kernel_sources, "model_sources": []}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--deadline_b", type=float, required=True)
    parser.add_argument("--deadline_c", type=float, required=True)
    parser.add_argument("--bootstrap_samples", type=int, default=20000)
    args = parser.parse_args()

    enc = os.path.join(HERE, "step3_encode", "kernel")
    with open(os.path.join(enc, "kernel-metadata.json"), "w") as f:
        json.dump(metadata("prm-encode-grouped", "prm_encode_grouped.py", []), f, indent=2)

    template = open(os.path.join(HERE, "step3_train", "prm_train_heads.py"), encoding="utf-8").read()
    for tag, s in SESSIONS.items():
        cfg = {"tag": tag, "gpu_queues": s["gpu_queues"], "eval_groups": s["eval_groups"],
               "deadline_h": args.deadline_b if tag == "B" else args.deadline_c,
               "previous_session": s.get("previous_session", False),
               "bootstrap_samples": args.bootstrap_samples}
        out = os.path.join(HERE, "step3_train", "kernel_" + tag)
        os.makedirs(out, exist_ok=True)
        code = template.replace("CONFIG = None  # replaced per session by make_kernels.py",
                                "CONFIG = " + json.dumps(cfg))
        assert code != template
        with open(os.path.join(out, "prm_train_heads.py"), "w", encoding="utf-8", newline="\n") as f:
            f.write(code)
        with open(os.path.join(out, "kernel-metadata.json"), "w") as f:
            json.dump(metadata(s["slug"], "prm_train_heads.py", s["sources"]), f, indent=2)
        print(tag, out, cfg)


if __name__ == "__main__":
    main()
