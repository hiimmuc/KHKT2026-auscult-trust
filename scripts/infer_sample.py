"""Classify the breathing cycles of one ICBHI recording with a frozen trained unit and save the result.

    PYTHONPATH=. .venv-train/bin/python scripts/infer_sample.py outputs/train/<run>/<cell>/seed0 \
        --ckpt report_epoch_100.pth --recording 101_1b1_Al_sc_Meditron --out sample.npz

The recording is cut into its annotated cycles, each cycle is cut or padded like in training, and the model's softmax is
written with the cycle boundaries and annotated labels. Only units trained without spectrum correction are supported:
a corrected model also needs the device spectrum estimated from other unlabelled recordings.
"""
import argparse
from pathlib import Path

import numpy as np

from auscult_trust import runs
from auscult_trust.inference.model import predict
from auscult_trust.processing.cycles import individual_cycles, read_annotations
from auscult_trust.training.config import load_args


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("unit_dir", help="outputs/train/<run_id>/<cell>/<unit> of the trained run")
    ap.add_argument("--ckpt", required=True, help="weight file in the unit's checkpoints folder, e.g. report_epoch_100.pth")
    ap.add_argument("--recording", required=True, help="recording name without extension, from audio_test_data")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    args = load_args(a.unit_dir)
    if args.spectrum_correction:
        raise SystemExit("This unit uses spectrum correction; infer_sample.py supports plain units only.")
    folder = Path(args.data_folder) / "audio_test_data"
    annotations = read_annotations(folder)[a.recording]
    cycles = individual_cycles(annotations, folder, a.recording, args)
    waves = np.stack([wave.numpy()[0] for wave, _ in cycles])
    probs = predict(waves, args, runs.twin_dir(a.unit_dir, "checkpoints") / a.ckpt)
    np.savez(a.out, probs=probs, labels=np.array([label for _, label in cycles]),
             start=annotations["Start"].to_numpy(), end=annotations["End"].to_numpy(),
             wav=str(folder / (a.recording + ".wav")), classes=np.array(args.cls_list))
    print("{}: {} cycles -> {}".format(a.recording, len(cycles), a.out))


if __name__ == "__main__":
    main()
