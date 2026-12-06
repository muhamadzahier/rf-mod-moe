import argparse
import json
import re
from pathlib import Path

import numpy as np
import onnxruntime as ort


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "models" / "rf_mod_int8.onnx"
DEFAULT_CALIBRATION = ROOT / "models" / "calibration.json"
DEFAULT_SAMPLES = ROOT / "samples.js"


def softmax(values):
    shifted = values - np.max(values, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def normalize_iq(frames, clip_value=6.0):
    x = np.asarray(frames, dtype=np.float32)
    if x.ndim == 2:
        x = x[None, ...]
    if x.ndim == 3 and x.shape[1:] == (128, 2):
        x = np.transpose(x, (0, 2, 1))
    if x.ndim != 3 or x.shape[1:] != (2, 128):
        raise ValueError(f"Expected shape [2, 128] or [batch, 2, 128], got {x.shape}")
    power = np.mean(x[:, 0, :] ** 2 + x[:, 1, :] ** 2, axis=1, keepdims=True)
    rms = np.sqrt(power + 1e-8)[:, None, :]
    return np.clip(x / rms, -clip_value, clip_value).astype(np.float32)


def extract_dsp_features(iq_norm):
    i_sig = iq_norm[:, 0, :]
    q_sig = iq_norm[:, 1, :]

    amp = np.sqrt(i_sig ** 2 + q_sig ** 2 + 1e-8)
    inst_freq = np.zeros_like(i_sig, dtype=np.float32)
    cross = i_sig[:, :-1] * q_sig[:, 1:] - q_sig[:, :-1] * i_sig[:, 1:]
    dot = i_sig[:, :-1] * i_sig[:, 1:] + q_sig[:, :-1] * q_sig[:, 1:]
    inst_freq[:, 1:] = np.arctan2(cross, dot) / np.pi

    iq_feat = np.stack([i_sig, q_sig, amp, inst_freq], axis=1).astype(np.float32)

    complex_sig = i_sig + 1j * q_sig
    spec = np.fft.fftshift(np.fft.fft(complex_sig, axis=-1), axes=-1)
    mag = np.abs(spec) / 128.0
    max_mag = np.max(mag, axis=-1, keepdims=True) + 1e-8
    log_val = np.log10(mag / max_mag + 1e-4)
    fft_mag = np.clip((log_val + 4.0) / 4.0, 0.0, 1.0)[:, None, :].astype(np.float32)
    return iq_feat, fft_mag


def load_samples_js(path):
    text = Path(path).read_text(encoding="utf-8")
    match = re.search(r"window\.RF_SAMPLES\s*=\s*(\[[\s\S]*\])\s*;?\s*$", text)
    if not match:
        raise ValueError(f"Could not parse window.RF_SAMPLES from {path}")
    return json.loads(match.group(1))


def load_csv_iq(path):
    lines = [
        line.strip()
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows = []
    for line in lines:
        parts = [p.strip() for p in line.split(",") if p.strip()]
        try:
            nums = [float(p) for p in parts]
        except ValueError:
            continue
        rows.append(nums)

    if len(rows) == 1 and len(rows[0]) == 256:
        arr = np.asarray(rows[0], dtype=np.float32)
        return np.stack([arr[:128], arr[128:]], axis=0)
    if len(rows) == 2 and len(rows[0]) == 128 and len(rows[1]) == 128:
        return np.asarray(rows, dtype=np.float32)
    if len(rows) >= 128 and all(len(r) >= 2 for r in rows[:128]):
        arr = np.asarray([r[:2] for r in rows[:128]], dtype=np.float32)
        return arr.T
    raise ValueError("CSV must contain 128 I/Q rows, 2 rows of 128 values, or 256 flat values")


def make_demo_qpsk(seed=42):
    rng = np.random.default_rng(seed)
    sps = 8
    num_syms = 128 // sps
    angles = rng.choice([np.pi / 4, 3 * np.pi / 4, -3 * np.pi / 4, -np.pi / 4], size=num_syms)
    i_syms = np.repeat(np.cos(angles), sps)
    q_syms = np.repeat(np.sin(angles), sps)
    noise_i = rng.normal(0.0, 0.12, size=128)
    noise_q = rng.normal(0.0, 0.12, size=128)
    return np.stack([i_syms + noise_i, q_syms + noise_q], axis=0).astype(np.float32)


def min_cosine_dist(latents, centroids):
    ln = latents / (np.linalg.norm(latents, axis=1, keepdims=True) + 1e-8)
    sim = ln @ centroids.T
    return 1.0 - np.max(sim, axis=1)


def main():
    parser = argparse.ArgumentParser(description="Local CPU inference for RFModMoE")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Path to ONNX model")
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION, help="Path to calibration.json")
    parser.add_argument("--sample", type=int, default=None, help="Sample index (0-based) from samples.js")
    parser.add_argument("--npy", type=Path, default=None, help="Path to .npy IQ frame file")
    parser.add_argument("--csv", type=Path, default=None, help="Path to .csv IQ frame file")
    args = parser.parse_args()

    if not args.model.exists() or not args.calibration.exists():
        raise FileNotFoundError(
            "Missing model or calibration files. Run notebooks/rf_mod_moe.ipynb in Google Colab "
            "and unzip rf_mod_moe_colab_outputs.zip into the project root."
        )

    cal = json.loads(args.calibration.read_text(encoding="utf-8"))
    classes = cal["classes"]
    centroids = np.asarray(cal["centroids"], dtype=np.float32)
    recon_weight = float(cal["recon_weight"])
    threshold = float(cal["threshold"])
    clip_value = float(cal.get("clip_value", 6.0))

    source_note = "Synthetic QPSK demo frame"
    if args.npy is not None:
        raw = np.load(args.npy)
        source_note = f"NumPy file: {args.npy}"
    elif args.csv is not None:
        raw = load_csv_iq(args.csv)
        source_note = f"CSV file: {args.csv}"
    elif args.sample is not None:
        samples = load_samples_js(DEFAULT_SAMPLES)
        if args.sample < 0 or args.sample >= len(samples):
            raise IndexError(f"Sample index {args.sample} out of range (0..{len(samples) - 1})")
        s = samples[args.sample]
        raw = np.stack([s["i"], s["q"]], axis=0)
        tag = f"Hidden {s['label']}" if s.get("isHidden") else s["label"]
        source_note = f"Sample {s['id']}: {tag} ({s['snr']} dB)"
    else:
        raw = make_demo_qpsk()

    iq_norm = normalize_iq(raw, clip_value=clip_value)
    iq_feat, fft_mag = extract_dsp_features(iq_norm)
    sess = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    logits, latent, recon_err, attn = sess.run(None, {"iq_feat": iq_feat, "fft_mag": fft_mag})

    probs = softmax(logits)
    cos_dist = min_cosine_dist(latent, centroids)
    scores = cos_dist + recon_weight * recon_err

    print(f"Source: {source_note}")
    print(f"Model:  {args.model.name}")
    for idx in range(iq_norm.shape[0]):
        p = probs[idx]
        order = np.argsort(-p)
        top3 = ", ".join(f"{classes[j]} {p[j] * 100:.1f}%" for j in order[:3])
        alert = "ANOMALY ALERT" if scores[idx] > threshold else "Normal"
        print(f"--- Frame {idx} ---")
        print(f"Prediction:           {classes[order[0]]}")
        print(f"Confidence:           {p[order[0]] * 100:.2f}%")
        print(f"Top 3:                {top3}")
        print(f"Reconstruction error: {recon_err[idx]:.4f}")
        print(f"Anomaly score:        {scores[idx]:.4f}")
        print(f"Threshold:            {threshold:.4f}")
        print(f"Status:               {alert}")


if __name__ == "__main__":
    main()
