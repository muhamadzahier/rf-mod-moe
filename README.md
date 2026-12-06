# RF Modulation Classifier

![RF Modulation Classifier demo](assets/demo.gif)

Short demo: switch real RadioML presets, generate fresh synthetic signals, and drag channel impairment sliders to watch the constellation, waveform attention, FFT spectrum, and anomaly score update.

Live Demo: https://muhamadzahier.github.io/rf-mod-moe/

A compact RF modulation classifier built with digital receiver DSP features and a sparse Mixture of Experts transformer. It runs locally in the browser with a 0.402 MB static INT8 ONNX model and needs no backend server.

The model is called RFModMoE. It has 236,850 parameters and classifies 10 modulation types from 128-sample complex I/Q frames while scoring out-of-distribution signals against class centroids and reconstruction error.

## What This Solves

Software-defined radios and wireless receivers need to recognize modulation schemes quickly under changing SNR, carrier frequency offset, phase rotation, and interference. Instead of sending raw I/Q streams to a cloud backend or running a heavy ResNet, this project combines classical digital receiver signal processing with a small ONNX model that runs on CPU or directly inside a web page.

## Architecture

Instead of feeding raw 2-channel `[I, Q]` straight into a single network, the model extracts hardware-inspired receiver features first and processes time and frequency in parallel branches.

- Per-frame RMS normalization clips each 128-sample I/Q frame to `[-6.0, 6.0]`
- Channel 3 computes envelope amplitude `sqrt(I^2 + Q^2)` to separate amplitude modulations like `AM-DSB`, `AM-SSB`, and `PAM4`
- Channel 4 computes a CORDIC-style instantaneous frequency `atan2(I[n-1]*Q[n] - Q[n-1]*I[n], I[n-1]*I[n] + Q[n-1]*Q[n]) / pi` to separate `CPFSK`, `GFSK`, and `WBFM`
- A multi-scale parallel FIR stem (`k=3` and `k=9`) reduces `[B, 4, 128]` into 16 temporal tokens of dimension 64
- Two transformer blocks use `RMSNorm`, 4-head Self-Attention with 1D RoPE, and a Sparse MoE layer (1 shared SwiGLU expert and 4 routed SwiGLU experts with top-2 routing)
- A parallel spectral encoder processes the centered 128-point log-FFT magnitude `[B, 1, 128]` into a 32-dimensional frequency vector
- The time and frequency latents fuse into a 64-dimensional vector for classification and signal reconstruction

| Item | Value |
| :--- | :--- |
| Parameters | 236,850 |
| FP32 ONNX size | 1.010 MB |
| INT8 ONNX size | 0.402 MB |
| Model dimension | 64 |
| Attention heads | 4 |
| Routed experts | 4 |
| Shared experts | 1 |
| Top k | 2 |
| Time input | `[batch, 4, 128]` (`I, Q, Amp, InstFreq`) |
| Frequency input | `[batch, 1, 128]` (centered log-FFT magnitude) |
| Outputs | `logits`, `latent`, `recon_err`, `attn` |

| Name | Shape | Meaning |
| :--- | :--- | :--- |
| `iq_feat` | `batch, 4, 128` | Normalized I, Q, envelope, and instantaneous frequency |
| `fft_mag` | `batch, 1, 128` | Centered 128-point log-FFT magnitude in `[0, 1]` |
| `logits` | `batch, 10` | Logits for the 10 known modulation classes |
| `latent` | `batch, 64` | Fused time-frequency latent vector |
| `recon_err` | `batch` | Mean squared error between reconstructed and input I/Q |
| `attn` | `batch, 16` | Last-block attention weights over the 16 time patches |

## Dataset

The model is trained and tested on RadioML 2016.10a, which contains 220,000 complex I/Q frames of length 128 across 20 SNR levels from `-20 dB` to `+18 dB`.

All 20,000 `QAM64` frames are held out completely from training, validation, and calibration so `QAM64` can be used as an unseen open-set modulation test.

| Split | Known 10 Classes | Hidden QAM64 |
| :--- | :--- | :--- |
| Train | 140,000 frames (70% per class and SNR) | 0 |
| Validation | 30,000 frames (15% per class and SNR) | 0 |
| Test | 30,000 frames (15% per class and SNR) | 20,000 frames |

Known classes: `8PSK`, `AM-DSB`, `AM-SSB`, `BPSK`, `CPFSK`, `GFSK`, `PAM4`, `QPSK`, `QAM16`, `WBFM`.

## Training and Trial Comparison

To check whether the DSP front end and spectral branch actually helped, a raw 2-channel baseline (`BaselineRaw2Ch`, 182,706 parameters) was trained for 10 epochs on `[I, Q]` alone before training the upgraded `RFModMoE` for 25 epochs with random carrier phase rotation augmentation, reconstruction loss (`0.2`), and MoE load-balancing loss (`0.01`).

| Model | Params | All-SNR Acc | SNR >= 0 dB Acc | SNR >= 0 dB Macro F1 |
| :--- | :--- | :--- | :--- | :--- |
| BaselineRaw2Ch (raw 2ch) | 182,706 | 0.6290 | 0.9145 | 0.9094 |
| RFModMoE FP32 (CORDIC + FFT + Phase Aug) | 236,850 | 0.6320 | 0.9272 | 0.9219 |
| RFModMoE INT8 (Static QDQ) | 236,850 | 0.6320 | 0.9272 | 0.9220 |

![Training and validation curves](assets/training_curves.png)

## Results

All numbers in this section come directly from the Colab notebook evaluation output in `metrics_summary.json`.

| Format | All-SNR Acc | All-SNR Macro F1 | SNR >= 0 dB Acc | Precision (>=0 dB) | Recall (>=0 dB) | Macro F1 (>=0 dB) | Size (MB) | CPU Latency (ms) | Samples/sec |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| FP32 ONNX | 0.6320 | 0.6592 | 0.9272 | 0.9467 | 0.9272 | 0.9219 | 1.0100 | 0.8131 | 1229.8 |
| Static INT8 ONNX | 0.6320 | 0.6592 | 0.9272 | 0.9465 | 0.9272 | 0.9220 | 0.4017 | 0.9096 | 1099.4 |

Static INT8 quantization cuts the ONNX file size by 60.2% (from `1.010 MB` to `0.402 MB`) with zero drop in high-SNR accuracy (`92.72%`). Single-frame CPU latency is `0.910 ms` (`1,099.4 samples/sec`).

![Test accuracy across SNR](assets/snr_accuracy.png)

![INT8 confusion matrix at 0 dB and above](assets/confusion_matrix.png)

![FP32 vs INT8 benchmark](assets/benchmark.png)

## Open-Set Anomaly Detection

The model computes L2-normalized latent centroids for the 10 known classes from validation frames at `SNR >= 0 dB`. The anomaly score is the nearest centroid cosine distance plus `1.5` times the I/Q reconstruction error. The alert threshold is set at the 90th percentile of high-SNR validation scores (`0.777`).

| Item | Value |
| :--- | :--- |
| Alert threshold (90th percentile) | 0.7767 |
| Known test mean score (`SNR >= 0 dB`) | 0.5714 |
| Known test alert rate (`SNR >= 0 dB`) | 10.08% |
| Hidden QAM64 mean score (all SNRs) | 0.8244 |
| Hidden QAM64 alert rate (all SNRs) | 32.17% |
| Hidden QAM64 mean score (`SNR >= 0 dB`) | 0.7177 |
| Hidden QAM64 alert rate (`SNR >= 0 dB`) | 2.96% |

The 14-sample subset below from the 22 saved test frames shows both clean predictions and real misses:

| Sample | True | Pred | Conf | Score | Threshold | Alert |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 01 | 8PSK (12 dB) | 8PSK | 95.54% | 0.7613 | 0.7767 | Normal |
| 03 | AM-DSB (12 dB) | AM-DSB | 56.90% | 0.0183 | 0.7767 | Normal |
| 05 | AM-SSB (12 dB) | AM-SSB | 17.03% | 1.2878 | 0.7767 | ANOMALY ALERT |
| 07 | BPSK (12 dB) | BPSK | 96.45% | 0.7336 | 0.7767 | Normal |
| 08 | BPSK (0 dB) | BPSK | 96.30% | 0.7945 | 0.7767 | ANOMALY ALERT |
| 09 | CPFSK (12 dB) | CPFSK | 94.39% | 0.7513 | 0.7767 | Normal |
| 11 | GFSK (12 dB) | GFSK | 95.76% | 0.3265 | 0.7767 | Normal |
| 13 | PAM4 (12 dB) | PAM4 | 96.64% | 0.7469 | 0.7767 | Normal |
| 15 | QPSK (12 dB) | QPSK | 94.46% | 0.6582 | 0.7767 | Normal |
| 16 | QPSK (0 dB) | AM-SSB | 27.97% | 0.7818 | 0.7767 | ANOMALY ALERT |
| 17 | QAM16 (12 dB) | QAM16 | 95.28% | 0.7107 | 0.7767 | Normal |
| 19 | WBFM (12 dB) | AM-DSB | 56.79% | 0.0160 | 0.7767 | Normal |
| 21 | Hidden QAM64 (12 dB) | QAM16 | 95.40% | 0.7545 | 0.7767 | Normal |
| 22 | Hidden QAM64 (6 dB) | QAM16 | 95.25% | 0.7288 | 0.7767 | Normal |

![Open-set anomaly score histogram](assets/anomaly_scores.png)

## Limitations

- Hidden `QAM64` shares the same square grid family as `QAM16`, so at `SNR >= 0 dB` it collapses into the `QAM16` centroid (`95.40%` confidence on sample 21) and triggers the anomaly threshold only `2.96%` of the time
- `WBFM` and `AM-DSB` overlap in RadioML 2016.10a during silent speech pauses where the carrier looks identical (seen in samples 19 and 20)
- Classification accuracy drops steeply below `-6 dB` SNR (`60.33%` at `-6 dB`, `24.13%` at `-10 dB`, and near random guessing at `-14 dB` and below)
- Known 0 dB and `AM-SSB` frames can trigger false anomaly alerts (`10.08%` false alert rate on known high-SNR test frames)
- This is a coursework and research prototype, not a production RF receiver or spectrum compliance tool

## Setup

Python 3.10 or newer is recommended.

Windows:

```text
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

macOS or Linux:

```text
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Local CPU inference requires `numpy` and `onnxruntime`. The notebook handles dataset download, GPU training, ONNX export, quantization, and plot generation.

## Web Test App

The repository includes a static black-and-white browser app that runs `models/rf_mod_int8.onnx` directly via ONNX Runtime Web.

- Select any of the 22 built-in RadioML validation frames or click `Random real sample`
- Click `Randomize synthetic signal` to generate a brand-new unseen 128-sample signal on the spot
- Adjust `Added noise`, `Freq offset`, `Phase deg`, and `Burst jammer` sliders to watch the constellation, waveform attention shading, FFT spectrum, predicted class, and anomaly score react live
- Paste 256 comma-separated I/Q numbers or load a 128-row `I,Q` CSV file
- Save runs to the table, run all 22 samples in one click, plot the anomaly chart, or export the table to CSV

Run locally:

```text
python -m http.server 8000
```

Open http://localhost:8000

Do not open `index.html` directly with `file://` because the browser will block the ONNX and JSON fetch requests.

## Local CPU Inference

Run the built-in synthetic QPSK demo:

```text
python scripts/predict.py
```

Run a real sample from `samples.js` (0-based index):

```text
python scripts/predict.py --sample 14
```

Run a hidden `QAM64` sample:

```text
python scripts/predict.py --sample 20
```

Run a NumPy `.npy` file (`[2, 128]` or `[batch, 2, 128]`):

```text
python scripts/predict.py --npy path\to\iq_frame.npy
```

Run a CSV file (`128` rows of `I,Q` or `256` comma-separated floats):

```text
python scripts/predict.py --csv path\to\iq_frame.csv
```

## Repository Files

| File | Purpose |
| :--- | :--- |
| README.md | Project overview, architecture, and results |
| requirements.txt | Python dependencies |
| .gitignore | Local environment and dataset rules |
| LICENSE | MIT license |
| index.html | Browser test app |
| app.js | DSP feature extraction, canvas plots, and ONNX Web logic |
| samples.js | 22 real RadioML test frames (20 known, 2 hidden QAM64) |
| metrics_summary.json | Full benchmark and edge test metrics from Colab |
| notebooks/rf_mod_moe.ipynb | Google Colab training, quantization, and evaluation notebook |
| models/rf_mod_fp32.pt | PyTorch FP32 weights, 0.998 MB |
| models/rf_mod_fp32.onnx | FP32 ONNX model, 1.010 MB |
| models/rf_mod_int8.onnx | Static INT8 ONNX model, 0.402 MB |
| models/calibration.json | Class centroids, reconstruction weight, and 90th percentile threshold |
| scripts/predict.py | Local CPU inference script |
| assets/training_curves.png | Loss and validation accuracy curves |
| assets/snr_accuracy.png | FP32 vs INT8 accuracy across SNR |
| assets/confusion_matrix.png | INT8 10-class confusion matrix at 0 dB and above |
| assets/anomaly_scores.png | Known test vs hidden QAM64 anomaly score histogram |
| assets/benchmark.png | ONNX size, CPU latency, and baseline vs DSP Macro F1 |
| assets/demo.gif | Focused browser app demo GIF |

## Data Source

- DeepSig RadioML 2016.10a: https://www.deepsig.ai/datasets
- Mirror used in notebook: https://huggingface.co/datasets/FlowVortex/RML

The full 641 MB dataset is not included in this repository.

## License

MIT. See LICENSE.
