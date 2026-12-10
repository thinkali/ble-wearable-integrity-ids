# BLE wearable traffic integrity monitor (data and code)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25041747.svg)](https://doi.org/10.5281/zenodo.25041747)

Data and code for the manuscript *Lightweight, Real-Time Data Integrity Verification Framework for Wearable Health Devices via Adaptive LSTM-Based Anomaly Detection* (submitted to Scientific Reports).

The study asks whether tampering with the Bluetooth Low Energy (BLE) link between a wearable and its phone can be spotted from packet metadata alone (length, direction, ATT opcode, ATT handle, timing), using one LSTM autoencoder per device trained on normal traffic only.

## What is in this repository

| Folder | Contents |
|:--|:--|
| `data/` | Feature files for five Fitbit devices (Charge 4, Charge 6, Sense, Versa 3, Versa Lite), one row per ATT packet. No physiological values. Raw packet captures are **not** included because they contain device addresses. |
| `src/` | `load_ble_features.py` (reads the CSV files, derives handle count and inter-arrival time) and `ble_realistic_injection.py` (protocol-valid attack injection: replay, BLESA-style spoofing, notification flood, ATT fuzzing). |
| `scripts/` | `retrain_eval.py` (main experiment: training, thresholds, comparison detectors), `analyze.py` and `analyze2.py` (extra analyses: per-attack, per-feature, window length, AUROC, overlap), `bench.py` (model size and speed), `make_figures.py` (Figures 1–5). |
| `results/main/` | Result tables of the main experiment (five training runs × ten attack placements). |
| `results/revision/` | Result tables of the second batch of models used for the additional analyses, and the speed benchmark. |
| `figures/` | Figures 1–5 as used in the manuscript. |

## Data format

Files in `data/` are tab-separated, **without a header**, one packet per row:

| Column | Meaning |
|:--|:--|
| 1 | Capture time (Unix epoch, seconds) |
| 2 | Packet length (`btle.length`, link-layer) |
| 3 | ATT opcode (hex; blank if none) |
| 4 | ATT handle(s) (hex, comma-separated if several; blank if none) |
| 5 | Direction flag (`nordic_ble.direction`) |

They were produced from Nordic nRF52840 sniffer captures with tshark, for example:

```
tshark -r capture.pcapng -Y "btle && btatt" -T fields -e frame.time_epoch -e btle.length -e btatt.opcode -e btatt.handle -e nordic_ble.direction > capture.csv
```

Handle count and inter-arrival time are derived by `load_ble_features.py`. Devices were paired with a Xiaomi Redmi Note 8. Recordings start when the watch is switched on and end shortly after pairing, so they cover the early, mostly unencrypted phase of the connection.

Devices and files: Charge 4 (`charge4.csv`, `charge4_a.csv`, `charge4_b.csv`), Charge 6 (`charge6.csv`, `charge6_a.csv`), Sense (`sense.csv`, `sense_a.csv`), Versa 3 (`versa3.csv`), Versa Lite (`versalite.csv`).

## Reproducing the results

```
pip install -r requirements.txt
cd scripts
python retrain_eval.py 1,2,3,4,5 ../results/main/rerun      # main experiment (train seeds 1-5)
python analyze.py 20 1,2,3,4,5 ../results/revision/main20   # extra analyses, window 20 (use 10 or 40 for window length)
python analyze2.py 1,2,3,4,5 ../results/revision/ext20      # overlap and threshold-free analyses
python bench.py                                             # model size and speed on your CPU
python make_figures.py                                      # Figures 1-5
```

Training one model takes about one minute on a two-core CPU. A full run of the experiment takes roughly an hour.

## Notes

- Neural-network training is not bit-for-bit reproducible across machines and software versions. Session-adaptive results reproduce closely; the fixed-threshold F1 differed by about 0.05 between two batches (manuscript, Supplementary Table S6). Expect small differences from the numbers in the paper.
- `bench.py` uses saved models if present in `data/`; otherwise it builds the same architecture with untrained weights, since speed does not depend on the weights.
- The attacks are simulated by editing recorded traffic. No live attack was run against a device.

## Licence

Code: MIT (see `LICENSE`). Data and result tables: CC BY 4.0 (see `LICENSE-DATA`).

## Citation

See `CITATION.cff`. Please also cite the archived release:

> Bohyo, M. A. (2026). *BLE wearable traffic integrity monitor (data and code)* (v1.0.0). Zenodo. https://doi.org/10.5281/zenodo.25041747

The archive DOI is `10.5281/zenodo.25041747`. (It resolves once the Zenodo record is published; the deposit is reserved while the manuscript is under review.)
