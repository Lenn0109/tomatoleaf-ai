# TomatoLeaf AI — Deep Learning Plant Pathology Diagnostics

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![ONNX Runtime](https://img.shields.io/badge/Inference-ONNX%20Runtime-005CED?logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![Backbone](https://img.shields.io/badge/Model-EfficientNetB0-15803D)](https://keras.io/api/applications/efficientnet/)

**TomatoLeaf AI** is a lightweight, real-time computer vision web application for diagnosing **10 classes of tomato leaf conditions** (9 foliar diseases & pest damages + healthy leaves). Powered by a fine-tuned **EfficientNetB0** neural network exported to **ONNX Runtime**, it delivers sub-20ms CPU inference alongside visual symptom profiles and actionable agronomic management guidance.

---

## Key Features

- **Real-Time Leaf Diagnostics**: Upload tomato leaf photos (`JPG`, `PNG`, `WEBP`, `BMP`), capture directly from a camera, or test immediately with 10 curated hold-out test samples.
- **Fast, Lightweight ONNX Inference**: Exported directly from TensorFlow/Keras to a 17 MB ONNX graph (`max_abs_diff = 3.96e-6` vs Keras), running cleanly on CPU without requiring heavy GPU or TensorFlow runtimes in production.
- **Probability & Agronomic Insights**: Displays Top-5 / full 10-class probability distributions, severity classification, pathogen scientific names, visual symptoms, and treatment recommendations.
- **Built-In Evaluation Dashboard**: Includes 100-epoch accuracy/loss curves, hold-out test confusion matrix, per-class Precision/Recall/F1 report, and a 1-click 10-class live benchmark.

---

## Model & Benchmark Summary

| Specification | Details |
| :--- | :--- |
| **Architecture** | `EfficientNetB0` (ImageNet Transfer Learning + Top-45 Layer Fine-Tuning) |
| **Input Resolution** | `224 × 224 × 3` RGB (`float32`, built-in EfficientNet rescaling) |
| **Dataset** | 1,001 labeled tomato leaf images (`701` train / `200` valid / `100` test) |
| **Training Schedule** | 100 Epochs, Adam (`lr=2e-4` with `ReduceLROnPlateau`), Label Smoothing `0.05` |
| **Best Validation Accuracy** | **89.50%** (Epoch 34) |
| **Hold-out Test Accuracy** | **83.00%** (Macro F1: **81.11%**, Weighted Precision: **85.67%**) |
| **Production Runtime** | ONNX Runtime CPU (`tomato_efficientnetb0_best.onnx`, ~17 MB) |

### Supported Diagnostic Classes (10)

1. `bacterial_spot` — Bercak Bakteri (*Xanthomonas campestris pv. vesicatoria*)
2. `early_blight` — Hawar Daun Dini (*Alternaria solani*)
3. `healthy` — Daun Tomat Sehat (*Solanum lycopersicum*)
4. `late_blight` — Hawar Daun Lanjut (*Phytophthora infestans*)
5. `leaf_mold` — Jamur Daun (*Passalora fulva*)
6. `mosaic_virus` — Virus Mosaik Tomat (*Tomato mosaic virus*)
7. `septoria_spot` — Bercak Daun Septoria (*Septoria lycopersici*)
8. `spotted_spider_mites` — Serangan Tungau Laba-laba (*Tetranychus urticae*)
9. `target_spot` — Bercak Target (*Corynespora cassiicola*)
10. `yellow_leaf_curl` — Virus Keriting Daun Kuning (*Tomato yellow leaf curl virus*)

---

## Project Structure

```text
tomatoleaf-ai/
├── .streamlit/
│   └── config.toml                     # Organic Biophilic light UI theme
├── model/
│   ├── tomato_efficientnetb0_best.onnx # Production ONNX graph (17 MB)
│   ├── class_names.json                # Ordered target class labels
│   ├── training_metrics.json           # Full evaluation report & metrics
│   ├── training_history.csv            # 100-epoch training telemetry
│   └── plots/                          # Training curves & confusion matrix
├── samples/                            # 10 hold-out test leaf samples
├── classifier.py                       # Modular ONNX inference engine
├── disease_info.py                     # Agronomic pathology reference catalog
├── streamlit_app.py                    # Main Streamlit web application
├── requirements.txt                    # Production dependencies
└── README.md
```

---

## Running Locally

```bash
git clone https://github.com/Lenn0109/tomatoleaf-ai.git
cd tomatoleaf-ai
pip install -r requirements.txt
streamlit run streamlit_app.py
```

---

## Deploying on Streamlit Community Cloud

1. Open [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Select repository `Lenn0109/tomatoleaf-ai`, branch `main`, and main file path `streamlit_app.py`.
4. Click **Deploy** — dependencies install automatically from `requirements.txt`.
