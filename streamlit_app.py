"""TomatoLeaf AI — Deep Learning Plant Pathology Diagnostics (Streamlit Web App)."""

from __future__ import annotations

import base64
import hashlib
import html
import importlib
import io
import time
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

import classifier as classifier_module
from classifier import PLOTS_DIR, SAMPLES_DIR, TomatoLeafClassifier
from disease_info import get_disease_info

st.set_page_config(
    page_title="TomatoLeaf AI — Plant Pathology Diagnostics",
    page_icon=":material/eco:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CLASSIFIER_CACHE_VERSION = "v4-biophilic-two-tier-ood"

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fira+Code:wght@400;500;600;700&family=Fira+Sans:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: "Fira Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}

.block-container {
    max-width: 1240px;
    padding-top: 1.75rem;
    padding-bottom: 3rem;
}

.mono {
    font-family: "Fira Code", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-variant-numeric: tabular-nums;
}

.tl-hero {
    background: linear-gradient(135deg, #14532d 0%, #15803d 55%, #059669 100%);
    border-radius: 20px;
    padding: 1.5rem 1.75rem;
    color: #ffffff;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1.25rem;
    flex-wrap: wrap;
    box-shadow: 0 14px 32px -14px rgba(21, 128, 61, 0.45);
    margin-bottom: 1.25rem;
}

.tl-hero-left {
    display: flex;
    align-items: center;
    gap: 1rem;
}

.tl-logo {
    width: 48px;
    height: 48px;
    border-radius: 14px;
    background: rgba(255, 255, 255, 0.16);
    border: 1px solid rgba(255, 255, 255, 0.25);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}

.tl-hero-title {
    font-size: 1.5rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    margin: 0;
    line-height: 1.2;
}

.tl-hero-sub {
    font-size: 0.9rem;
    color: rgba(240, 253, 244, 0.9);
    margin: 0.2rem 0 0;
}

.tl-status-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.45rem 0.95rem;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.26);
    font-size: 0.82rem;
    font-weight: 600;
    color: #ffffff;
}

.tl-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #86efac;
    box-shadow: 0 0 0 3px rgba(134, 239, 172, 0.28);
}

.tl-kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.9rem;
    margin-bottom: 1.25rem;
}

.tl-kpi-card {
    background: #ffffff;
    border: 1px solid #dcece2;
    border-radius: 16px;
    padding: 1rem 1.1rem;
    box-shadow: 0 2px 8px -2px rgba(15, 23, 42, 0.05);
}

.tl-kpi-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    margin-bottom: 0.45rem;
}

.tl-kpi-label {
    font-size: 0.78rem;
    font-weight: 600;
    color: #475569;
}

.tl-kpi-val {
    font-size: 1.45rem;
    font-weight: 700;
    color: #0f172a;
    line-height: 1.2;
}

.tl-kpi-sub {
    font-size: 0.76rem;
    color: #64748b;
    margin-top: 0.25rem;
}

.tl-scan-frame {
    position: relative;
    width: 100%;
    border-radius: 16px;
    overflow: hidden;
    background: #0f172a;
    border: 2px solid #22c55e;
    box-shadow: 0 0 0 4px rgba(34, 197, 94, 0.16), 0 16px 32px -12px rgba(15, 23, 42, 0.35);
    margin: 0.5rem 0 0.75rem;
}

.tl-scan-frame img {
    width: 100%;
    max-height: 360px;
    object-fit: contain;
    display: block;
    filter: contrast(1.06) brightness(0.84);
}

.tl-scan-grid {
    position: absolute;
    inset: 0;
    background:
        linear-gradient(rgba(74, 222, 128, 0.16) 1px, transparent 1px) 0 0 / 24px 24px,
        linear-gradient(90deg, rgba(74, 222, 128, 0.16) 1px, transparent 1px) 0 0 / 24px 24px;
    pointer-events: none;
}

.tl-scan-corner {
    position: absolute;
    width: 26px;
    height: 26px;
    border: 3px solid #4ade80;
    pointer-events: none;
}
.tl-c-tl { top: 12px; left: 12px; border-right: 0; border-bottom: 0; border-radius: 6px 0 0 0; }
.tl-c-tr { top: 12px; right: 12px; border-left: 0; border-bottom: 0; border-radius: 0 6px 0 0; }
.tl-c-bl { bottom: 12px; left: 12px; border-right: 0; border-top: 0; border-radius: 0 0 0 6px; }
.tl-c-br { bottom: 12px; right: 12px; border-left: 0; border-top: 0; border-radius: 0 0 6px 0; }

.tl-scan-beam {
    position: absolute;
    left: 0;
    right: 0;
    top: 50%;
    height: 4px;
    background: linear-gradient(90deg, transparent, #4ade80 22%, #dcfce7 50%, #4ade80 78%, transparent);
    box-shadow: 0 0 20px 3px rgba(74, 222, 128, 0.95);
    animation: tl-sweep 1.1s ease-in-out infinite;
    pointer-events: none;
}

.tl-scan-pill {
    position: absolute;
    left: 50%;
    bottom: 14px;
    transform: translateX(-50%);
    background: rgba(15, 23, 42, 0.88);
    color: #dcfce7;
    border: 1px solid rgba(74, 222, 128, 0.5);
    border-radius: 999px;
    padding: 0.35rem 0.9rem;
    font-size: 0.78rem;
    font-weight: 600;
    white-space: nowrap;
    backdrop-filter: blur(6px);
}

@keyframes tl-sweep {
    0% { transform: translateY(-155px); }
    50% { transform: translateY(155px); }
    100% { transform: translateY(-155px); }
}

@keyframes tl-fade-up {
    from { opacity: 0; transform: translateY(8px); }
    to { opacity: 1; transform: translateY(0); }
}

.tl-card {
    background: #ffffff;
    border: 1px solid #dcece2;
    border-radius: 18px;
    padding: 1.35rem 1.4rem;
    box-shadow: 0 8px 24px -14px rgba(21, 128, 61, 0.16);
    margin-bottom: 1rem;
    animation: tl-fade-up 300ms ease-out;
}

.tl-card-reject {
    background: #fff8f8;
    border: 1.5px solid #fca5a5;
    border-radius: 18px;
    padding: 1.45rem 1.5rem;
    box-shadow: 0 10px 24px -14px rgba(220, 38, 38, 0.22);
    margin-bottom: 1rem;
    animation: tl-fade-up 300ms ease-out;
}

.tl-badge {
    display: inline-flex;
    align-items: center;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 700;
    margin-right: 0.35rem;
}

.tl-badge-green { background: #dcfce7; color: #166534; }
.tl-badge-amber { background: #fef3c7; color: #92400e; }
.tl-badge-orange { background: #ffedd5; color: #9a3412; }
.tl-badge-red { background: #fee2e2; color: #991b1b; }
.tl-badge-slate { background: #e2e8f0; color: #1e293b; }

.tl-gt-match {
    background: #dcfce7;
    border: 1px solid #86efac;
    color: #166534;
    border-radius: 10px;
    padding: 0.6rem 0.85rem;
    font-size: 0.85rem;
    font-weight: 600;
    margin-bottom: 1rem;
}

.tl-gt-miss {
    background: #fee2e2;
    border: 1px solid #fca5a5;
    color: #991b1b;
    border-radius: 10px;
    padding: 0.6rem 0.85rem;
    font-size: 0.85rem;
    font-weight: 600;
    margin-bottom: 1rem;
}

.tl-diag-title {
    font-size: 1.55rem;
    font-weight: 700;
    color: #0f172a;
    margin: 0.45rem 0 0.15rem;
    line-height: 1.2;
}

.tl-diag-sub {
    font-size: 0.88rem;
    color: #475569;
    margin: 0 0 0.7rem;
}

.tl-diag-summary {
    font-size: 0.92rem;
    color: #1e293b;
    margin: 0;
    line-height: 1.55;
}

.tl-conf-box {
    background: #f4faf6;
    border: 1px solid #dcece2;
    border-radius: 14px;
    padding: 0.9rem 1rem;
    margin-top: 1rem;
}

.tl-conf-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 0.45rem;
}

.tl-bar-track {
    width: 100%;
    height: 10px;
    border-radius: 999px;
    background: #e2efe7;
    overflow: hidden;
}

.tl-bar-fill {
    height: 100%;
    border-radius: 999px;
}

.tl-prob-row {
    margin-bottom: 0.65rem;
}

.tl-prob-meta {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 0.5rem;
    font-size: 0.84rem;
    margin-bottom: 0.24rem;
}

.tl-prob-track {
    width: 100%;
    height: 8px;
    border-radius: 999px;
    background: #e6f2ea;
    overflow: hidden;
}

.tl-prob-fill-top {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #15803d, #059669);
}

.tl-prob-fill-rest {
    height: 100%;
    border-radius: 999px;
    background: #94a3b8;
}

.tl-insight {
    background: #f4faf6;
    border: 1px solid #dcece2;
    border-radius: 14px;
    padding: 0.95rem 1.05rem;
    height: 100%;
}

.tl-insight-green {
    background: #f0fdf4;
    border-color: #bbf7d0;
}

.tl-insight h4 {
    margin: 0 0 0.5rem;
    font-size: 0.92rem;
    color: #0f172a;
}

.tl-insight ul, .tl-reason-list {
    margin: 0;
    padding-left: 1.15rem;
    font-size: 0.85rem;
    color: #1e293b;
}

.tl-insight li, .tl-reason-list li {
    margin-bottom: 0.35rem;
}

.tl-tech-footer {
    margin-top: 1rem;
    padding-top: 0.75rem;
    border-top: 1px dashed #cbd5e1;
    font-size: 0.76rem;
    color: #475569;
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem 1.25rem;
}

@media (max-width: 900px) {
    .tl-kpi-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}

@media (max-width: 560px) {
    .tl-kpi-grid {
        grid-template-columns: 1fr;
    }
}
</style>
"""


def render_html(markup: str, target: Any = None) -> None:
    """Render raw HTML safely without 4-space indentation or blank lines."""
    compact = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    (target or st).markdown(compact, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Memuat model EfficientNetB0 (ONNX Runtime)...")
def load_classifier(version: str = CLASSIFIER_CACHE_VERSION) -> TomatoLeafClassifier:
    _ = version
    importlib.reload(classifier_module)
    return classifier_module.TomatoLeafClassifier()


def severity_badge_class(severity: str) -> str:
    return {
        "normal": "tl-badge-green",
        "sedang": "tl-badge-amber",
        "tinggi": "tl-badge-orange",
        "kritis": "tl-badge-red",
    }.get(severity, "tl-badge-slate")


def confidence_bar_color(severity: str) -> str:
    if severity == "normal":
        return "linear-gradient(90deg, #15803d, #16a34a)"
    if severity == "kritis":
        return "linear-gradient(90deg, #dc2626, #ef4444)"
    return "linear-gradient(90deg, #d97706, #f59e0b)"


def image_to_data_uri(image: Image.Image) -> str:
    preview = ImageOps.exif_transpose(image).convert("RGB")
    preview.thumbnail((640, 640))
    buf = io.BytesIO()
    preview.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def build_scan_overlay_html(image: Image.Image, status_text: str) -> str:
    uri = image_to_data_uri(image)
    return (
        f'<div class="tl-scan-frame">'
        f'<img src="{uri}" alt="Pemindaian citra daun tomat" />'
        f'<div class="tl-scan-grid"></div>'
        f'<div class="tl-scan-corner tl-c-tl"></div>'
        f'<div class="tl-scan-corner tl-c-tr"></div>'
        f'<div class="tl-scan-corner tl-c-bl"></div>'
        f'<div class="tl-scan-corner tl-c-br"></div>'
        f'<div class="tl-scan-beam"></div>'
        f'<div class="tl-scan-pill mono">{html.escape(status_text)}</div>'
        f"</div>"
    )


def render_hero_and_kpis(clf: TomatoLeafClassifier) -> None:
    metrics = clf.metrics
    arch = metrics.get("model_architecture", "EfficientNetB0")
    epochs = metrics.get("epochs_trained", 100)
    best_epoch = metrics.get("best_epoch", "-")
    val_acc = metrics.get("best_val_accuracy")
    val_loss = metrics.get("best_val_loss")
    test_acc = metrics.get("test_accuracy")
    macro_f1 = metrics.get("test_macro_f1")
    splits = metrics.get("splits", {})
    total_imgs = splits.get("total", 1001)

    val_acc_txt = f"{val_acc * 100:.2f}%" if isinstance(val_acc, (int, float)) else "--"
    val_loss_txt = f"{val_loss:.4f}" if isinstance(val_loss, (int, float)) else "--"
    test_acc_txt = f"{test_acc * 100:.2f}%" if isinstance(test_acc, (int, float)) else "--"
    f1_txt = f"{macro_f1 * 100:.1f}%" if isinstance(macro_f1, (int, float)) else "--"

    render_html(
        f"""
        <div class="tl-hero">
          <div class="tl-hero-left">
            <div class="tl-logo" aria-hidden="true">
              <svg viewBox="0 0 28 28" width="26" height="26" fill="none" stroke="#ffffff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <path d="M11 20A7 7 0 0 1 9.8 6.1C15.5 5 17 4.48 19 2c1 2 2 4.18 2 8 0 5.5-4.78 10-10 10Z" />
                <path d="M2 21c0-3 1.85-5.36 5.08-6C9.5 14.52 12 13 13 12" />
              </svg>
            </div>
            <div>
              <h1 class="tl-hero-title">TomatoLeaf AI</h1>
              <p class="tl-hero-sub">Deep Learning Plant Pathology Diagnostics &middot; 10-Class Tomato Leaf Classification</p>
            </div>
          </div>
          <div class="tl-status-pill">
            <span class="tl-dot"></span>
            <span class="mono">{html.escape(arch)} &middot; ONNX Runtime Active</span>
          </div>
        </div>
        <div class="tl-kpi-grid">
          <div class="tl-kpi-card">
            <div class="tl-kpi-top">
              <span class="tl-kpi-label">Model Backbone</span>
              <span class="tl-badge tl-badge-green">ImageNet TL</span>
            </div>
            <div class="tl-kpi-val">{html.escape(arch)}</div>
            <div class="tl-kpi-sub">224&times;224 RGB &middot; ONNX Runtime CPU</div>
          </div>
          <div class="tl-kpi-card">
            <div class="tl-kpi-top">
              <span class="tl-kpi-label">Training Schedule</span>
              <span class="tl-badge tl-badge-slate">10 Classes</span>
            </div>
            <div class="tl-kpi-val mono">{epochs} Epochs</div>
            <div class="tl-kpi-sub">{total_imgs:,} Curated Tomato Leaf Images</div>
          </div>
          <div class="tl-kpi-card">
            <div class="tl-kpi-top">
              <span class="tl-kpi-label">Best Validation Acc</span>
              <span class="tl-badge tl-badge-green">Epoch {best_epoch}</span>
            </div>
            <div class="tl-kpi-val mono">{val_acc_txt}</div>
            <div class="tl-kpi-sub">Val Loss: {val_loss_txt}</div>
          </div>
          <div class="tl-kpi-card">
            <div class="tl-kpi-top">
              <span class="tl-kpi-label">Unseen Test Accuracy</span>
              <span class="tl-badge tl-badge-amber">F1 {f1_txt}</span>
            </div>
            <div class="tl-kpi-val mono">{test_acc_txt}</div>
            <div class="tl-kpi-sub">{splits.get("test", 100)} Hold-out Test Samples</div>
          </div>
        </div>
        """
    )


def render_non_leaf_card(result: Dict[str, Any], source_label: str) -> None:
    val = result.get("validation", {})
    stage = result.get("rejection_stage") or val.get("rejection_stage") or "non_leaf_visual"
    reasons = val.get("reasons", ["Citra tidak memenuhi karakteristik visual daun tomat."])
    m = val.get("metrics", {})
    im = result.get("image_info", {})
    reasons_li = "".join(f"<li>{html.escape(r)}</li>" for r in reasons)

    if stage == "non_tomato_foliage":
        badge_txt = "TIDAK TERIDENTIFIKASI SEBAGAI DAUN TOMAT"
        title_txt = "Daun Tidak Cocok dengan Pola Daun Tomat"
        desc_txt = (
            f"Gambar <strong>{html.escape(source_label)}</strong> tampak seperti daun alami, namun keyakinan "
            f"model terlalu rendah (<span class=\"mono\">{result.get('confidence', 0.0):.2f}%</span>) sehingga "
            "kemungkinan besar merupakan <strong>daun tanaman jenis lain</strong> (bukan daun tomat) atau foto kurang jelas."
        )
        metrics_html = (
            f'<span>Peak Confidence: {m.get("peak_confidence_pct", result.get("confidence", 0.0))}%</span>'
            f'<span>Entropy: {m.get("entropy", result.get("entropy", 0.0))}</span>'
        )
    else:
        badge_txt = "BUKAN CITRA DAUN TOMAT"
        title_txt = "Citra Tidak Dikenali Sebagai Daun Tomat"
        desc_txt = (
            f"Sistem mendeteksi bahwa gambar yang diunggah (<strong>{html.escape(source_label)}</strong>) bukan foto daun tomat, "
            "sehingga diagnosis penyakit tidak ditampilkan agar tidak menghasilkan prediksi keliru."
        )
        metrics_html = (
            f'<span>Area Daun Hijau: {m.get("foliage_coverage_pct", 0.0)}%</span>'
            f'<span>Piksel Hitam/Putih Pekat: {m.get("pure_bw_pct", 0.0)}%</span>'
            f'<span>Warna Neon/Grafis: {m.get("neon_graphic_pct", 0.0)}%</span>'
        )

    render_html(
        f"""
        <div class="tl-card-reject">
          <div>
            <span class="tl-badge tl-badge-red">{badge_txt}</span>
            <span class="tl-badge tl-badge-slate mono">Validasi Ditolak</span>
          </div>
          <h2 class="tl-diag-title" style="color:#991b1b;">{title_txt}</h2>
          <p class="tl-diag-summary" style="margin-bottom:0.85rem;">{desc_txt}</p>
          <div class="tl-insight" style="background:#ffffff;border-color:#fecaca;">
            <h4>Alasan Penolakan Validasi:</h4>
            <ul class="tl-reason-list">{reasons_li}</ul>
          </div>
          <div class="tl-insight tl-insight-green" style="margin-top:0.85rem;">
            <h4>Panduan Foto yang Valid:</h4>
            <ul class="tl-reason-list">
              <li>Gunakan foto <strong>1 helai daun tomat</strong> yang jelas dan fokus di tengah bingkai.</li>
              <li>Model dilatih khusus untuk 10 kelas daun tomat (bukan daun kelor/tanaman lain, meme, atau screenshot).</li>
              <li>Atau coba mode <strong>Sampel Uji (10 Kelas)</strong> di sebelah kiri untuk contoh foto daun tomat asli.</li>
            </ul>
          </div>
          <div class="tl-tech-footer mono">
            <span>File: {html.escape(source_label)}</span>
            <span>Resolusi: {im.get("width", "-")}×{im.get("height", "-")} px</span>
            {metrics_html}
          </div>
        </div>
        """
    )


def render_prediction_panel(
    result: Dict[str, Any],
    source_label: str,
    ground_truth: Optional[str] = None,
) -> None:
    if not result.get("is_valid_leaf", True):
        render_non_leaf_card(result, source_label)
        return

    info = result["disease"]
    conf = float(result["confidence"])
    sev = info.get("severity", "sedang")
    sev_cls = severity_badge_class(sev)
    bar_bg = confidence_bar_color(sev)

    gt_html = ""
    if ground_truth:
        gt_info = get_disease_info(ground_truth)
        is_match = result["predicted_class"] == ground_truth
        banner_cls = "tl-gt-match" if is_match else "tl-gt-miss"
        verdict = "PREDIKSI COCOK" if is_match else "PREDIKSI BERBEDA"
        gt_html = (
            f'<div class="{banner_cls}">'
            f"{verdict} &middot; Label Aktual Test Set: <strong>{html.escape(gt_info['name_id'])}</strong> "
            f'(<span class="mono">{html.escape(ground_truth)}</span>)'
            f"</div>"
        )

    render_html(
        f"""
        <div class="tl-card">
          {gt_html}
          <div>
            <span class="tl-badge tl-badge-slate">{html.escape(info['category'])}</span>
            <span class="tl-badge {sev_cls}">{html.escape(info['severity_label'])}</span>
            <span class="tl-badge tl-badge-slate mono">{result['inference_ms']:.1f} ms</span>
          </div>
          <h2 class="tl-diag-title">{html.escape(info['name_id'])}</h2>
          <p class="tl-diag-sub">
            {html.escape(info['name_en'])} (<span class="mono">{html.escape(result['predicted_class'])}</span>)
            &middot; <em>{html.escape(info['scientific_name'])}</em>
          </p>
          <p class="tl-diag-summary">{html.escape(info['summary'])}</p>
          <div class="tl-conf-box">
            <div class="tl-conf-head">
              <span style="font-size:0.84rem;font-weight:600;color:#475569;">Confidence Score</span>
              <span class="mono" style="font-size:1.15rem;font-weight:700;color:#0f172a;">{conf:.2f}%</span>
            </div>
            <div class="tl-bar-track">
              <div class="tl-bar-fill" style="width:{min(max(conf, 1.0), 100.0):.2f}%;background:{bar_bg};"></div>
            </div>
          </div>
        </div>
        """
    )

    show_all = st.toggle("Tampilkan seluruh 10 kelas probabilitas", value=False, key="toggle_all_probs")
    preds = result["predictions"] if show_all else result["predictions"][:5]

    prob_rows: List[str] = []
    for idx, p in enumerate(preds):
        fill_cls = "tl-prob-fill-top" if idx == 0 else "tl-prob-fill-rest"
        name_html = (
            f"<strong>{html.escape(p['name_id'])}</strong>"
            if idx == 0
            else html.escape(p["name_id"])
        )
        width_pct = max(float(p["probability"]), 0.7)
        prob_rows.append(
            f'<div class="tl-prob-row">'
            f'<div class="tl-prob-meta">'
            f'<span>{name_html} <span class="mono" style="color:#64748b;font-size:0.75rem;">{html.escape(p["class_id"])}</span></span>'
            f'<span class="mono" style="font-weight:600;">{p["probability"]:.2f}%</span>'
            f"</div>"
            f'<div class="tl-prob-track">'
            f'<div class="{fill_cls}" style="width:{width_pct:.2f}%;"></div>'
            f"</div>"
            f"</div>"
        )

    render_html(
        f"""
        <div class="tl-card">
          <h3 style="margin:0 0 0.85rem;font-size:0.98rem;color:#0f172a;">Distribusi Probabilitas Kelas</h3>
          {"".join(prob_rows)}
        </div>
        """
    )

    col_s, col_r = st.columns(2, gap="medium")
    symptoms_li = "".join(f"<li>{html.escape(s)}</li>" for s in info.get("symptoms", []))
    recs_li = "".join(f"<li>{html.escape(r)}</li>" for r in info.get("recommendations", []))
    with col_s:
        render_html(f'<div class="tl-insight"><h4>Ciri &amp; Gejala Visual</h4><ul>{symptoms_li}</ul></div>')
    with col_r:
        render_html(
            f'<div class="tl-insight tl-insight-green"><h4>Rekomendasi Penanganan</h4><ul>{recs_li}</ul></div>'
        )

    im = result["image_info"]
    render_html(
        f"""
        <div class="tl-tech-footer mono">
          <span>Source: {html.escape(source_label)}</span>
          <span>Original: {im['width']}&times;{im['height']} px</span>
          <span>Model Input: {html.escape(im['model_input'])}</span>
          <span>Engine: {html.escape(result['engine'])}</span>
        </div>
        """
    )


def render_diagnostics_tab(clf: TomatoLeafClassifier) -> None:
    left, right = st.columns([1.0, 1.2], gap="large")

    selected_image: Optional[Image.Image] = None
    image_key: Optional[str] = None
    source_label = ""
    ground_truth: Optional[str] = None
    run_benchmark = False
    sample_files: List[Tuple[str, Any]] = []

    with left:
        mode = st.radio(
            "Sumber Citra Daun",
            ["Unggah Gambar", "Sampel Uji (10 Kelas)", "Kamera"],
            horizontal=True,
            label_visibility="collapsed",
        )

        if mode == "Unggah Gambar":
            uploaded = st.file_uploader(
                "Pilih atau seret foto daun tomat (JPG, PNG, WEBP, BMP)",
                type=["jpg", "jpeg", "png", "webp", "bmp"],
                help="Ukuran maksimal 15 MB. Unggah foto daun tomat lalu tekan tombol Analisis Citra Daun.",
            )
            if uploaded is not None:
                raw_bytes = uploaded.getvalue()
                digest = hashlib.md5(raw_bytes).hexdigest()[:12]
                selected_image = Image.open(io.BytesIO(raw_bytes))
                source_label = uploaded.name
                image_key = f"upload:{uploaded.name}:{digest}"

        elif mode == "Sampel Uji (10 Kelas)":
            sample_files = [
                (cls, SAMPLES_DIR / f"{cls}.jpg")
                for cls in clf.class_names
                if (SAMPLES_DIR / f"{cls}.jpg").exists()
            ]
            if sample_files:
                labels_map = {
                    f"{get_disease_info(cls)['name_id']} ({cls})": (cls, path)
                    for cls, path in sample_files
                }
                chosen_label = st.selectbox(
                    "Pilih sampel citra dari hold-out test set:",
                    list(labels_map.keys()),
                )
                cls_id, sample_path = labels_map[chosen_label]
                selected_image = Image.open(sample_path)
                source_label = sample_path.name
                ground_truth = cls_id
                image_key = f"sample:{cls_id}"
            else:
                st.info("Folder sampel uji belum tersedia.")

        else:
            cam_photo = st.camera_input("Ambil foto daun tomat dengan kamera")
            if cam_photo is not None:
                raw_bytes = cam_photo.getvalue()
                digest = hashlib.md5(raw_bytes).hexdigest()[:12]
                selected_image = Image.open(io.BytesIO(raw_bytes))
                source_label = "camera_capture.jpg"
                image_key = f"camera:{digest}"

        preview_slot = st.empty()
        if selected_image is not None:
            preview_slot.image(
                selected_image,
                caption=f"{source_label} ({selected_image.width}×{selected_image.height} px)",
                width="stretch",
            )
        else:
            render_html(
                """
                <div class="tl-card" style="text-align:center;padding:2.5rem 1.5rem;">
                  <p style="font-weight:700;font-size:1.02rem;color:#0f172a;margin:0 0 0.4rem;">
                    Belum Ada Citra Dipilih
                  </p>
                  <p style="font-size:0.88rem;color:#475569;margin:0;">
                    Unggah foto daun tomat atau pilih mode <strong>Sampel Uji (10 Kelas)</strong>, lalu klik tombol <strong>Analisis Citra Daun</strong>.
                  </p>
                </div>
                """,
                target=preview_slot,
            )

        analyze_clicked = st.button(
            "Analisis Citra Daun",
            type="primary",
            disabled=selected_image is None,
            width="stretch",
        )

        if mode == "Sampel Uji (10 Kelas)" and sample_files:
            run_benchmark = st.button(
                "Jalankan Benchmark 10 Sampel Sekaligus",
                type="secondary",
                width="stretch",
            )

        if run_benchmark and sample_files:
            rows = []
            matched = 0
            total_ms = 0.0
            bench_prog = st.progress(0, text="Menjalankan benchmark 10 kelas...")
            for idx, (s_cls, s_path) in enumerate(sample_files, start=1):
                with Image.open(s_path) as s_img:
                    res = clf.predict_pil(s_img, enforce_leaf_gate=True)
                ok = res["is_valid_leaf"] and res["predicted_class"] == s_cls
                matched += int(ok)
                total_ms += res["inference_ms"]
                rows.append(
                    {
                        "Aktual": get_disease_info(s_cls)["name_id"],
                        "Prediksi": res["disease"]["name_id"] if res["disease"] else "Ditolak",
                        "Confidence": f"{res['confidence']:.1f}%",
                        "Latency": f"{res['inference_ms']:.1f} ms",
                        "Status": "Cocok" if ok else "Berbeda",
                    }
                )
                bench_prog.progress(
                    int(idx / len(sample_files) * 100),
                    text=f"Menguji kelas {idx}/{len(sample_files)}...",
                )
                time.sleep(0.08)
            bench_prog.empty()
            avg_ms = total_ms / max(1, len(sample_files))
            st.success(
                f"Benchmark 10 Kelas Unseen: {matched}/{len(sample_files)} Benar "
                f"({matched / len(sample_files) * 100:.0f}%) — Rata-rata {avg_ms:.1f} ms/citra"
            )
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    with right:
        result_slot = st.empty()

        if analyze_clicked and selected_image is not None and image_key is not None:
            stages = [
                (25, "[1/4] Validasi Citra Daun & Pra-pemrosesan 224×224...", 0.40),
                (58, "[2/4] Ekstraksi Fitur Tekstur (EfficientNetB0)...", 0.46),
                (88, "[3/4] Inferensi 10 Kelas & Uji Entropi (ONNX)...", 0.42),
                (100, "[4/4] Menyusun Hasil Diagnosis & Rekomendasi...", 0.32),
            ]
            computed_result: Optional[Dict[str, Any]] = None

            with result_slot.container():
                render_html(
                    """
                    <div class="tl-card" style="padding:1.6rem;">
                      <span class="tl-badge tl-badge-green">SCANNING ACTIVE</span>
                      <h2 style="margin:0.5rem 0 0.25rem;font-size:1.3rem;color:#0f172a;">
                        Menganalisis Citra Daun Tomat...
                      </h2>
                      <p style="margin:0;font-size:0.88rem;color:#475569;">
                        Sistem memverifikasi objek daun tomat lalu memindai tekstur bercak dengan EfficientNetB0 + ONNX Runtime.
                      </p>
                    </div>
                    """
                )
                progress_bar = st.progress(5, text="Menyiapkan pipeline analisis...")
                stage_log = st.empty()
                completed_lines: List[str] = []

                for pct, label, delay in stages:
                    render_html(build_scan_overlay_html(selected_image, label), target=preview_slot)
                    progress_bar.progress(pct, text=label)
                    completed_lines.append(f"- `{pct:3d}%` {label}")
                    stage_log.markdown("\n".join(completed_lines))

                    if pct == 25:
                        computed_result = clf.predict_pil(selected_image, enforce_leaf_gate=True)
                        if computed_result.get("rejection_stage") == "non_leaf_visual":
                            time.sleep(0.42)
                            progress_bar.progress(100, text="Validasi selesai: bukan citra daun tomat.")
                            break
                    elif pct == 88 and computed_result is not None and not computed_result["is_valid_leaf"]:
                        time.sleep(0.35)
                        progress_bar.progress(100, text="Validasi selesai: tidak cocok dengan pola daun tomat.")
                        break
                    time.sleep(delay)

            if computed_result is None:
                computed_result = clf.predict_pil(selected_image, enforce_leaf_gate=True)

            preview_slot.image(
                selected_image,
                caption=f"{source_label} ({selected_image.width}×{selected_image.height} px)",
                width="stretch",
            )

            st.session_state["analyzed_key"] = image_key
            st.session_state["analyzed_result"] = computed_result
            st.session_state["analyzed_source"] = source_label
            st.session_state["analyzed_gt"] = ground_truth
            result_slot.empty()

        if (
            selected_image is not None
            and image_key is not None
            and st.session_state.get("analyzed_key") == image_key
            and st.session_state.get("analyzed_result") is not None
        ):
            render_prediction_panel(
                st.session_state["analyzed_result"],
                source_label=st.session_state.get("analyzed_source", source_label),
                ground_truth=st.session_state.get("analyzed_gt"),
            )
        elif selected_image is not None:
            render_html(
                f"""
                <div class="tl-card" style="text-align:center;padding:3.8rem 2rem;">
                  <span class="tl-badge tl-badge-green">CITRA SIAP DIANALISIS</span>
                  <h2 style="margin:0.7rem 0 0.5rem;font-size:1.3rem;color:#0f172a;">
                    Klik Tombol &ldquo;Analisis Citra Daun&rdquo;
                  </h2>
                  <p style="margin:0 auto;max-width:44ch;font-size:0.92rem;color:#475569;">
                    Foto <strong>{html.escape(source_label)}</strong> sudah siap di panel kiri. Tekan tombol
                    <strong>Analisis Citra Daun</strong> untuk memvalidasi daun dan memulai diagnosis lengkap.
                  </p>
                </div>
                """,
                target=result_slot,
            )
        else:
            render_html(
                """
                <div class="tl-card" style="text-align:center;padding:4rem 2rem;">
                  <h2 style="margin:0 0 0.6rem;font-size:1.25rem;color:#0f172a;">Siap Mendiagnosis Daun Tomat</h2>
                  <p style="margin:0 auto;max-width:44ch;font-size:0.92rem;color:#475569;">
                    Unggah citra daun tomat atau pilih salah satu dari 10 sampel hold-out test di panel kiri,
                    lalu klik <strong>Analisis Citra Daun</strong> untuk menjalankan pemindaian EfficientNetB0.
                  </p>
                </div>
                """,
                target=result_slot,
            )


def render_evaluation_tab(clf: TomatoLeafClassifier) -> None:
    metrics = clf.metrics

    st.subheader("Visualisasi Pelatihan & Evaluasi Model")
    plot_specs: List[Tuple[str, str, str]] = [
        (
            "training_curves_100epochs.png",
            "Kurva Akurasi & Loss (100 Epoch)",
            "Perkembangan akurasi dan loss training vs validasi selama 100 epoch penuh.",
        ),
        (
            "confusion_matrix_test.png",
            "Confusion Matrix — Hold-out Test Set",
            "Distribusi prediksi model terbaik pada 100 citra test unseen (10 kelas).",
        ),
        (
            "sample_test_predictions.png",
            "Contoh Prediksi Data Test Unseen",
            "Perbandingan label aktual vs prediksi model EfficientNetB0 pada sampel tiap kelas.",
        ),
        (
            "dataset_distribution.png",
            "Distribusi Dataset (10 Kelas)",
            "Proporsi citra pada split Train (701), Valid (200), dan Test (100).",
        ),
    ]

    available = [(PLOTS_DIR / fn, title, cap) for fn, title, cap in plot_specs if (PLOTS_DIR / fn).exists()]
    if available:
        for i in range(0, len(available), 2):
            cols = st.columns(2, gap="medium")
            for col, (path, title, cap) in zip(cols, available[i : i + 2]):
                with col:
                    st.markdown(f"**{title}**")
                    st.image(str(path), caption=cap, width="stretch")
    else:
        st.info("Grafik evaluasi tidak ditemukan di folder model/plots/.")

    st.divider()
    st.subheader("Classification Report per Kelas (Test Set — 100 Citra)")

    report = metrics.get("classification_report")
    if isinstance(report, dict):
        rows = []
        for cls in clf.class_names:
            if cls in report:
                r = report[cls]
                rows.append(
                    {
                        "Class ID": cls,
                        "Nama Penyakit": get_disease_info(cls)["name_id"],
                        "Precision (%)": round(float(r["precision"]) * 100, 2),
                        "Recall (%)": round(float(r["recall"]) * 100, 2),
                        "F1-Score (%)": round(float(r["f1-score"]) * 100, 2),
                        "Support": int(round(float(r["support"]))),
                    }
                )
        for agg_key, agg_label in [("macro avg", "Macro Average"), ("weighted avg", "Weighted Average")]:
            if agg_key in report:
                r = report[agg_key]
                rows.append(
                    {
                        "Class ID": agg_label,
                        "Nama Penyakit": "Ringkasan 10 Kelas",
                        "Precision (%)": round(float(r["precision"]) * 100, 2),
                        "Recall (%)": round(float(r["recall"]) * 100, 2),
                        "F1-Score (%)": round(float(r["f1-score"]) * 100, 2),
                        "Support": int(round(float(r["support"]))),
                    }
                )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    else:
        st.info("Laporan evaluasi belum tersedia di training_metrics.json.")


def render_catalog_tab(clf: TomatoLeafClassifier) -> None:
    st.subheader("Katalog Referensi 10 Kelas Daun Tomat")
    selected_cat = st.radio(
        "Filter kategori:",
        ["Semua", "Jamur", "Virus", "Bakteri", "Hama", "Sehat"],
        horizontal=True,
    )

    items = [get_disease_info(c) for c in clf.class_names]
    if selected_cat != "Semua":
        items = [it for it in items if it["category"] == selected_cat]

    for i in range(0, len(items), 2):
        cols = st.columns(2, gap="medium")
        for col, item in zip(cols, items[i : i + 2]):
            with col:
                sample_path = SAMPLES_DIR / f"{item['id']}.jpg"
                with st.container(border=True):
                    c_img, c_txt = st.columns([0.32, 0.68], gap="small")
                    with c_img:
                        if sample_path.exists():
                            st.image(str(sample_path), width="stretch")
                    with c_txt:
                        sev_cls = severity_badge_class(item["severity"])
                        render_html(
                            f"""
                            <span class="tl-badge tl-badge-slate">{html.escape(item['category'])}</span>
                            <span class="tl-badge {sev_cls}">{html.escape(item['severity_label'])}</span>
                            <h4 style="margin:0.35rem 0 0.1rem;font-size:1.05rem;">{html.escape(item['name_id'])}</h4>
                            <p style="margin:0 0 0.4rem;font-size:0.8rem;color:#475569;">
                              <em>{html.escape(item['scientific_name'])}</em> &middot;
                              <span class="mono">{html.escape(item['id'])}</span>
                            </p>
                            <p style="margin:0;font-size:0.85rem;color:#1e293b;">{html.escape(item['summary'])}</p>
                            """
                        )
                    with st.expander("Lihat Gejala & Penanganan"):
                        st.markdown("**Gejala Visual:**")
                        for s in item["symptoms"]:
                            st.markdown(f"- {s}")
                        st.markdown("**Rekomendasi Penanganan:**")
                        for r in item["recommendations"]:
                            st.markdown(f"- {r}")


def main() -> None:
    render_html(CUSTOM_CSS)
    clf = load_classifier(CLASSIFIER_CACHE_VERSION)
    render_hero_and_kpis(clf)

    tab_diag, tab_eval, tab_cat = st.tabs(
        ["Leaf Diagnostics", "Model Evaluation", "Disease Catalog (10 Classes)"]
    )
    with tab_diag:
        render_diagnostics_tab(clf)
    with tab_eval:
        render_evaluation_tab(clf)
    with tab_cat:
        render_catalog_tab(clf)


if __name__ == "__main__":
    main()
