"""TomatoLeaf AI — Swiss Botanical Herbarium Diagnostics Interface (Streamlit)."""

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
    page_title="TomatoLeaf AI — Botanical Pathology Lab",
    page_icon=":material/eco:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CLASSIFIER_CACHE_VERSION = "v3-two-tier-ood-herbarium"

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;0,6..72,600;0,6..72,700;1,6..72,400;1,6..72,500&family=Public+Sans:wght@400;500;600;700&display=swap');

:root {
    --paper: #F6F3EC;
    --surface: #FDFCF9;
    --ink: #141714;
    --ink-muted: #575B54;
    --rule: #D6D0C4;
    --rule-strong: #141714;
    --pine: #1B4332;
    --pine-dark: #122E22;
    --pine-tint: #E7F0EB;
    --ochre: #7C4D03;
    --ochre-tint: #F7EED7;
    --terracotta: #9A3412;
    --terracotta-tint: #FBE9E0;
    --crimson: #991B1B;
    --crimson-tint: #F9E5E5;
}

html, body, [class*="css"] {
    font-family: "Public Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    color: var(--ink);
}

.stApp {
    background-color: var(--paper);
}

.block-container {
    max-width: 1220px;
    padding-top: 1.5rem;
    padding-bottom: 4rem;
}

.serif {
    font-family: "Newsreader", Georgia, "Times New Roman", serif;
}

.mono {
    font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-variant-numeric: tabular-nums;
}

/* Override Streamlit default widgets to match Swiss Herbarium precision */
div[data-testid="stTabs"] [role="tablist"] {
    gap: 2rem;
    border-bottom: 1px solid var(--rule);
    padding-bottom: 0;
    margin-bottom: 1.5rem;
}

div[data-testid="stTabs"] button[role="tab"] {
    font-family: "JetBrains Mono", monospace;
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--ink-muted);
    padding: 0.65rem 0.1rem 0.75rem;
    border-radius: 0;
    border: none;
    background: transparent;
}

div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    color: var(--ink);
    border-bottom: 2px solid var(--ink);
}

div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {
    background-color: var(--ink) !important;
    height: 2px !important;
}

button[kind="primary"] {
    background-color: var(--pine) !important;
    color: #FDFCF9 !important;
    border: 1px solid var(--pine) !important;
    border-radius: 4px !important;
    font-family: "JetBrains Mono", monospace !important;
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.06em !important;
    text-transform: uppercase !important;
    padding: 0.68rem 1.2rem !important;
    transition: background-color 160ms ease, transform 120ms ease !important;
}

button[kind="primary"]:hover:not(:disabled) {
    background-color: var(--pine-dark) !important;
    border-color: var(--pine-dark) !important;
}

button[kind="secondary"] {
    background-color: var(--surface) !important;
    color: var(--ink) !important;
    border: 1px solid var(--ink) !important;
    border-radius: 4px !important;
    font-family: "JetBrains Mono", monospace !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.05em !important;
    text-transform: uppercase !important;
}

button[kind="secondary"]:hover:not(:disabled) {
    background-color: #EDE8DC !important;
}

div[data-testid="stFileUploader"] section {
    background-color: var(--surface);
    border: 1px dashed #A8A08E;
    border-radius: 4px;
}

/* Editorial Masthead */
.hb-masthead {
    border-top: 2px solid var(--ink);
    padding-top: 0.85rem;
    margin-bottom: 1.4rem;
}

.hb-meta-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.5rem 1rem;
    font-size: 0.72rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--ink-muted);
    margin-bottom: 0.7rem;
}

.hb-live-tag {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    color: var(--pine);
    font-weight: 600;
}

.hb-live-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--pine);
}

.hb-title-row {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    flex-wrap: wrap;
    gap: 0.8rem 2rem;
    padding-bottom: 1.15rem;
}

.hb-h1 {
    font-family: "Newsreader", Georgia, serif;
    font-size: clamp(2rem, 3.2vw, 2.75rem);
    font-weight: 600;
    letter-spacing: -0.025em;
    line-height: 1.05;
    margin: 0;
    color: var(--ink);
}

.hb-h1 em {
    font-style: italic;
    font-weight: 400;
    color: var(--pine);
}

.hb-lead {
    max-width: 44ch;
    font-size: 0.9rem;
    line-height: 1.5;
    color: var(--ink-muted);
    margin: 0;
}

/* Swiss Unified Telemetry Strip */
.hb-spec-strip {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    border-top: 1px solid var(--ink);
    border-bottom: 1px solid var(--ink);
    background: var(--surface);
}

.hb-spec-cell {
    padding: 0.85rem 1rem;
    border-right: 1px solid var(--rule);
}

.hb-spec-cell:last-child {
    border-right: none;
}

.hb-spec-k {
    font-family: "JetBrains Mono", monospace;
    font-size: 0.68rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--ink-muted);
    margin-bottom: 0.3rem;
}

.hb-spec-v {
    font-family: "JetBrains Mono", monospace;
    font-size: 1.32rem;
    font-weight: 600;
    color: var(--ink);
    line-height: 1.15;
}

.hb-spec-s {
    font-size: 0.76rem;
    color: var(--ink-muted);
    margin-top: 0.22rem;
}

/* Specimen Frame & Precision Optical Scanner */
.hb-plate {
    background: var(--surface);
    border: 1px solid var(--rule);
    border-radius: 4px;
    padding: 0.75rem;
    margin: 0.5rem 0 0.85rem;
}

.hb-plate-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-family: "JetBrains Mono", monospace;
    font-size: 0.7rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--ink-muted);
    padding-bottom: 0.5rem;
    margin-bottom: 0.6rem;
    border-bottom: 1px solid var(--rule);
}

.hb-scan-stage {
    position: relative;
    width: 100%;
    background: #101411;
    overflow: hidden;
    border: 1px solid var(--pine);
}

.hb-scan-stage img {
    width: 100%;
    max-height: 350px;
    object-fit: contain;
    display: block;
    filter: contrast(1.04) brightness(0.82);
}

.hb-scan-reticle {
    position: absolute;
    inset: 0;
    background:
        linear-gradient(rgba(134, 239, 172, 0.12) 1px, transparent 1px) 0 0 / 28px 28px,
        linear-gradient(90deg, rgba(134, 239, 172, 0.12) 1px, transparent 1px) 0 0 / 28px 28px;
    pointer-events: none;
}

.hb-reticle-mark {
    position: absolute;
    width: 22px;
    height: 22px;
    border: 2px solid #86efac;
    pointer-events: none;
}
.hb-rm-tl { top: 12px; left: 12px; border-right: 0; border-bottom: 0; }
.hb-rm-tr { top: 12px; right: 12px; border-left: 0; border-bottom: 0; }
.hb-rm-bl { bottom: 12px; left: 12px; border-right: 0; border-top: 0; }
.hb-rm-br { bottom: 12px; right: 12px; border-left: 0; border-top: 0; }

.hb-laser {
    position: absolute;
    left: 0;
    right: 0;
    top: 50%;
    height: 2px;
    background: linear-gradient(90deg, transparent, #86efac 20%, #ffffff 50%, #86efac 80%, transparent);
    box-shadow: 0 0 14px 2px rgba(134, 239, 172, 0.85);
    animation: hb-sweep 1.15s ease-in-out infinite;
    pointer-events: none;
}

.hb-scan-readout {
    position: absolute;
    left: 12px;
    right: 12px;
    bottom: 12px;
    background: rgba(16, 20, 17, 0.9);
    color: #e7f0eb;
    border: 1px solid rgba(134, 239, 172, 0.35);
    padding: 0.4rem 0.7rem;
    font-family: "JetBrains Mono", monospace;
    font-size: 0.74rem;
    letter-spacing: 0.03em;
    text-align: center;
}

@keyframes hb-sweep {
    0% { transform: translateY(-150px); }
    50% { transform: translateY(150px); }
    100% { transform: translateY(-150px); }
}

/* Diagnostic Dossier Panels */
.hb-dossier {
    background: var(--surface);
    border: 1px solid var(--rule);
    border-top: 3px solid var(--ink);
    border-radius: 4px;
    padding: 1.5rem 1.6rem;
    margin-bottom: 1rem;
}

.hb-dossier-pine {
    border-top-color: var(--pine);
}

.hb-dossier-reject {
    background: #FDF9F9;
    border: 1px solid #DFBABA;
    border-left: 4px solid var(--crimson);
    border-top: 1px solid #DFBABA;
    border-radius: 4px;
    padding: 1.5rem 1.6rem;
    margin-bottom: 1rem;
}

.hb-kicker {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.5rem;
    font-family: "JetBrains Mono", monospace;
    font-size: 0.71rem;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: var(--ink-muted);
    padding-bottom: 0.75rem;
    border-bottom: 1px solid var(--rule);
    margin-bottom: 1rem;
}

.hb-tag {
    display: inline-block;
    padding: 0.16rem 0.5rem;
    border-radius: 2px;
    font-family: "JetBrains Mono", monospace;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-right: 0.35rem;
}

.hb-tag-normal { background: var(--pine-tint); color: var(--pine); border: 1px solid #B7D1C3; }
.hb-tag-sedang { background: var(--ochre-tint); color: var(--ochre); border: 1px solid #E3CE9E; }
.hb-tag-tinggi { background: var(--terracotta-tint); color: var(--terracotta); border: 1px solid #EBC5B2; }
.hb-tag-kritis { background: var(--crimson-tint); color: var(--crimson); border: 1px solid #E5B4B4; }
.hb-tag-neutral { background: #EDEAE1; color: var(--ink); border: 1px solid var(--rule); }

.hb-gt-line {
    padding: 0.55rem 0.8rem;
    border-radius: 2px;
    font-family: "JetBrains Mono", monospace;
    font-size: 0.76rem;
    margin-bottom: 1rem;
}
.hb-gt-ok { background: var(--pine-tint); color: var(--pine); border-left: 3px solid var(--pine); }
.hb-gt-no { background: var(--crimson-tint); color: var(--crimson); border-left: 3px solid var(--crimson); }

.hb-diag-name {
    font-family: "Newsreader", Georgia, serif;
    font-size: 1.95rem;
    font-weight: 600;
    line-height: 1.12;
    letter-spacing: -0.02em;
    color: var(--ink);
    margin: 0.35rem 0 0.25rem;
}

.hb-latin {
    font-family: "Newsreader", Georgia, serif;
    font-style: italic;
    font-size: 1rem;
    color: var(--ink-muted);
    margin: 0 0 0.85rem;
}

.hb-summary {
    font-size: 0.92rem;
    line-height: 1.6;
    color: #272B27;
    margin: 0 0 1.2rem;
}

/* Calibrated Confidence Gauge */
.hb-scale-box {
    background: var(--paper);
    border: 1px solid var(--rule);
    padding: 0.9rem 1rem;
}

.hb-scale-top {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 0.5rem;
}

.hb-scale-lbl {
    font-family: "JetBrains Mono", monospace;
    font-size: 0.72rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--ink-muted);
}

.hb-scale-num {
    font-family: "JetBrains Mono", monospace;
    font-size: 1.35rem;
    font-weight: 700;
    color: var(--ink);
}

.hb-meter-track {
    width: 100%;
    height: 8px;
    background: #E4DFD3;
    overflow: hidden;
}

.hb-meter-fill {
    height: 100%;
}

.hb-ticks {
    display: flex;
    justify-content: space-between;
    font-family: "JetBrains Mono", monospace;
    font-size: 0.66rem;
    color: #7D8179;
    margin-top: 0.3rem;
}

/* Probability Spectrum Table */
.hb-prob-table {
    background: var(--surface);
    border: 1px solid var(--rule);
    border-radius: 4px;
    padding: 1.15rem 1.35rem;
    margin-bottom: 1rem;
}

.hb-section-kicker {
    font-family: "JetBrains Mono", monospace;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: var(--ink-muted);
    margin: 0 0 0.85rem;
}

.hb-prob-row {
    padding: 0.5rem 0;
    border-bottom: 1px solid #ECE7DC;
}

.hb-prob-row:last-child {
    border-bottom: none;
    padding-bottom: 0;
}

.hb-prob-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 0.75rem;
    font-size: 0.86rem;
    margin-bottom: 0.3rem;
}

.hb-prob-bar-bg {
    width: 100%;
    height: 5px;
    background: #EAE5D9;
}

.hb-prob-bar-fg {
    height: 100%;
    background: var(--pine);
}

.hb-prob-bar-fg-muted {
    height: 100%;
    background: #9B988D;
}

/* Two-Column Clinical Notes */
.hb-notes-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    background: var(--surface);
    border: 1px solid var(--rule);
    border-radius: 4px;
    margin-bottom: 0.9rem;
}

.hb-note-col {
    padding: 1.15rem 1.25rem;
}

.hb-note-col:first-child {
    border-right: 1px solid var(--rule);
}

.hb-note-col h4 {
    font-family: "JetBrains Mono", monospace;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: var(--pine);
    margin: 0 0 0.65rem;
}

.hb-note-col ul, .hb-plain-list {
    margin: 0;
    padding-left: 1.1rem;
    font-size: 0.86rem;
    line-height: 1.55;
    color: #242824;
}

.hb-note-col li, .hb-plain-list li {
    margin-bottom: 0.4rem;
}

/* Protocol Onboarding List */
.hb-protocol-step {
    display: grid;
    grid-template-columns: 36px 1fr;
    gap: 0.75rem;
    padding: 0.75rem 0;
    border-bottom: 1px solid #EAE5D9;
    align-items: start;
}

.hb-protocol-step:last-child {
    border-bottom: none;
}

.hb-step-num {
    font-family: "JetBrains Mono", monospace;
    font-size: 0.8rem;
    font-weight: 700;
    color: var(--pine);
}

.hb-step-title {
    font-weight: 600;
    font-size: 0.9rem;
    color: var(--ink);
    margin: 0 0 0.15rem;
}

.hb-step-desc {
    font-size: 0.82rem;
    color: var(--ink-muted);
    margin: 0;
}

/* Telemetry Footer */
.hb-telemetry-foot {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem 1.35rem;
    font-family: "JetBrains Mono", monospace;
    font-size: 0.72rem;
    color: var(--ink-muted);
    padding-top: 0.65rem;
    border-top: 1px solid var(--rule);
}

/* Catalog Card */
.hb-cat-card {
    background: var(--surface);
    border: 1px solid var(--rule);
    border-radius: 4px;
    padding: 1rem 1.1rem;
    margin-bottom: 0.85rem;
}

@media (max-width: 900px) {
    .hb-spec-strip {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .hb-spec-cell:nth-child(2) {
        border-right: none;
    }
    .hb-spec-cell:nth-child(1), .hb-spec-cell:nth-child(2) {
        border-bottom: 1px solid var(--rule);
    }
    .hb-notes-grid {
        grid-template-columns: 1fr;
    }
    .hb-note-col:first-child {
        border-right: none;
        border-bottom: 1px solid var(--rule);
    }
}

@media (max-width: 560px) {
    .hb-spec-strip {
        grid-template-columns: 1fr;
    }
    .hb-spec-cell {
        border-right: none;
        border-bottom: 1px solid var(--rule);
    }
    .hb-spec-cell:last-child {
        border-bottom: none;
    }
}

@media (prefers-reduced-motion: reduce) {
    .hb-laser {
        animation: none !important;
    }
}
</style>
"""


def render_html(markup: str, target: Any = None) -> None:
    """Render compact zero-indent HTML safely inside Streamlit without triggering Markdown code blocks."""
    compact = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    (target or st).markdown(compact, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Initializing EfficientNetB0 ONNX runtime...")
def load_classifier(version: str = CLASSIFIER_CACHE_VERSION) -> TomatoLeafClassifier:
    _ = version
    importlib.reload(classifier_module)
    return classifier_module.TomatoLeafClassifier()


def severity_tag_class(severity: str) -> str:
    return {
        "normal": "hb-tag-normal",
        "sedang": "hb-tag-sedang",
        "tinggi": "hb-tag-tinggi",
        "kritis": "hb-tag-kritis",
    }.get(severity, "hb-tag-neutral")


def meter_color(severity: str) -> str:
    return {
        "normal": "#1B4332",
        "sedang": "#8A5A00",
        "tinggi": "#9A3412",
        "kritis": "#991B1B",
    }.get(severity, "#1B4332")


def image_to_data_uri(image: Image.Image) -> str:
    preview = ImageOps.exif_transpose(image).convert("RGB")
    preview.thumbnail((640, 640))
    buf = io.BytesIO()
    preview.save(buf, format="JPEG", quality=86)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def build_scan_plate_html(image: Image.Image, status_text: str, filename: str) -> str:
    uri = image_to_data_uri(image)
    return (
        f'<div class="hb-plate">'
        f'<div class="hb-plate-head">'
        f'<span>OPTICAL SCAN // {html.escape(filename)}</span>'
        f'<span style="color:#1B4332;font-weight:700;">ACTIVE</span>'
        f"</div>"
        f'<div class="hb-scan-stage">'
        f'<img src="{uri}" alt="Pemindaian optik spesimen daun" />'
        f'<div class="hb-scan-reticle"></div>'
        f'<div class="hb-reticle-mark hb-rm-tl"></div>'
        f'<div class="hb-reticle-mark hb-rm-tr"></div>'
        f'<div class="hb-reticle-mark hb-rm-bl"></div>'
        f'<div class="hb-reticle-mark hb-rm-br"></div>'
        f'<div class="hb-laser"></div>'
        f'<div class="hb-scan-readout">{html.escape(status_text)}</div>'
        f"</div>"
        f"</div>"
    )


def render_masthead(clf: TomatoLeafClassifier) -> None:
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
        <div class="hb-masthead">
          <div class="hb-meta-row mono">
            <span>SOLANUM LYCOPERSICUM // BOTANICAL PATHOLOGY INSTRUMENT</span>
            <span class="hb-live-tag"><span class="hb-live-dot"></span>{html.escape(arch)} &middot; ONNX CPU READY</span>
          </div>
          <div class="hb-title-row">
            <h1 class="hb-h1">TomatoLeaf <em>Diagnostics</em></h1>
            <p class="hb-lead">
              Sistem klasifikasi citra patologi daun tomat berbasis <strong>{html.escape(arch)}</strong> dengan
              validasi spesimen dua tahap untuk identifikasi 10 kondisi daun secara cepat dan presisi.
            </p>
          </div>
          <div class="hb-spec-strip">
            <div class="hb-spec-cell">
              <div class="hb-spec-k">Backbone Architecture</div>
              <div class="hb-spec-v">{html.escape(arch)}</div>
              <div class="hb-spec-s">ImageNet Transfer &middot; 224&times;224 RGB</div>
            </div>
            <div class="hb-spec-cell">
              <div class="hb-spec-k">Training Schedule</div>
              <div class="hb-spec-v">{epochs} Epochs</div>
              <div class="hb-spec-s">{total_imgs:,} Specimens &middot; 10 Classes</div>
            </div>
            <div class="hb-spec-cell">
              <div class="hb-spec-k">Peak Validation Acc</div>
              <div class="hb-spec-v">{val_acc_txt}</div>
              <div class="hb-spec-s">Epoch {best_epoch} &middot; Loss {val_loss_txt}</div>
            </div>
            <div class="hb-spec-cell">
              <div class="hb-spec-k">Hold-out Test Acc</div>
              <div class="hb-spec-v">{test_acc_txt}</div>
              <div class="hb-spec-s">Macro F1 {f1_txt} &middot; {splits.get("test", 100)} Unseen</div>
            </div>
          </div>
        </div>
        """
    )


def render_rejection_dossier(result: Dict[str, Any], source_label: str) -> None:
    val = result.get("validation", {})
    stage = result.get("rejection_stage") or val.get("rejection_stage") or "non_leaf_visual"
    reasons = val.get("reasons", ["Citra tidak memenuhi kriteria spesimen daun tomat."])
    m = val.get("metrics", {})
    im = result.get("image_info", {})

    if stage == "non_tomato_foliage":
        code_badge = "TIER-2 REJECTION // NON-TOMATO OR AMBIGUOUS FOLIAGE"
        heading = "Tidak Teridentifikasi Sebagai Daun Tomat"
        lead = (
            f"Spesimen <strong>{html.escape(source_label)}</strong> tampak seperti dedaunan alami, namun "
            f"model mencatat keyakinan rendah (<span class=\"mono\">{result.get('confidence', 0.0):.2f}%</span>) "
            "dengan probabilitas tersebar — menandakan foto ini kemungkinan <strong>daun tanaman jenis lain</strong> "
            "(bukan daun tomat) atau terlalu buram untuk didiagnosis secara akurat."
        )
    else:
        code_badge = "TIER-1 REJECTION // NON-LEAF OBJECT DETECTED"
        heading = "Bukan Citra Daun Tomat"
        lead = (
            f"Gambar <strong>{html.escape(source_label)}</strong> ditolak pada tahap validasi visual karena "
            "tidak menunjukkan karakteristik citra daun tomat alami. Diagnosis penyakit tidak ditampilkan untuk "
            "mencegah hasil palsu."
        )

    reasons_li = "".join(f"<li>{html.escape(r)}</li>" for r in reasons)
    extra_metric = ""
    if "peak_confidence_pct" in m:
        extra_metric = (
            f'<span>PEAK CONF: {m["peak_confidence_pct"]:.2f}%</span>'
            f'<span>ENTROPY: {m.get("entropy", 0.0):.3f}</span>'
        )
    else:
        extra_metric = (
            f'<span>FOLIAGE: {m.get("foliage_coverage_pct", 0.0)}%</span>'
            f'<span>BW PIXELS: {m.get("pure_bw_pct", 0.0)}%</span>'
            f'<span>NEON: {m.get("neon_graphic_pct", 0.0)}%</span>'
        )

    render_html(
        f"""
        <div class="hb-dossier-reject">
          <div class="hb-kicker" style="border-bottom-color:#E5C2C2;color:#991B1B;">
            <span>{code_badge}</span>
            <span>STATUS: REJECTED</span>
          </div>
          <span class="hb-tag hb-tag-kritis">Spesimen Ditolak</span>
          <h2 class="hb-diag-name" style="color:#7F1D1D;">{heading}</h2>
          <p class="hb-summary">{lead}</p>
          <div class="hb-notes-grid" style="border-color:#E5C2C2;">
            <div class="hb-note-col" style="border-right-color:#E5C2C2;">
              <h4 style="color:#991B1B;">Temuan Validasi</h4>
              <ul class="hb-plain-list">{reasons_li}</ul>
            </div>
            <div class="hb-note-col">
              <h4>Langkah Perbaikan (Recovery)</h4>
              <ul class="hb-plain-list">
                <li>Unggah foto <strong>1 helai daun tomat</strong> yang mengisi bingkai secara fokus dan terang.</li>
                <li>Model ini dilatih khusus untuk <em>Solanum lycopersicum</em> (bukan daun kelor, cabai, atau tanaman lain).</li>
                <li>Gunakan mode <strong>10 Sampel Uji</strong> di panel kiri untuk mencoba spesimen daun tomat terverifikasi.</li>
              </ul>
            </div>
          </div>
          <div class="hb-telemetry-foot">
            <span>FILE: {html.escape(source_label)}</span>
            <span>SIZE: {im.get("width", "-")}×{im.get("height", "-")} PX</span>
            {extra_metric}
          </div>
        </div>
        """
    )


def render_diagnosis_dossier(
    result: Dict[str, Any],
    source_label: str,
    ground_truth: Optional[str] = None,
) -> None:
    if not result.get("is_valid_leaf", True):
        render_rejection_dossier(result, source_label)
        return

    info = result["disease"]
    conf = float(result["confidence"])
    sev = info.get("severity", "sedang")
    tag_cls = severity_tag_class(sev)
    fill_color = meter_color(sev)

    gt_html = ""
    if ground_truth:
        gt_info = get_disease_info(ground_truth)
        is_match = result["predicted_class"] == ground_truth
        line_cls = "hb-gt-ok" if is_match else "hb-gt-no"
        verdict = "VERIFIED MATCH" if is_match else "MISMATCH"
        gt_html = (
            f'<div class="hb-gt-line {line_cls}">'
            f'{verdict} // GROUND TRUTH: {html.escape(gt_info["name_id"]).upper()} ({html.escape(ground_truth)})'
            f"</div>"
        )

    render_html(
        f"""
        <div class="hb-dossier hb-dossier-pine">
          <div class="hb-kicker">
            <span>DIAGNOSTIC REPORT // CLASSIFIED SPECIMEN</span>
            <span>INFERENCE {result["inference_ms"]:.1f} MS</span>
          </div>
          {gt_html}
          <div>
            <span class="hb-tag hb-tag-neutral">{html.escape(info["category"])}</span>
            <span class="hb-tag {tag_cls}">{html.escape(info["severity_label"])}</span>
          </div>
          <h2 class="hb-diag-name">{html.escape(info["name_id"])}</h2>
          <p class="hb-latin">{html.escape(info["scientific_name"])} &mdash; {html.escape(info["name_en"])}</p>
          <p class="hb-summary">{html.escape(info["summary"])}</p>
          <div class="hb-scale-box">
            <div class="hb-scale-top">
              <span class="hb-scale-lbl">Posterior Confidence Score</span>
              <span class="hb-scale-num">{conf:.2f}%</span>
            </div>
            <div class="hb-meter-track">
              <div class="hb-meter-fill" style="width:{min(max(conf, 1.0), 100.0):.2f}%;background:{fill_color};"></div>
            </div>
            <div class="hb-ticks">
              <span>0%</span><span>25%</span><span>50%</span><span>75%</span><span>100%</span>
            </div>
          </div>
        </div>
        """
    )

    show_all = st.toggle("Tampilkan seluruh 10 kelas probabilitas", value=False, key="toggle_all_probs")
    preds = result["predictions"] if show_all else result["predictions"][:5]

    rows_html: List[str] = []
    for idx, p in enumerate(preds):
        bar_cls = "hb-prob-bar-fg" if idx == 0 else "hb-prob-bar-fg-muted"
        lbl = f"<strong>{html.escape(p['name_id'])}</strong>" if idx == 0 else html.escape(p["name_id"])
        width_pct = max(float(p["probability"]), 0.6)
        rows_html.append(
            f'<div class="hb-prob-row">'
            f'<div class="hb-prob-head">'
            f'<span>{lbl} <span class="mono" style="color:#6F736B;font-size:0.74rem;margin-left:0.3rem;">{html.escape(p["class_id"])}</span></span>'
            f'<span class="mono" style="font-weight:600;">{p["probability"]:.2f}%</span>'
            f"</div>"
            f'<div class="hb-prob-bar-bg"><div class="{bar_cls}" style="width:{width_pct:.2f}%;"></div></div>'
            f"</div>"
        )

    render_html(
        f"""
        <div class="hb-prob-table">
          <div class="hb-section-kicker">Probability Distribution ({len(preds)} of {len(result["predictions"])} Classes)</div>
          {"".join(rows_html)}
        </div>
        """
    )

    symptoms_li = "".join(f"<li>{html.escape(s)}</li>" for s in info.get("symptoms", []))
    recs_li = "".join(f"<li>{html.escape(r)}</li>" for r in info.get("recommendations", []))
    im = result["image_info"]

    render_html(
        f"""
        <div class="hb-notes-grid">
          <div class="hb-note-col">
            <h4>Ciri &amp; Gejala Visual</h4>
            <ul>{symptoms_li}</ul>
          </div>
          <div class="hb-note-col">
            <h4>Protokol Penanganan Agronomi</h4>
            <ul>{recs_li}</ul>
          </div>
        </div>
        <div class="hb-telemetry-foot">
          <span>SOURCE: {html.escape(source_label)}</span>
          <span>ORIGINAL: {im["width"]}×{im["height"]} PX</span>
          <span>TENSOR: {html.escape(im["model_input"])}</span>
          <span>ENTROPY: {result.get("entropy", 0.0):.3f}</span>
          <span>ENGINE: {html.escape(result["engine"])}</span>
        </div>
        """
    )


def render_diagnostics_tab(clf: TomatoLeafClassifier) -> None:
    left, right = st.columns([0.95, 1.25], gap="large")

    selected_image: Optional[Image.Image] = None
    image_key: Optional[str] = None
    source_label = ""
    ground_truth: Optional[str] = None
    run_benchmark = False
    sample_files: List[Tuple[str, Any]] = []

    with left:
        mode = st.radio(
            "Sumber spesimen citra",
            ["Unggah Citra", "10 Sampel Uji", "Kamera"],
            horizontal=True,
            label_visibility="collapsed",
        )

        if mode == "Unggah Citra":
            uploaded = st.file_uploader(
                "Unggah foto daun tomat (JPG, PNG, WEBP, BMP)",
                type=["jpg", "jpeg", "png", "webp", "bmp"],
                help="Maksimal 15 MB. Setelah pratinjau spesimen tampil, klik Analisis Citra Daun.",
            )
            if uploaded is not None:
                raw_bytes = uploaded.getvalue()
                digest = hashlib.md5(raw_bytes).hexdigest()[:12]
                selected_image = Image.open(io.BytesIO(raw_bytes))
                source_label = uploaded.name
                image_key = f"upload:{uploaded.name}:{digest}"

        elif mode == "10 Sampel Uji":
            sample_files = [
                (cls, SAMPLES_DIR / f"{cls}.jpg")
                for cls in clf.class_names
                if (SAMPLES_DIR / f"{cls}.jpg").exists()
            ]
            if sample_files:
                labels_map = {
                    f"{get_disease_info(cls)['name_id']} — {cls}": (cls, path)
                    for cls, path in sample_files
                }
                chosen_label = st.selectbox(
                    "Pilih spesimen dari hold-out test set:",
                    list(labels_map.keys()),
                )
                cls_id, sample_path = labels_map[chosen_label]
                selected_image = Image.open(sample_path)
                source_label = sample_path.name
                ground_truth = cls_id
                image_key = f"sample:{cls_id}"
            else:
                st.info("Sampel uji belum tersedia.")

        else:
            cam_photo = st.camera_input("Ambil foto daun tomat melalui kamera")
            if cam_photo is not None:
                raw_bytes = cam_photo.getvalue()
                digest = hashlib.md5(raw_bytes).hexdigest()[:12]
                selected_image = Image.open(io.BytesIO(raw_bytes))
                source_label = "camera_capture.jpg"
                image_key = f"camera:{digest}"

        preview_slot = st.empty()
        if selected_image is not None:
            uri = image_to_data_uri(selected_image)
            render_html(
                f"""
                <div class="hb-plate">
                  <div class="hb-plate-head">
                    <span>SPECIMEN PLATE // {html.escape(source_label)}</span>
                    <span>{selected_image.width}×{selected_image.height} PX</span>
                  </div>
                  <img src="{uri}" alt="Pratinjau spesimen daun" style="width:100%;max-height:350px;object-fit:contain;display:block;background:#141714;" />
                </div>
                """,
                target=preview_slot,
            )
        else:
            render_html(
                """
                <div class="hb-plate" style="padding:2.4rem 1.4rem;text-align:center;">
                  <div class="hb-section-kicker" style="margin-bottom:0.4rem;">SPECIMEN STAGE // EMPTY</div>
                  <p style="margin:0;font-size:0.88rem;color:#575B54;">
                    Pilih foto daun tomat melalui unggahan file atau mode <strong>10 Sampel Uji</strong> untuk memulai pemeriksaan.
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

        if mode == "10 Sampel Uji" and sample_files:
            run_benchmark = st.button(
                "Benchmark 10 Sampel Unseen",
                type="secondary",
                width="stretch",
            )

        if run_benchmark and sample_files:
            rows = []
            matched = 0
            total_ms = 0.0
            bench_prog = st.progress(0, text="Menjalankan benchmark 10 spesimen...")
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
                    text=f"Memeriksa spesimen {idx}/{len(sample_files)}...",
                )
                time.sleep(0.06)
            bench_prog.empty()
            avg_ms = total_ms / max(1, len(sample_files))
            st.success(
                f"Benchmark Hold-out: {matched}/{len(sample_files)} Cocok "
                f"({matched / len(sample_files) * 100:.0f}%) — Rata-rata {avg_ms:.1f} ms/citra"
            )
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    with right:
        result_slot = st.empty()

        if analyze_clicked and selected_image is not None and image_key is not None:
            stages = [
                (25, "01/04 · VALIDASI BOTANIS & PRA-PEMROSESAN 224×224 RGB", 0.40),
                (58, "02/04 · EKSTRAKSI FITUR TEKSTUR (EFFICIENTNET-B0)", 0.46),
                (88, "03/04 · INFERENSI 10 KELAS & UJI ENTROPI (ONNX)", 0.42),
                (100, "04/04 · MENYUSUN DOSSIER PATOLOGI & PROTOKOL", 0.32),
            ]
            computed_result: Optional[Dict[str, Any]] = None

            with result_slot.container():
                render_html(
                    """
                    <div class="hb-dossier hb-dossier-pine">
                      <div class="hb-kicker">
                        <span>OPTICAL PIPELINE // RUNNING</span>
                        <span>EFFICIENTNET-B0</span>
                      </div>
                      <h2 class="hb-diag-name" style="font-size:1.5rem;">Memindai Spesimen Daun Tomat...</h2>
                      <p class="hb-summary" style="margin-bottom:0;">
                        Memeriksa validitas visual daun, mengekstrak fitur bercak, serta menghitung distribusi probabilitas dan entropi model.
                      </p>
                    </div>
                    """
                )
                progress_bar = st.progress(5, text="Inisialisasi pipeline pemeriksaan...")
                stage_log = st.empty()
                completed_lines: List[str] = []

                for pct, label, delay in stages:
                    render_html(
                        build_scan_plate_html(selected_image, label, source_label),
                        target=preview_slot,
                    )
                    progress_bar.progress(pct, text=label)
                    completed_lines.append(f"`{pct:3d}%` {label}")
                    stage_log.markdown("  \n".join(completed_lines))

                    if pct == 25:
                        computed_result = clf.predict_pil(selected_image, enforce_leaf_gate=True)
                        if computed_result.get("rejection_stage") == "non_leaf_visual":
                            time.sleep(0.42)
                            progress_bar.progress(100, text="Validasi Tier-1 selesai: objek non-daun terdeteksi.")
                            break
                    elif pct == 88 and computed_result is not None and not computed_result["is_valid_leaf"]:
                        time.sleep(0.35)
                        progress_bar.progress(100, text="Validasi Tier-2 selesai: tidak cocok dengan daun tomat.")
                        break
                    time.sleep(delay)

            if computed_result is None:
                computed_result = clf.predict_pil(selected_image, enforce_leaf_gate=True)

            uri = image_to_data_uri(selected_image)
            render_html(
                f"""
                <div class="hb-plate">
                  <div class="hb-plate-head">
                    <span>SPECIMEN PLATE // {html.escape(source_label)}</span>
                    <span>{selected_image.width}×{selected_image.height} PX</span>
                  </div>
                  <img src="{uri}" alt="Pratinjau spesimen daun" style="width:100%;max-height:350px;object-fit:contain;display:block;background:#141714;" />
                </div>
                """,
                target=preview_slot,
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
            render_diagnosis_dossier(
                st.session_state["analyzed_result"],
                source_label=st.session_state.get("analyzed_source", source_label),
                ground_truth=st.session_state.get("analyzed_gt"),
            )
        elif selected_image is not None:
            render_html(
                f"""
                <div class="hb-dossier">
                  <div class="hb-kicker">
                    <span>SPECIMEN LOADED // AWAITING COMMAND</span>
                    <span>READY</span>
                  </div>
                  <h2 class="hb-diag-name" style="font-size:1.6rem;">Spesimen Siap Diperiksa</h2>
                  <p class="hb-summary">
                    Berkas <strong>{html.escape(source_label)}</strong> telah dimuat ke panggung spesimen.
                    Klik tombol <strong>ANALISIS CITRA DAUN</strong> di panel kiri untuk menjalankan validasi dua tahap dan diagnosis patologi.
                  </p>
                  <div class="hb-protocol-step">
                    <span class="hb-step-num">01</span>
                    <div>
                      <p class="hb-step-title">Validasi Visual &amp; Botanis (Tier-1)</p>
                      <p class="hb-step-desc">Menyaring tangkapan layar, grafis digital, meme, teks, dan citra non-dedaunan.</p>
                    </div>
                  </div>
                  <div class="hb-protocol-step">
                    <span class="hb-step-num">02</span>
                    <div>
                      <p class="hb-step-title">Inferensi EfficientNetB0 &amp; Uji Entropi (Tier-2)</p>
                      <p class="hb-step-desc">Mengklasifikasikan 10 kondisi daun tomat serta menolak daun spesies lain dengan keyakinan rendah.</p>
                    </div>
                  </div>
                </div>
                """,
                target=result_slot,
            )
        else:
            render_html(
                """
                <div class="hb-dossier">
                  <div class="hb-kicker">
                    <span>DIAGNOSTIC PROTOCOL // SOLANUM LYCOPERSICUM</span>
                    <span>10 CLASSES</span>
                  </div>
                  <h2 class="hb-diag-name" style="font-size:1.65rem;">Alur Pemeriksaan Patologi Daun</h2>
                  <p class="hb-summary">
                    Pilih citra daun tomat di panel kiri untuk memulai pemindaian berbasis transfer learning <strong>EfficientNetB0</strong>.
                  </p>
                  <div class="hb-protocol-step">
                    <span class="hb-step-num">01</span>
                    <div>
                      <p class="hb-step-title">Muat Spesimen Daun Tomat</p>
                      <p class="hb-step-desc">Unggah foto 1 helai daun tomat berlatar jelas, gunakan kamera, atau pilih dari 10 sampel hold-out test.</p>
                    </div>
                  </div>
                  <div class="hb-protocol-step">
                    <span class="hb-step-num">02</span>
                    <div>
                      <p class="hb-step-title">Validasi Spesimen Dua Tahap</p>
                      <p class="hb-step-desc">Otomatis menolak objek non-daun maupun daun tanaman lain di luar domain daun tomat.</p>
                    </div>
                  </div>
                  <div class="hb-protocol-step">
                    <span class="hb-step-num">03</span>
                    <div>
                      <p class="hb-step-title">Laporan Diagnosis &amp; Protokol Agronomi</p>
                      <p class="hb-step-desc">Menampilkan nama penyakit, patogen ilmiah, spektrum probabilitas 10 kelas, gejala visual, dan langkah penanganan.</p>
                    </div>
                  </div>
                </div>
                """,
                target=result_slot,
            )


def render_evaluation_tab(clf: TomatoLeafClassifier) -> None:
    metrics = clf.metrics

    render_html('<div class="hb-section-kicker" style="margin-bottom:0.8rem;">TRAINING TELEMETRY &amp; EVALUATION PLOTS</div>')
    plot_specs: List[Tuple[str, str, str]] = [
        (
            "training_curves_100epochs.png",
            "01 // Kurva Akurasi & Loss (100 Epoch)",
            "Konvergensi akurasi dan loss data latih vs validasi selama 100 epoch penuh.",
        ),
        (
            "confusion_matrix_test.png",
            "02 // Confusion Matrix (100 Hold-out Test)",
            "Matriks perbandingan label aktual vs prediksi model terbaik pada data unseen.",
        ),
        (
            "sample_test_predictions.png",
            "03 // Sampel Prediksi Data Test",
            "Visualisasi prediksi EfficientNetB0 pada 10 kelas daun tomat hold-out.",
        ),
        (
            "dataset_distribution.png",
            "04 // Distribusi Dataset (1.001 Citra)",
            "Keseimbangan jumlah spesimen pada split Train (701), Valid (200), dan Test (100).",
        ),
    ]

    available = [(PLOTS_DIR / fn, title, cap) for fn, title, cap in plot_specs if (PLOTS_DIR / fn).exists()]
    if available:
        for i in range(0, len(available), 2):
            cols = st.columns(2, gap="medium")
            for col, (path, title, cap) in zip(cols, available[i : i + 2]):
                with col:
                    render_html(f'<div class="hb-section-kicker" style="margin-bottom:0.4rem;">{html.escape(title)}</div>')
                    st.image(str(path), caption=cap, width="stretch")
    else:
        st.info("Grafik evaluasi tidak ditemukan di folder model/plots/.")

    st.divider()
    render_html('<div class="hb-section-kicker" style="margin-bottom:0.65rem;">PER-CLASS CLASSIFICATION REPORT (TEST SET · N = 100)</div>')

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


def render_catalog_tab(clf: TomatoLeafClassifier) -> None:
    render_html('<div class="hb-section-kicker" style="margin-bottom:0.5rem;">HERBARIUM REFERENCE INDEX // 10 TARGET CLASSES</div>')
    selected_cat = st.radio(
        "Filter kategori patogen:",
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
                thumb_html = ""
                if sample_path.exists():
                    with Image.open(sample_path) as sim:
                        thumb_html = (
                            f'<img src="{image_to_data_uri(sim)}" alt="{html.escape(item["name_id"])}" '
                            'style="width:88px;height:88px;object-fit:cover;border:1px solid #D6D0C4;flex-shrink:0;" />'
                        )
                tag_cls = severity_tag_class(item["severity"])
                render_html(
                    f"""
                    <div class="hb-cat-card">
                      <div style="display:flex;gap:0.95rem;align-items:flex-start;">
                        {thumb_html}
                        <div style="min-width:0;">
                          <div style="margin-bottom:0.35rem;">
                            <span class="hb-tag hb-tag-neutral">{html.escape(item["category"])}</span>
                            <span class="hb-tag {tag_cls}">{html.escape(item["severity_label"])}</span>
                          </div>
                          <h3 class="serif" style="margin:0;font-size:1.2rem;line-height:1.2;">{html.escape(item["name_id"])}</h3>
                          <p class="hb-latin" style="font-size:0.84rem;margin:0.15rem 0 0.45rem;">
                            {html.escape(item["scientific_name"])} &middot; <span class="mono" style="font-style:normal;font-size:0.73rem;">{html.escape(item["id"])}</span>
                          </p>
                          <p style="margin:0;font-size:0.84rem;line-height:1.5;color:#2A2E2A;">{html.escape(item["summary"])}</p>
                        </div>
                      </div>
                    </div>
                    """
                )
                with st.expander(f"Gejala & Penanganan — {item['name_id']}"):
                    st.markdown("**Ciri & Gejala Visual:**")
                    for s in item["symptoms"]:
                        st.markdown(f"- {s}")
                    st.markdown("**Protokol Penanganan:**")
                    for r in item["recommendations"]:
                        st.markdown(f"- {r}")


def main() -> None:
    render_html(CUSTOM_CSS)
    clf = load_classifier(CLASSIFIER_CACHE_VERSION)
    render_masthead(clf)

    tab_diag, tab_eval, tab_cat = st.tabs(
        ["01 // Diagnostics", "02 // Model Evaluation", "03 // Herbarium Index"]
    )
    with tab_diag:
        render_diagnostics_tab(clf)
    with tab_eval:
        render_evaluation_tab(clf)
    with tab_cat:
        render_catalog_tab(clf)


if __name__ == "__main__":
    main()
