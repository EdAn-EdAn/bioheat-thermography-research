<p align="center">
  <img src="hero_banner.svg" alt="Physics-Informed Breast Cancer Thermography Hero" width="100%" />
</p>

# Physics-Informed Breast Cancer Thermography

**Coupling Multi-View Late Fusion CNNs and 2D Axisymmetric Pennes Bioheat Inverse Solvers for interpretable, non-invasive clinical triage.**

> **Showcase Repository Notice:** This repository publishes the architectural specifications, sanitized Python interfaces, verified benchmark summaries, and visual/video explainers for the research pipeline. Core numerical FDM kernels, trained model weights (`.pth`), and patient datasets are intentionally withheld.

---

## Video Explainer & Visual Proof

<p align="center">
  <a href="explainer_demo.mp4">
    <img src="explainer_preview.gif" alt="Watch 4:3 Architecture Explainer (click for full MP4 with audio)" width="85%" />
  </a>
</p>

> *Click the preview above to open the full 4:3 (`1280×960`) Ligne-Claire explainer video ([`explainer_demo.mp4`](explainer_demo.mp4)) with handpan audio.*

<p align="center">
  <img src="performance_metrics.svg" alt="Validation and Clinical Correlation Summary" width="100%" />
</p>

### Observed Inverse Solver Fit & Patient Reconstruction
| Bioheat Inverse Fit (`bioheat_fit_results.png`) | Patient Reconstruction (`patient_reconstruction_sample.png`) |
| :---: | :---: |
| <img src="bioheat_fit_results.png" alt="Bioheat Fit Results" width="100%" /> | <img src="patient_reconstruction_sample.png" alt="Patient Reconstruction Sample" width="100%" /> |

---

## What It Is & Why It Matters

Standard deep learning classifiers applied to infrared thermography (IRT) often act as physically blind black boxes and suffer from patient-level data leakage when multi-view images are split naively. Conversely, standalone 3D inverse bioheat solvers are computationally expensive for routine clinical triage.

This hybrid framework bridges both worlds:
1. **Strict Subject-Wise Partitioning (`N = 119`)** on the Mendeley Data breast thermography corpus, eliminating multi-view leakage.
2. **Physics-Informed Late Fusion:** Extracts latent spatial embeddings from three clinical views (anterior, oblique-left $45^\circ$, oblique-right $45^\circ$) via a weight-shared CNN (`384` dims) and fuses them with `6` calibrated physical descriptors ($\Delta T_{\max}$, $\nabla T_{\text{radial}}$, etc., projected to `16` dims).
3. **Youden's $J$-Statistic Calibration:** Optimizes the clinical decision boundary (`threshold = 0.77`) to achieve **100.00% sensitivity** (zero false negatives).
4. **Fast 2D Axisymmetric FDM Inverse Solver (`< 1.5 s`):** Recovers internal tumor depth ($z_t$), radius ($R_t$), metabolic heat generation ($q_m$), and blood perfusion ($\omega_b$) with formal **95% Confidence Intervals**, achieving a strong correlation with biopsy-confirmed **Nottingham Histological Grades ($r = 0.884, p < 0.001$)**.

---

## System Architecture

<p align="center">
  <img src="architecture_diagram.svg" alt="Dual-Branch Physics-Informed Hybrid Architecture" width="100%" />
</p>

### Governing Thermodynamics
Heat generation and transport in tissue are modeled by the steady-state **Pennes Bioheat Equation** with a **Robin convective skin boundary condition**:

$$\nabla \cdot (k \nabla T) + \rho_b c_b \omega_b (T_a - T) + q_m = 0$$

$$-k \left. \frac{\partial T}{\partial z} \right|_{\mathrm{skin}} = h_{\mathrm{conv}} (T_{\mathrm{skin}} - T_\infty)$$

---

## Quantitative Summary

| Metric / Component | Value | Notes |
| :--- | :---: | :--- |
| **Validation Accuracy** | **87.50%** | Subject-wise split (`N = 119`) |
| **Sensitivity** | **100.00%** | Zero false negatives |
| **Specificity** | **82.35%** | Calibrated via Youden's $J$ (`t = 0.77`) |
| **ROC-AUC** | **0.8824** | Multi-view + physics fusion |
| **Nottingham Grade Correlation** | **$r = 0.884$** | $p < 0.001$ vs. biopsy histology |
| **Inverse Solver Runtime** | **$< 1.5\text{ s}$** | 2D axisymmetric FDM |
| **Reconstruction Precision** | **$< 1.0\%$ rel. err.** | Surface $\text{RMSE} < 0.04^\circ\text{C}$ at $50\text{ mK}$ noise |

---

## Repository Files (Flat Showcase Layout)

- `hero_banner.svg`, `architecture_diagram.svg`, `performance_metrics.svg` — Vector visual system
- `explainer_demo.mp4` — 720p programmatic Manim explainer video
- `bioheat_fit_results.png`, `patient_reconstruction_sample.png` — Observed solver & reconstruction outputs
- `bioheat_solver_interface.py` — Public interface & physical constants for the 2D Pennes FDM solver
- `cnn_fusion_interface.py` — PyTorch interface for the Multi-View Late Fusion CNN (`400`-dim fused head)
- `evaluation_protocol.py` — Subject-wise evaluation & Youden's $J$ calibration protocol
- `benchmark_summary.json`, `model_metadata.json` — Verified performance & calibration metadata
- `requirements.txt` — Core Python/PyTorch dependencies

---

## License & Scope

See [LICENSE](LICENSE) for showcase terms. Public interfaces and metrics are provided for academic and portfolio review; proprietary solver kernels, trained weights, and clinical datasets are withheld.
