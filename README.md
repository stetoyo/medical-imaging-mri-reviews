# Medical Imaging & MRI Physics Reviews

Technical literature reviews and extracted study data in **Magnetic Resonance Imaging (MRI) Physics** and **Deep Learning for Portable Low-Field Neuroimaging**, written during M.Sc. coursework at **TU Delft** and Erasmus+ studies at **Lodz University of Technology**.

---

## Part 1 — Deep Learning in Portable Low-Field Brain MRI (`0.047T–0.23T`)

> **Course:** Fundamentals of Biomedical Engineering (`BM41141`), M.Sc. Biomedical Engineering — **TU Delft** (October 2026)  
> **Authors (Group 21):** Marco Bravetti, Benedikt Burger, Hanlin Lyu, **Alessandro Zambon**  
> **Full Manuscript:** [`Deep_Learning_Portable_Low_Field_Brain_MRI_Systematic_Review.pdf`](./papers/Deep_Learning_Portable_Low_Field_Brain_MRI_Systematic_Review.pdf)

### Background
Portable bedside low- and ultra-low-field MRI scanners (**0.047T–0.064T**, such as Hyperfine Swoop and Halbach permanent-magnet systems) remove the need for cryogenic liquid helium and shielded RF rooms, making neuroimaging feasible in ICUs, neonatal wards, and low-resource clinics. Because nuclear spin polarization scales linearly with $B_0$ under Curie's law, however, these scanners face lower **SNR**, thicker anisotropic slices, and reduced soft-tissue contrast compared to 1.5T/3T systems. This **PRISMA 2020 systematic review** examines how deep learning methods perform on **real in-vivo human portable LF-MRI scans**, excluding simulated-only or phantom-only studies.

### PRISMA 2020 Study Selection (`PubMed`, Jan 2021 – Oct 2026)

```mermaid
flowchart TD
    A["PubMed Query Identified<br/>(n = 21 records)"] --> B["Title & Abstract Screening<br/>(n = 21 screened, 0 excluded)"]
    B --> C["Full-Text Retrieval Sought<br/>(n = 21 sought, 4 unavailable)"]
    C --> D["Eligibility Assessment<br/>(n = 17 full texts)"]
    D --> E["Excluded (n = 7):<br/>- No ML/DL algorithm (3)<br/>- No real LF-MRI data (2)<br/>- Non-human subjects (1)<br/>- Non-portable / non-LF (1)"]
    D --> F["Included Primary Studies<br/>(n = 10 in qualitative synthesis)"]
```

### Included Primary Studies ([`low_field_mri_included_studies.csv`](./data/low_field_mri_included_studies.csv))

| Study | Field Strength | DL Architecture & Task | Key Quantitative Findings | Primary Limitations |
|---|---|---|---|---|
| **Man et al. (2023)** | `0.055 T` | DL reconstruction for accelerated 3D brain MRI | T1w ~2.5 min, T2w ~3.2 min acquisitions with reduced noise | Limited clinical validation |
| **van Straten et al. (2026)** | `0.047 T` | `ULF-ZS-SSL` (time-conditioned zero-shot self-supervised) | Outperformed zero-filling & TV; transfer-learning variant 3x faster (~3 min) | Single-coil 47 mT system focus |
| **Iglesias et al. (2023)** | `0.064 T` | `LF-SynthSR` (CNN 1-mm isotropic super-resolution) | High-field correlations: hippocampus `r=0.85`, thalamus `r=0.84`, cerebrum `r=0.92` | Only 11/24 paired scans met principal criteria |
| **Islam et al. (2023)** | `0.064 T` | `LoHiResGAN` (paired 64 mT → 3T translation) | Improved SSIM/PSNR and morphometric consistency across 33 brain regions | Requires paired LF/HF training data |
| **Lucas et al. (2025)** | `0.064 T` | `LowGAN` (multi-sequence 3T synthesis in MS) | T1 SSIM `0.82 -> 0.87`, FLAIR SSIM `0.85 -> 0.88`; MS lesion Dice `0.28 -> 0.32` | Lesion segmentation Dice remained low |
| **Islam et al. (2026)** | `0.064 T` | `SynPoC` (adversarial diffusion HF-like synthesis) | Evaluated across `n=180` multi-site scans; improved anatomical clarity | Potential hallucinations near low-SNR boundaries |
| **Gopinath et al. (2026)** | `0.064 T` | `Recon-any` (3D U-Net direct cortical surface mapping) | Surface area `r=0.96`, GM volume `r=0.93`, parcellation Dice `0.98`, thickness `r=0.70` | Cortical thickness degraded on anisotropic scans |
| **Bergsland et al. (2026)** | `0.064 T` | `WMH-SynthSeg` (bedside MS volumetry) | Group effects in whole-brain, cortical GM, thalamus (`partial eta^2 = 0.234–0.266`) | Neck/shoulder spasms truncated some scans |
| **Sorby-Adams et al. (2024)** | `0.064 T` | `LF-SynthSR v2` + `SynthSeg` (Alzheimer's morphometry) | Hippocampal `r > 0.83`, Dice `> 0.80` (`v2 r=0.89` vs `v1 r=0.70`) | Sensitive to slice thickness (>3 mm anisotropic) |
| **Sorby-Adams et al. (2026)** | `0.064 T` | `WMH-SynthSeg` (HIV subcortical volumetry) | Lower caudate, putamen & WM volumes in `n=30` HIV cohort (`p < 0.05`) | Small observational cross-sectional cohort |

### Key Takeaways
- **Image Similarity vs. Diagnostic Fidelity:** GAN and diffusion models raise SSIM and PSNR, yet downstream lesion segmentation (`Dice = 0.32` in MS) and cortical thickness (`r = 0.70`) are still limited by low-SNR partial-volume effects.
- **Hallucination & Domain Shift:** Image-to-image synthesis can introduce plausible artifacts near low-SNR pathology (`SynPoC`). Clinical reliability depends on uncertainty estimation and physics-informed or zero-shot reconstruction (`ULF-ZS-SSL`).

---

## Part 2 — Echo Planar Imaging (`EPI`) in Fast MRI

> **Author:** Alessandro Zambon | **Full Paper:** [`Echo_Planar_Imaging_Fast_MRI_Review.pdf`](./papers/Echo_Planar_Imaging_Fast_MRI_Review.pdf)

Technical overview of **Single-Shot Echo Planar Imaging (`SS-EPI`)**, covering k-space traversal, clinical sequences, and hardware constraints:

- **Serpentine Single-Shot k-Space Trajectory:** Samples the full 2D k-space plane after a single RF excitation by oscillating the frequency-encoding gradient while blipping the phase-encoding gradient, cutting acquisition time to tens of milliseconds.
- **Bandwidth Asymmetry:** High frequency-encode bandwidth (`>100 kHz`) paired with low effective phase-encode bandwidth (`<50 Hz/pixel`) makes `EPI` sensitive to $B_0$ off-resonance along the phase-encode direction.
- **Contrast Variants:**
  - **Gradient-Echo EPI (`GE-EPI`, $T_2^*$ weighted):** Used in **BOLD fMRI** (1–3 s whole-brain sampling) and **DSC Perfusion** (CBV/CBF mapping in stroke and gliomas).
  - **Spin-Echo EPI (`SE-EPI`, $180^\circ$ refocusing, $T_2$ weighted):** Reduces skull-base susceptibility distortion for **Diffusion-Weighted Imaging (`DWI`)** in acute stroke and **DTI tractography**.
- **Artifacts & Mitigations:** Geometric distortion near air-tissue interfaces, Nyquist $N/2$ ghosting from odd/even echo timing offsets, >100 dB gradient Lorentz noise, Peripheral Nerve Stimulation (`PNS`), and **Simultaneous Multi-Slice (`SMS`)** multiband acceleration.

---

## Repository Structure

```text
medical-imaging-mri-reviews/
├── README.md
├── LICENSE
├── .gitignore
├── data/
│   └── low_field_mri_included_studies.csv
└── papers/
    ├── Deep_Learning_Portable_Low_Field_Brain_MRI_Systematic_Review.pdf
    └── Echo_Planar_Imaging_Fast_MRI_Review.pdf
```
