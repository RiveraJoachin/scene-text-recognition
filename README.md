# Scene Text Recognition: EasyOCR vs. Tesseract Benchmark

An end-to-end pipeline that extracts and recognizes text from natural scene images, built to benchmark two OCR engines — **EasyOCR** and **Tesseract** — against the [ICDAR 2013](https://rrc.cvc.uab.es/?ch=2) dataset under different image preprocessing strategies.

> **CS 4371 — Computer Vision** · Texas State University

---

## Key finding

My initial hypothesis was that heavier image preprocessing — contrast enhancement, denoising, sharpening — would improve OCR accuracy. **The results contradicted that**, and getting to the real answer required first fixing how accuracy was measured.

**Auditing the metric.** An early version of the scoring function produced accuracy values *above 100%* on some images. The cause: it counted every extracted word that appeared anywhere in the ground truth, duplicates included, with no penalty for spurious output — so an engine that flooded the page with noise was rewarded for it. I replaced it with a **word-level F1 score** (balancing recall against precision), which bounds the score at 100% and correctly penalizes over-generation. This single change flipped the conclusion: the "best" preprocessing was no longer the one that produced the most noise.

**Findings (full 233-image test set):**

1. **EasyOCR outperformed Tesseract by roughly 4x** (~64% vs ~16%) — expected, since EasyOCR is purpose-built for natural scene text while Tesseract is optimized for clean document scans.
2. **EasyOCR is robust to preprocessing** — accuracy stayed flat (~62–64%) and actually *declined* under the heavy pipeline. Both engines already preprocess internally, so adding more fights the tool rather than helping it.
3. **Heavy preprocessing was the worst setting for Tesseract**, where it ballooned to ~181 detections and ~223 "words" per image — almost all noise — while accuracy fell to its lowest.

The three-scenario design, including a no-preprocessing baseline as a control, is what made it possible to isolate these effects.

---

## Dataset

- **ICDAR 2013** Robust Reading Competition test set (~230 natural scene images containing text)
- Downloaded automatically at runtime via `kagglehub`
- Ground-truth transcriptions are defined in-notebook and used for accuracy scoring

## Methodology

The notebook evaluates both engines across three preprocessing scenarios:

| Scenario | Pipeline |
|---|---|
| **1. No Preprocessing** (baseline / control) | Raw image passed directly to the engine |
| **2. Basic** | Grayscale + resize |
| **3. Advanced** | Grayscale + resize + CLAHE contrast + denoising + sharpening |

Accuracy is measured as a **word-level F1 score** between the extracted text and the ground truth — rewarding correctly recovered words (recall) while penalizing spurious output (precision). Results are reported per image and as aggregate summary statistics, with a side-by-side qualitative view of what each engine actually extracted.

## Results

Word-level F1 across preprocessing scenarios, full 233-image test set:

| Engine | No Preprocessing | Basic (resize + grayscale) | Advanced (full pipeline) |
|---|---|---|---|
| **EasyOCR** | **64.0%** | 63.7% | 61.2% |
| **Tesseract** | 16.3% | 17.2% | 13.6% |

EasyOCR outperformed Tesseract by roughly 4x in every scenario and stayed stable regardless of preprocessing. Heavy preprocessing was counterproductive for both — and especially destabilizing for Tesseract, which averaged ~181 detections and ~223 "words" per image under the advanced pipeline (versus ~47 and ~58 with none), almost all of it noise.

## Code design

The notebook is organized into single-responsibility classes rather than a flat script:

- `DatasetManager` — downloads and indexes the ICDAR dataset
- `GroundTruthLoader` — loads ground-truth text and computes accuracy
- `UnifiedPreprocessor` — implements the basic and advanced preprocessing pipelines
- `EasyOCRProcessor` / `TesseractProcessor` — wrap each engine behind a shared interface
- `Comparator` — computes and tabulates comparison metrics
- `TextDisplayer` — renders qualitative side-by-side output
- `Runner` — orchestrates all three scenarios end to end

## Running it

### Google Colab (recommended)
1. Open `scene_text_recognition.ipynb` in Colab.
2. Uncomment and run the install cell at the top.
3. Run all cells top to bottom — the dataset downloads automatically.

### Locally
```bash
# Tesseract is a system dependency (not a pip package)
# macOS:    brew install tesseract
# Ubuntu:   sudo apt-get install tesseract-ocr

pip install -r requirements.txt
jupyter notebook scene_text_recognition.ipynb
```

## Limitations & future work

- **Accuracy metric:** word-level F1 is order-insensitive — it checks which words were recovered, not their sequence. A natural next step would be **Character Error Rate (CER) / Word Error Rate (WER)**, the industry standard for OCR, which would also capture partial-word and ordering errors.
- **Tesseract configuration:** Tesseract was run with a single page-segmentation mode (`--psm 6`). Its poor scene-text performance is partly inherent (it targets clean document scans), but tuning PSM per image could narrow the gap somewhat.

## Tech stack

Python · OpenCV · EasyOCR · Tesseract (pytesseract) · NumPy · Pillow · kagglehub

## Authors

Johana Rivera Joachin
