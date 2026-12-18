# Low-Light Object Detection with YOLO11

Evaluation of inexpensive low-light image preprocessing methods for **YOLO11n object detection on the ExDark dataset**.

This project compares three classical image-enhancement techniques:

- **Gamma Correction**
- **Histogram Equalization**
- **CLAHE (Contrast Limited Adaptive Histogram Equalization)**

The goal is to measure whether preprocessing improves detection accuracy enough to justify its additional computational cost. The detector is kept fixed across all experiments so that image preprocessing remains the primary experimental variable.

## Key Results

| Condition | Precision | Recall | F1 | mAP@0.50 | mAP@0.50:0.95 |
|---|---:|---:|---:|---:|---:|
| Original | 0.6760 | 0.5298 | 0.5941 | 0.5873 | 0.3085 |
| Gamma | 0.6721 | 0.5302 | 0.5928 | 0.5868 | 0.3090 |
| Histogram Equalization | 0.6428 | 0.4616 | 0.5373 | 0.5095 | 0.2671 |
| CLAHE | 0.6741 | 0.5350 | 0.5966 | 0.5929 | **0.3134** |

Main findings:

- **CLAHE** produced the best overall result, improving mAP@0.50:0.95 by approximately **1.59% relative to the original baseline**.
- **Gamma Correction** produced almost no meaningful change in detection accuracy.
- **Histogram Equalization** reduced mAP@0.50:0.95 by approximately **13.42%**.
- CLAHE required approximately **1.75 ms/image** of preprocessing time.

## Dataset

This project uses the **Exclusively Dark (ExDark) Image Dataset**, introduced by Yuen Peng Loh and Chee Seng Chan.

ExDark contains:

- **7,363 low-light images**
- **12 object classes**
- **10 low-light conditions**
- Object-level bounding-box annotations

### Official ExDark Sources

Official GitHub repository:

https://github.com/cs-chan/Exclusively-Dark-Image-Dataset

Universiti Malaya Research Data Repository:

https://researchdata.um.edu.my/dataset.xhtml?persistentId=doi:10.22452/RD/JUSQEK

Please review the dataset's terms and rights information before redistributing any ExDark images. The dataset itself should generally **not be committed to this repository**.

### Expected Dataset Layout

After downloading the dataset, place the images and annotations under:

```text
data/
└── raw/
    ├── ExDark/
    │   ├── Bicycle/
    │   ├── Boat/
    │   ├── Bottle/
    │   ├── Bus/
    │   ├── Car/
    │   ├── Cat/
    │   ├── Chair/
    │   ├── Cup/
    │   ├── Dog/
    │   ├── Motorbike/
    │   ├── People/
    │   └── Table/
    └── Groundtruth/
        ├── Bicycle/
        ├── Boat/
        ├── Bottle/
        ├── Bus/
        ├── Car/
        ├── Cat/
        ├── Chair/
        ├── Cup/
        ├── Dog/
        ├── Motorbike/
        ├── People/
        └── Table/
```

The annotation-conversion script converts the original ExDark bounding-box annotations into YOLO-format labels.

## Model

The detector used in this project is:

- **Ultralytics YOLO11n**
- COCO-pretrained weights
- No retraining or fine-tuning
- Input image size: **640**
- Evaluation device used in the reported experiments: **Apple M1 Pro CPU**

The same model weights and evaluation settings are used for all preprocessing conditions.

## Preprocessing Methods

### Gamma Correction

Gamma Correction applies a nonlinear intensity transformation to brighten low-light images.

Project setting:

```text
gamma = 1.5
```

The implementation uses an OpenCV lookup table for efficient processing.

### Histogram Equalization

Histogram Equalization redistributes intensity values to increase global image contrast.

In this project:

1. The image is converted from BGR to YCrCb.
2. Histogram Equalization is applied only to the **Y luminance channel**.
3. The channels are recombined and converted back to BGR.

### CLAHE

CLAHE performs local histogram equalization while limiting excessive contrast amplification.

Project settings:

```text
clipLimit = 2.0
tileGridSize = (8, 8)
```

CLAHE is applied only to the **Y luminance channel** in YCrCb color space.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/omaranwarr/low-light-object-detection-yolo11.git
cd low-light-object-detection-yolo11
```

Replace `omaranwarr` with your GitHub username.

### 2. Create a virtual environment

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install ultralytics opencv-python numpy pandas matplotlib pillow
```

Optional: save the environment after installation:

```bash
pip freeze > requirements.txt
```

Then future installations can use:

```bash
pip install -r requirements.txt
```

## Project Structure

```text
low-light-object-detection-yolo11/
├── data/
│   ├── raw/
│   │   ├── ExDark/
│   │   └── Groundtruth/
│   ├── yolo/
│   │   ├── original/
│   │   ├── gamma/
│   │   ├── histogram/
│   │   ├── clahe/
│   │   └── reencoded/
│   ├── exdark_coco.yaml
│   ├── exdark_gamma.yaml
│   ├── exdark_histogram.yaml
│   ├── exdark_clahe.yaml
│   └── exdark_reencoded.yaml
├── scripts/
│   ├── convert_exdark_labels.py
│   ├── verify_yolo_labels.py
│   ├── evaluate_baseline.py
│   ├── generate_enhanced_datasets.py
│   ├── evaluate_enhancements.py
│   ├── generate_reencoded_control.py
│   └── analyze_results.py
├── results/
├── figures/
├── yolo11n.pt
└── README.md
```

## Running the Experiment

Run the commands from the root of the repository with the virtual environment activated.

### 1. Convert ExDark annotations to YOLO format

```bash
python scripts/convert_exdark_labels.py
```

This converts ExDark bounding boxes into normalized YOLO labels.

### 2. Verify the converted labels

```bash
python scripts/verify_yolo_labels.py
```

Use the generated visualizations to verify that bounding boxes align correctly with objects.

### 3. Evaluate the original images

```bash
python scripts/evaluate_baseline.py
```

This establishes the YOLO11n baseline on the unprocessed ExDark images.

### 4. Generate enhanced datasets

```bash
python scripts/generate_enhanced_datasets.py
```

This creates the Gamma, Histogram Equalization, and CLAHE versions of ExDark and records preprocessing time.

### 5. Evaluate the enhanced datasets

```bash
python scripts/evaluate_enhancements.py
```

YOLO11n is evaluated independently on each enhanced image set using the same detector configuration.

### 6. Run the JPEG re-encoding control

```bash
python scripts/generate_reencoded_control.py
```

The control reads and re-saves the original images using the same image-writing pipeline without applying enhancement. This verifies that the observed accuracy changes are not simply caused by JPEG re-encoding.

### 7. Analyze the results

```bash
python scripts/analyze_results.py
```

This generates the combined results used for comparison.

## Evaluation Metrics

The project reports:

- **Precision**
- **Recall**
- **F1 score**
- **mAP@0.50**
- **mAP@0.50:0.95**
- Per-class detection performance
- Enhancement preprocessing time
- YOLO preprocessing time
- Inference time
- Postprocessing time
- Total compute time

The primary accuracy metric is **mAP@0.50:0.95** because it evaluates detection performance across IoU thresholds from 0.50 through 0.95.

## Re-Encoding Control

Because the enhanced images are saved through OpenCV before evaluation, a separate control was performed using the original images with the same re-encoding process but no enhancement.

Results:

```text
Original mAP@0.50:0.95:   0.308493
Re-encoded control:        0.308616
```

The difference is approximately **0.04% relative**, indicating that image re-saving had a negligible effect on the reported CLAHE improvement.

## Research Conclusion

The experiments show that visually improving a low-light image does not necessarily improve object detection.

CLAHE produced the strongest accuracy-versus-processing-cost tradeoff among the evaluated preprocessing methods. Gamma Correction was effectively neutral, while global Histogram Equalization significantly reduced YOLO11n detection performance.

## Future Work

Possible extensions include:

- Fine-tuning YOLO11n directly on ExDark and comparing it with the COCO-pretrained baseline.
- Testing whether CLAHE remains useful after the detector has been trained on low-light data.
- Optimizing CLAHE and Gamma parameters using a separate validation set.
- Evaluating additional modern lightweight detectors.
- Building multi-stage preprocessing pipelines such as:
  - sharpening → CLAHE
  - denoising → CLAHE
- Comparing classical preprocessing with learned low-light enhancement networks.
- Evaluating latency, memory use, and power consumption on embedded or robotic hardware.

## Citation

If you use the ExDark dataset, cite the original dataset paper:

```bibtex
@article{loh2019exdark,
  title   = {Getting to Know Low-Light Images with the Exclusively Dark Dataset},
  author  = {Loh, Yuen Peng and Chan, Chee Seng},
  journal = {Computer Vision and Image Understanding},
  volume  = {178},
  pages   = {30--42},
  year    = {2019},
  doi     = {10.1016/j.cviu.2018.10.010}
}
```

## Author

**Omar Anwar**  
M.S. Computer Science  
California State University, Chico
