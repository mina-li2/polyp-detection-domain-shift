# Polyp Detection Across Hospitals

Colorectal polyp detection with YOLO11, trained on colonoscopy images from one hospital and tested on a hospital the model never saw during training.

Colorectal cancer usually starts as a polyp, and polyps missed during colonoscopy are a known problem. Detection models often report high accuracy on their own test sets, but images from a different hospital (different scopes, lighting and patients) can look different enough to hurt performance. This project measures how big that drop is, tests five ways to reduce it, and picks a confidence threshold based on what matters clinically: not missing polyps.

**Short version:** a detector trained in Norway scored mAP50 0.947 at home but 0.862 in Barcelona (average of 3 runs). Four of the five fixes didn't help. Training on images from more hospitals did: with four training datasets, mAP50 in Barcelona rose to 0.927 and recall to 0.928, closing about three quarters of the gap. It beat the baseline on every random seed.

![More training hospitals](results/hospitals_curve.png)

## Data

| Dataset | Where | Images | Role | Source |
|---|---|---|---|---|
| Kvasir-SEG | Norway | 1,000 | Main training hospital (800 / 100 / 100 split) | https://datasets.simula.no/kvasir-seg/ |
| CVC-ClinicDB | Barcelona | 612 frames from 29 videos | Unseen test hospital | https://polyp.grand-challenge.org/CVCClinicDB/ |
| ETIS-Larib | Paris | 196 | Extra training hospital | https://polyp.grand-challenge.org/ETISLarib/ |
| BKAI-IGH NeoPolyp | Hanoi | 1,000 | Extra training hospital | https://www.kaggle.com/competitions/bkai-igh-neopolyp |
| PolypGen | 6 centres (Europe, Egypt) | 1,494 single frames used | Extra training data | https://doi.org/10.7303/syn26376615 |

All datasets come with pixel-level polyp masks. I converted each mask to bounding boxes, one box per separate polyp region, ignoring specks smaller than 0.1% of the image.

**The test hospital is split by video, not by frame.** CVC-ClinicDB frames come from 29 videos, and neighbouring frames are near-duplicates, so a random split would leak near-copies of test frames into training. Sequences 1–5 (103 frames) are only used for fine-tuning, sequences 6–8 (74 frames) only for choosing fine-tuned checkpoints, and sequences 9–29 (435 frames, 457 polyp boxes, 21 different polyps) are the test set. Nothing in this project is tuned on the test set.

**PolypGen duplicate check.** PolypGen includes centres in Paris and Oslo, so I checked every PolypGen frame against all CVC-ClinicDB frames and the Kvasir val/test images. A first check on whole-image hashes dropped 42 frames; looking at them, almost all were false matches caused by the black border many endoscopes add. A second, stricter check on the centre of each image (where the tissue is), including mirrored copies, found no near-duplicates: the closest pair was 24 bits apart out of 256, and those images are clearly different (`results/duplicate_check.jpg`).

The datasets are not included in this repo because their licences don't allow redistribution. ETIS-Larib is for research and educational use only.

## Experiments

All models are YOLO11s (9.4M parameters) at 640 px, 50 epochs, trained on free T4 GPUs (Google Colab, then Kaggle). Every model is validated on Kvasir, so no Barcelona data is used to pick the model.

1. **Baseline:** Kvasir only.
2. **Strong augmentation:** Kvasir only, with heavy colour, brightness, rotation and flip augmentation.
3. **Fine-tuning:** the baseline trained further on Kvasir plus 103 Barcelona frames (sequences 1–5). The checkpoint is chosen by recall on the Barcelona validation sequences, with at most 0.5 false alarms per frame. I also tried 1, 2 and 3 sequences.
4. **Colour normalisation** (no retraining): recolour Barcelona frames to match Kvasir's average colour statistics (Reinhard, LAB space).
5. **Temporal filtering** (no retraining): keep a box only if the polyp is also detected in neighbouring frames of the same video.
6. **More training hospitals:** Kvasir + ETIS (2 hospitals), + BKAI (3), + PolypGen (4 datasets).

The baseline and the multi-hospital models were each trained with 3 random seeds (42, 1, 2). One run isn't enough here: my first baseline run scored 0.888 mAP50, but the 3-seed average is 0.862.

## Results

### More training hospitals (3 seeds, Barcelona test set)

Recall and false alarms are at the screening threshold of 0.10. "Polyps" counts the 21 test polyps that were caught in at least half of their frames.

| Training data | mAP50 | mAP50-95 | Recall | False alarms / frame | Polyps |
|---|---|---|---|---|---|
| Norway | 0.862 ± 0.026 | 0.571 ± 0.016 | 0.842 ± 0.040 | 0.258 | 17.7 |
| + Paris | 0.909 ± 0.007 | 0.612 ± 0.006 | 0.898 ± 0.004 | 0.274 | 20.0 |
| + Hanoi | 0.909 ± 0.003 | 0.623 ± 0.001 | 0.907 ± 0.010 | 0.238 | 20.3 |
| **+ PolypGen** | **0.927 ± 0.002** | **0.681 ± 0.010** | **0.928 ± 0.004** | **0.207** | **20.3** |

- The second hospital gave the biggest jump. Hanoi mostly made boxes tighter and cut false alarms. PolypGen gave a second clear gain on every metric.
- The 4-dataset model beat the baseline on all 3 seeds for mAP50, mAP50-95 and recall, and beat the 3-hospital model on all 3 seeds for the same metrics.
- Results also got much more consistent between runs (mAP50 spread fell from ±0.026 to ±0.002).
- It didn't cost anything at home: Kvasir test mAP50 was 0.942, against 0.947 for the baseline.

Each step added more hospitals and more images at the same time, so this can't say which of the two matters more.

### Same hospital vs new hospital (seed 42)

![Same hospital vs new hospital](results/domain_shift.png)

| Model | Kvasir mAP50 | Barcelona mAP50 | Barcelona mAP50-95 | Barcelona precision | Barcelona recall |
|---|---|---|---|---|---|
| Baseline | 0.947 | 0.888 | 0.585 | 0.856 | 0.838 |
| Strong augmentation | 0.925 | 0.869 | 0.429 | 0.850 | 0.818 |
| Fine-tuned (+103 Barcelona frames) | 0.928 | 0.852 | 0.549 | 0.846 | 0.756 |
| + Paris | 0.955 | 0.909 | 0.604 | 0.885 | 0.845 |
| + Paris + Hanoi | 0.927 | 0.905 | 0.623 | 0.887 | 0.858 |
| **+ Paris + Hanoi + PolypGen** | 0.942 | **0.928** | **0.692** | **0.915** | **0.875** |

### What didn't work

- **Strong augmentation** lowered every metric. Box accuracy (mAP50-95) in Barcelona fell to 0.43.
- **Fine-tuning on 103 Barcelona frames** made things worse (mAP50 0.852) and caught only 19 of the 21 polyps. Five videos hold very few different polyps, so the model seems to have learned those instead of the hospital. Using 1, 2 or 3 videos was just as noisy, and the 1-video model produced 0.88 false alarms per frame.
- **Colour normalisation** lowered recall (0.893 → 0.880) and raised false alarms (0.30 → 0.42 per frame) at the screening threshold.
- **Temporal filtering** cut false alarms (0.30 → 0.21) but lost too much recall (0.893 → 0.799). CVC-ClinicDB frames are sampled from the videos rather than continuous, so this isn't a fair test of temporal methods.

## Choosing a screening threshold

Missing a polyp is worse than a false alarm, so I swept the confidence threshold on the Barcelona test frames.

![Recall vs false alarms](results/recall_vs_false_alarms.png)

| Model | Threshold | Recall | Polyp boxes missed (of 457) | False alarms per frame |
|---|---|---|---|---|
| Baseline | 0.25 (default) | 0.849 | 69 | 0.18 |
| Baseline | **0.10 (chosen)** | 0.893 | 49 | 0.30 |
| + PolypGen | 0.25 | 0.912 | 40 | 0.14 |
| + PolypGen | **0.10** | **0.932** | **31** | **0.22** |

I use 0.10 for every model. No model reached 95% per-frame recall at any threshold; the best was 0.934 (4-dataset model, threshold 0.05).

**Per polyp, it looks better.** In a real procedure a polyp is on screen for many frames and only needs to be flagged while it's there. Every model except the fine-tuned one found all 21 test polyps in at least one frame, and the 4-dataset model (seed 42) caught all 21 in at least half of their frames.

## Failure cases

Example frames for each model are in `results/cvc_examples_*.jpg` (green = ground truth, red = prediction).

- Yellow stool or debris detected as a polyp
- A large box over fluid and glare, only partly covering the real polyp
- Oversized boxes at the new hospital, which shows up as low mAP50-95
- Clear, rounded, well-lit polyps are detected with high confidence (0.8–0.9)

## Speed

About 7–9 ms per frame on a T4 GPU. The demo video (`results/demo.mp4`) runs at 58 FPS, well above colonoscopy video rates.

## Limitations

- One test hospital with 21 different polyps, so small differences between models are uncertain.
- CVC-ClinicDB frames are sampled from videos, not continuous, which limits temporal methods.
- Boxes only, no segmentation.
- The fixes other than multi-hospital training were run with one seed.
- More hospitals and more images were added together, so their effects can't be separated.
- Not clinically validated.

## Reproducing

The training runs are in `polyp_detection_kaggle.ipynb` (Kaggle, T4 GPU). Add Kvasir-SEG and ETIS-Larib as a private Kaggle dataset, the BKAI-IGH competition as an input, and a Synapse access token as a Kaggle secret named `SYNAPSE_TOKEN` for PolypGen. `polyp_detection_colab.ipynb` has the original Colab pipeline. To run the scripts directly:

```
pip install -r requirements.txt
python prepare_data.py --kvasir raw/Kvasir-SEG --cvc raw/CVC-ClinicDB --etis raw/etis --bkai raw/bkai --polypgen raw/polypgen
python train.py --exp baseline --epochs 50            # add --seed 1 / --seed 2 for the repeats
python train.py --exp strongaug --epochs 50
python train.py --exp finetune                        # --ft-seqs 1/2/3 for the data-efficiency runs
python train.py --exp multicentre --epochs 50         # + Paris
python train.py --exp multicentre3 --epochs 50        # + Hanoi
python train.py --exp multicentre4 --epochs 50        # + PolypGen
python seeds_compare.py && python plot_hospitals.py
python evaluate.py && python threshold_sweep.py && python per_polyp.py
python solutions.py --min-support 1
python check_duplicates.py
python make_figures.py                                # same two charts with readable model names
```

## Files

| File | Purpose |
|---|---|
| `polyp_detection_kaggle.ipynb` | Training and final evaluation on Kaggle |
| `polyp_detection_colab.ipynb` | Original pipeline in Colab |
| `prepare_data.py` | Mask-to-box conversion, leakage-safe splits, PolypGen duplicate filter |
| `train.py` | All experiments |
| `seeds_compare.py` | 3-seed comparison of baseline and multi-hospital models |
| `plot_hospitals.py` | The "more hospitals" chart |
| `evaluate.py` | Same-hospital vs new-hospital metrics, chart, example images |
| `threshold_sweep.py` | Recall vs false alarms at every confidence threshold |
| `per_polyp.py` | Per-polyp recall and the data-efficiency chart |
| `solutions.py` | Colour normalisation and temporal filtering |
| `check_duplicates.py` | Stricter centre-crop duplicate check for PolypGen |
| `make_figures.py` | Redraws the same-vs-new-hospital and recall charts with readable model names (no GPU needed) |
| `metrics.py` | Shared matching and recall code |
| `demo.py` | Annotated video with FPS counter |

## Citations

- Jha D. et al. *Kvasir-SEG: A Segmented Polyp Dataset.* MultiMedia Modeling (MMM), 2020.
- Bernal J. et al. *WM-DOVA maps for accurate polyp highlighting in colonoscopy: Validation vs. saliency maps from physicians.* Computerized Medical Imaging and Graphics 43, 99–111, 2015.
- Silva J. et al. *Toward embedded detection of polyps in WCE images for early diagnosis of colorectal cancer.* International Journal of Computer Assisted Radiology and Surgery 9(2), 283–293, 2014.
- Dinh Sang. *BKAI-IGH NeoPolyp.* Kaggle, 2021. https://www.kaggle.com/competitions/bkai-igh-neopolyp
- Lan P.N. et al. *NeoUNet: Towards accurate colon polyp segmentation and neoplasm detection.* Proceedings of the 16th International Symposium on Visual Computing (ISVC), 2021.
- An N.S. et al. *BlazeNeo: Blazing fast polyp segmentation and neoplasm detection.* IEEE Access 10, 2022.
- Duc N.T. et al. *ColonFormer: An Efficient Transformer Based Method for Colon Polyp Segmentation.* IEEE Access 10, 80575–80586, 2022.
- Thuan N.H. et al. *RaBiT: An Efficient Transformer using Bidirectional Feature Pyramid Network with Reverse Attention for Colon Polyp Segmentation.* arXiv:2307.06420, 2023.
- Ali S. et al. *A multi-centre polyp detection and segmentation dataset for generalisability assessment.* Scientific Data 10, 75, 2023.
- Ultralytics YOLO: https://github.com/ultralytics/ultralytics

## Acknowledgements

Thanks to the teams behind every dataset used here. BKAI-IGH NeoPolyp was released by the BKAI Research Center (Hanoi University of Science and Technology) with the Institute of Gastroenterology and Hepatology (IGH), Vietnam, collected under project VINIF.2020.DA17 funded by the Vingroup Innovation Foundation, and annotated by endoscopists at IGH.
