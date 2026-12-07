# SAM 2.1 Welding Image and Video Segmentation

**GPU-accelerated fine-tuning of Meta AI's Segment Anything Model 2.1 (SAM 2.1) for weld-pool segmentation in industrial welding images and videos.**

## Project Overview

This project investigates whether a pretrained image segmentation foundation model can identify the molten weld pool in welding imagery, and how its accuracy changes after domain-specific fine-tuning.

The project uses **SAM 2.1 Hiera Tiny**, evaluates the pretrained model on held-out annotated images, fine-tunes **only the mask decoder**, and compares segmentation performance using **Intersection over Union (IoU)**. Additional experiments examine the effect of using smaller training subsets. The fine-tuned model is also applied frame by frame to a welding video, producing an annotated **10 fps MP4**.

This work was completed as **Project 5** for the *Machine Learning for Manufacturing* course at Case Western Reserve University.

## Key Results

| Model | Mean IoU on 24 validation images |
|---|---:|
| Pretrained SAM 2.1 Hiera Tiny | **0.4961** |
| Fine-tuned SAM 2.1 Hiera Tiny | **0.7527** |

**Absolute improvement: +0.2566 IoU (25.66 percentage points).** The same automatic mask-generation settings and mask-selection rule were used for both evaluations.

### Effect of training dataset size

| Number of training images | Validation mean IoU |
|---:|---:|
| 24 | 0.5988 |
| 47 | 0.6582 |
| 94 | 0.7527 |

These results show an improvement with more annotated training images **in these experiments**. The reduced-data runs used a limited number of sampled subsets; they are not a statistical guarantee of the same trend on other datasets.

## Dataset

The welding dataset was provided for the course assignment. It contains:

- **94** training welding images with corresponding binary segmentation masks.
- **24** held-out validation images with corresponding binary segmentation masks.
- **Three** original welding videos (`V1.mp4`, `V2.mp4`, and `V3.mp4`).
- Sample video results provided with the dataset.

Images have a spatial resolution of **640 × 512 pixels**. The segmentation masks distinguish weld-pool foreground from background.

The local dataset layout used for the experiments was:

```text
SAM21_Welding/
├── train/
│   ├── images/
│   └── masks/
├── val/
│   ├── images/
│   └── masks/
├── Videos/
│   ├── V1.mp4
│   ├── V2.mp4
│   └── V3.mp4
└── Sample Video Results/
```

**Dataset access and redistribution:** The original source images, annotation masks, and raw videos are **not included** in this public repository because permission for public redistribution has not been confirmed. The dataset must be obtained from an authorized source. If you are reproducing the course assignment, use the dataset provided by the instructor. Public sharing of processed video and visualizations that contain original footage should likewise be subject to the dataset owner's permissions.

## Methodology

1. **Dataset preparation:** Verify image–mask matches, load RGB welding images, and convert annotation masks into binary foreground/background masks.
2. **Pretrained baseline:** Run the pretrained `facebook/sam2.1-hiera-tiny` model on all 24 validation images.
3. **Decoder-only fine-tuning:** Freeze the pretrained image and prompt encoders and optimize the SAM 2.1 mask decoder using the 94 training pairs, **five epochs**, **AdamW**, and **binary cross-entropy plus soft Dice loss**. During training, a positive point is sampled from the annotated weld-pool foreground.
4. **Automatic evaluation:** Generate candidate masks using the SAM 2.1 automatic mask generator (`points_per_side=16`), then select a weld-pool candidate using a fixed brightness- and area-based rule. Compare the selected masks with held-out annotations using IoU.
5. **Training-size experiments:** Repeat decoder fine-tuning with 24 and 47 training images and compare against the 94-image result.
6. **Video demonstration:** Sample approximately 10 frames per second from `Videos/V1.mp4`, independently segment the sampled frames, overlay a **red predicted weld-pool region** and **green predicted boundary**, and export an annotated MP4.

**Prompting clarification:** Evaluation requires **no manually supplied clicks or bounding boxes**. However, SAM 2.1's automatic mask generator internally uses a grid of point prompts. Therefore, this is **automatic proposal-based segmentation**, *not* strictly prompt-free prediction. The video processing is frame-by-frame and **does not use SAM 2's temporal video-memory tracking**.

## Video Demonstration

The processed video contains approximately **220 frames** at **10 fps** (about **22 seconds**), exported as a browser-compatible H.264 MP4.

- **Original input:** `SAM21_Welding/Videos/V1.mp4`
- **Annotated output:** `videos/sam21_welding_10fps_H264.mp4` (if included in the repository)
- **Red overlay:** predicted weld-pool area
- **Green contour:** predicted weld-pool boundary

The **10 fps** value describes the **output video frame rate**, not a measured real-time inference speed.

## Repository Structure

```text
SAM2.1-Welding-Image-Video-Segmentation/
├── code/       # Python/Colab implementation
├── figures/    # Segmentation examples and performance plots
├── report/     # Project report (PDF)
├── results/    # Evaluation results and CSV summaries
├── videos/     # Annotated demonstration video
└── README.md   # This overview
```

The actual contents of each folder may vary with the uploaded project artifacts. The raw course dataset is intentionally excluded.

## Technology Stack

- **Model:** Meta AI SAM 2.1 Hiera Tiny
- **Framework:** Python, PyTorch, CUDA
- **Image/video processing:** OpenCV, Pillow
- **Data analysis and visualization:** NumPy, Pandas, Matplotlib
- **Environment:** Google Colab, NVIDIA Tesla T4 GPU
- **Storage:** Google Drive for checkpoints, figures, metrics, and videos

## Reproducing the Experiments

1. Obtain the welding dataset from an authorized source and preserve the `train/`, `val/`, and `Videos/` subfolders shown above.
2. Open the project code in **Google Colab** (or another appropriately configured Python environment with an NVIDIA CUDA GPU).
3. Install the dependencies and the [official SAM 2 repository](https://github.com/facebookresearch/sam2).
4. Update the dataset and output directory paths in the notebook/script to match your environment.
5. Run the dataset verification, pretrained evaluation, decoder fine-tuning, reduced-data experiments, and video-processing sections in order.

The original experiments used an **NVIDIA Tesla T4** GPU. Reproducing the results may depend on package versions, model weights, random sampling, and the precise dataset split. Checkpoints and reported numerical results refer to the original project runs.

## Limitations

- Validation used **24 held-out images**, not an independent external welding dataset.
- The heuristic for selecting one mask from automatic SAM 2.1 proposals depends partly on **image brightness** and may fail under different lighting conditions.
- The reduced-data comparison is **exploratory**, rather than a repeated, statistically controlled learning-curve study.
- The video results demonstrate segmentation visually; **frame-level video IoU** and **real-time inference speed** were not measured.
- The automatic generator uses internal point prompts, so the pipeline is not strictly prompt-free.

## References

- [Meta AI — Official SAM 2 repository and SAM 2.1 checkpoints](https://github.com/facebookresearch/sam2)
- [Ravi et al. — SAM 2: Segment Anything in Images and Videos](https://arxiv.org/abs/2408.00714)
- [Kirillov et al. — Segment Anything](https://arxiv.org/abs/2304.02643)

## Acknowledgment

Dataset and project instructions were supplied as part of the *Machine Learning for Manufacturing* course at Case Western Reserve University. The pretrained SAM 2.1 model and implementation were developed by Meta AI.
