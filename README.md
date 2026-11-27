# Reproducing ConvNeXt on ImageNet-1K and COCO

A reproduction of **ConvNeXt** (Liu et al., *A ConvNet for the 2020s*, CVPR 2022) for the course EN4554 Deep Learning for Vision at the University of Moratuwa, done as a two-person team. ConvNeXt is a pure convolutional network, modernised step by step from ResNet-50 with design choices taken from Vision Transformers, and it matches Swin Transformers on ImageNet classification and COCO detection.

We evaluated Meta's official ConvNeXt-T checkpoints on the paper's two main benchmarks. The detection library the paper used (mmdetection 2.11) no longer installs on current PyTorch, so we re-implemented the inference path of Cascade Mask R-CNN in plain PyTorch. We also ported the official training code to PyTorch 2.x and timm 1.x.

## Results

Every metric the paper reports for ConvNeXt-T is reproduced to within 0.05 points.

| Benchmark | Metric | Ours | Paper |
|---|---|---|---|
| ImageNet-1K val (50,000 images) | top-1 accuracy | **82.05%** | 82.1% |
| COCO val2017 (5,000 images), Cascade Mask R-CNN 3x | box AP | **50.41** | 50.4 |
| | box AP50 / AP75 | 69.06 / 54.78 | 69.1 / 54.8 |
| | mask AP | **43.65** | 43.7 |
| | mask AP50 / AP75 | 66.49 / 47.28 | 66.5 / 47.3 |

![Ground truth and predictions on a COCO image](results/detection_coco/sample_predictions/coco_000000030213.png)

*COCO val2017 image 30213: ground truth (left) and our Cascade Mask R-CNN re-implementation with the official ConvNeXt-T weights (right).*

Further numbers from the same run:

- **ImageNet:** top-5 95.86%, macro F1 81.84%, classification mAP 86.49%, mean negative log-likelihood 0.78, expected calibration error 5.74% (15 bins). Inference took 4 min 15 s on two T4 GPUs (about 196 images per second).
- **COCO boxes:** AP for small / medium / large objects 33.93 / 54.44 / 65.01, AR@100 62.87. **Masks:** 24.23 / 47.07 / 62.04. 115,464 detections in 15 min 48 s on two T4 GPUs (about 5.3 images per second).

Observations:

- **The classifier is underconfident.** Its mean confidence is 76.3% while its accuracy is 82.05%, so the reliability diagram sits above the diagonal ([plot](results/classification_imagenet/plots/reliability_diagram.png)). This is the expected effect of training with label smoothing and Mixup/CutMix.
- **Most errors are label ambiguity.** The most confused pairs are near-synonyms in the ImageNet label set: laptop vs notebook (30 images), projectile vs missile (29) and academic gown vs mortarboard (24) ([table](results/classification_imagenet/most_confused_pairs.csv)).
- **Small objects are hardest on COCO** (box AP 33.9 for small objects against 65.0 for large ones). Per-class box AP ranges from 9.6 (hair drier) and 21.5 (book) to 79.0 (bear) ([table](results/detection_coco/per_class_AP.csv)).
- **Half precision did not move the results away from the paper.** Both parts ran with fp16 autocast for speed, whereas the official evaluation used fp32. For detection, only the backbone and feature pyramid run in fp16; the heads stay in fp32.

## Cascade Mask R-CNN in plain PyTorch

The notebook contains a re-implementation of the mmdetection 2.11 inference path for the paper's detectors. The official `.pth` checkpoints load directly: the model's structure is read from the checkpoint's weight names, and loading fails if any weight is missing.

- ConvNeXt backbone with a LayerNorm on each output stage
- Feature pyramid network (levels P2 to P6)
- Region proposal network: about 217,000 anchors per image, box decoding and non-maximum suppression, 1,000 proposals
- RoIAlign, with each box assigned to a pyramid level by its size
- Three cascade box heads with stage-specific box-delta scaling and class scores averaged over the stages
- 28×28 mask heads with bilinear pasting into the image
- Per-class non-maximum suppression with the official test settings: resize to 1333×800, score threshold 0.05, IoU 0.5, 100 detections per image, mask threshold 0.5

Inference runs one model copy per GPU, fed by worker threads and queues. Scoring uses the standard `pycocotools` COCO evaluation. Plain Mask R-CNN checkpoints are also supported.

## Porting the official code to PyTorch 2.x and timm 1.x

The official repository ([facebookresearch/ConvNeXt](https://github.com/facebookresearch/ConvNeXt)) was written for PyTorch 1.8 and timm 0.3.2. [pytorch2_port/pytorch2_timm1.patch](pytorch2_port/pytorch2_timm1.patch) changes 35 lines in 5 files, each marked `# [compat]`, and none of them changes the model:

- `torch._six` was removed in PyTorch 2.0 (`inf` now comes from `math`).
- Mixed precision moved from `torch.cuda.amp` to `torch.amp`.
- `torch.load` defaults to `weights_only=True` from PyTorch 2.6, which refuses the training checkpoints the code saves itself.
- timm moved `trunc_normal_`, `DropPath` and `register_model`, and `create_model` now passes extra keyword arguments that the 2022 model constructors do not accept.
- timm 1.x renamed or removed some optimizers (Nadam, RAdam, NovoGrad).

Pillow 13 also breaks training: timm's RandAugment can call `posterize(bits=0)`, which Pillow 13 rejects. [pytorch2_port/requirements.txt](pytorch2_port/requirements.txt) pins Pillow 12.3.

```bash
git clone https://github.com/facebookresearch/ConvNeXt.git
cd ConvNeXt
git apply /path/to/pytorch2_port/pytorch2_timm1.patch
pip install -r /path/to/pytorch2_port/requirements.txt   # after installing PyTorch 2.x
```

As an end-to-end check of the ported training code, we fine-tuned the ImageNet-1K ConvNeXt-T checkpoint on Imagenette (a 10-class subset of ImageNet) for one epoch on a 4 GB laptop GPU (RTX 2050), with the paper's recipe: AdamW (learning rate 1e-4, weight decay 0.05), RandAugment, Mixup and CutMix, label smoothing 0.1, random erasing, stochastic depth 0.1 and mixed precision. It reached 97.6% top-1 and 99.9% top-5 on the 3,925 validation images after 3 min 49 s of training. This was a pipeline check, not a result.

## Running the evaluation

[convnext_imagenet_coco_eval.ipynb](convnext_imagenet_coco_eval.ipynb) runs on Kaggle:

1. Attach the **ImageNet Object Localization Challenge** competition data and the **COCO 2017** dataset (`awsaf49/coco-2017-dataset`).
2. Set the accelerator to **GPU T4 x2** and turn internet on; the checkpoints download automatically.
3. Run once with `SMOKE_TEST = True` (a few hundred images) to check the pipeline, then set it to `False` and use **Save Version → Save & Run All**. The full run takes about 30 minutes.

The configuration cell selects the model (any checkpoint in the notebook's ImageNet and COCO model lists), fp16 or exact fp32, and whether to run classification, detection or both.

## Repository layout

```
convnext_imagenet_coco_eval.ipynb   Kaggle notebook: ImageNet classification and COCO detection, evaluation, plots
pytorch2_port/                      patch and requirements that run the official code on PyTorch 2.x / timm 1.x
results/                            output of the full run
  summary.json                      headline numbers against the paper
  classification_imagenet/          metrics, per-class table, most-confused pairs, confusion matrix (sparse),
                                    plots and sample predictions
  detection_coco/                   COCO box and mask metrics, comparison with paper Table 3, per-class AP,
                                    per-image counts, plots and sample predictions
```

The per-image ImageNet predictions (9.7 MB), the raw COCO detections (18 MB) and the dense 1000×1000 confusion matrix are not included; the notebook writes them.

## References

- Z. Liu, H. Mao, C.-Y. Wu, C. Feichtenhofer, T. Darrell and S. Xie, "A ConvNet for the 2020s", CVPR 2022. Official code and checkpoints: [facebookresearch/ConvNeXt](https://github.com/facebookresearch/ConvNeXt) (MIT License); the patch in `pytorch2_port/` modifies that code.
- Z. Cai and N. Vasconcelos, "Cascade R-CNN: Delving into High Quality Object Detection", CVPR 2018.
- K. He, G. Gkioxari, P. Dollár and R. Girshick, "Mask R-CNN", ICCV 2017.
- K. Chen et al., "MMDetection: Open MMLab Detection Toolbox and Benchmark", 2019. The detection code follows the inference behaviour of mmdetection 2.11.
