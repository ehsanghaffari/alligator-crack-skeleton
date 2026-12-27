# Alligator cracking and crack skeleton connectivity

Python code for the paper "Identifying alligator cracking in pavement images using crack skeleton connectivity" by Ehsan Ghaffari and Kelvin C. P. Wang.

## Install

Python 3.12.

```
pip install -r requirements-gpu.txt
python -m pytest
```

`requirements.txt` is enough for the tests and the `analysis` scripts.

## Data

Put the datasets in `datasets/`, or set `CRACK_DATASETS` to their folder.

```
datasets/
  RDD_SPLIT/{train,val,test}/{images,labels}
  Attain/Attain_SMP_WS_V1.0/Images
  Attain/Attain_SMP_WS_V2.0/{Images,Labels}
```

* **RDD2022.** `RDD_SPLIT` is a public version with YOLO labels: https://www.kaggle.com/datasets/aliabdelmenam/rdd-2022. It has 26,869 train, 5,758 val and 5,758 test images. Classes: 0 longitudinal, 1 transverse, 2 alligator, 3 other, 4 pothole. Original release: https://doi.org/10.6084/m9.figshare.21431547.v1
* **Attain.** https://doi.org/10.17632/nykrzdm74f.1

`inputs/` lists the training candidates and the images that must not be used as test images, with SHA-256 checksums. The scripts stop if an image is different.

## Model weights

* **SAM 3.** Accept the license at https://huggingface.co/facebook/sam3 and download the revision in `configs/sam3.json`.
* **OpenCrack nnU-Net** and **ResNet-50.** Downloaded on first use.
* **Crack500 U-Net.** Trained by the authors for another project. The checkpoint is not shared. Its SHA-256 is in `configs/crack500_unet.json`. Its masks and Figure S1 cannot be reproduced without it. The SAM 3 and OpenCrack parts do not need it.

## Run

Results go to `outputs/`. The first command needs a CUDA GPU with bfloat16.

| Command | Purpose |
|---|---|
| `python -m experiments.run_sam3_study` | Main experiment: crops, SAM 3 masks, features, classifiers, thresholds, test |
| `python -m analysis.reproduce_results` | Result tables, from the output of the main experiment |
| `python -m analysis.make_figures` | Figures 1 to 5, after the result tables |
| `python -m experiments.screen_opencrack_masks` | OpenCrack masks on the training crops |
| `python -m experiments.make_supplementary_figures S2` | Figure S2 |
| `python -m analysis.compare_training_masks` | Mask limits for each mask source |
| `python -m experiments.sample_training_crops` | Draws the training candidates again and compares them with `inputs/` |

The Crack500 U-Net checkpoint is required to regenerate its segmentation masks (`experiments.run_crack500_study`) or to generate Figure S1 when those masks are not already cached. The `analysis.reproduce_crack500_results` script does not require the checkpoint when the stored feature and prediction tables are available.

The features, scores and thresholds of the paper are provided separately in its Supplementary Data S1. To recompute the numerical results without images, weights or a GPU, extract the supplementary `outputs/` folder into the repository and run the three numerical analysis scripts. To regenerate Figures 1 to 5 with `analysis.make_figures`, Figure 1 additionally requires the four example mask files in `outputs/sam3/cache/`. These are binary masks, not model weights.

In the tables, `ratio` is the calibrated enclosure ratio, `mask` is mask geometry, and `graph` is mask geometry + skeleton (proposed).

## License

MIT for the code. The datasets and the model weights keep their own terms.
