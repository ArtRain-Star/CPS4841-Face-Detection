# Detecting AI-Generated Face Images

**Yilin Wang · Kean University · CPS 4841-03 Computer Vision**

Can a classifier distinguish a real photograph from a StyleGAN face? On a balanced test set of 1,000 images, a frozen ResNet-18 with a trained linear head correctly classified **706 images**, 43 more than HOG + SVM. The small CNN produced the fewest false alarms, but missed 229 of the 500 generated faces.

## Test results

All methods used the same training and test filenames. Fake is the positive class (1), real is 0.

| Method | Accuracy | Precision | Recall | F1 | Best epoch |
| --- | ---: | ---: | ---: | ---: | ---: |
| [HOG + linear SVM](hog_svm.py) | 66.30% | 66.74% | 65.00% | 65.86% | N/A |
| [Small CNN](small_cnn.py) | 66.00% | **70.94%** | 54.20% | 61.45% | 11 / 12 |
| [Frozen ResNet-18](resnet18.py) | **70.60%** | 70.77% | **70.20%** | **70.48%** | 12 / 20 |

![False positives and false negatives for HOG + SVM (162 and 175), Small CNN (111 and 229), and ResNet-18 (145 and 149)](errors.svg)

## Verify the results without training

From the repository root, run the following with Python 3.13. This check uses only the standard library and needs no images, weights or GPU.

~~~sh
python verify_results.py
~~~

- [Per-image predictions](comparison.csv) align the three models by archive path and ground truth. The two neural models predict fake when the score exceeds 0.5.
- [Metrics and validation histories](metrics.json) contain the confusion counts and each neural model’s validation loss and accuracy by epoch.
- [Error review](resnet18_error_review.csv) lists five false positives and five false negatives with visual observations. These deliberately selected examples cannot establish what caused an error.
- [Original baseline outputs](results/) and the [validation manifest](validation_files.txt) document the sample.

## Execution logs and reproducibility

The table above uses the original predictions. The [baseline log](results/run.log) records the original HOG run. On December 14, all three methods were run again on the same files in the same order. The logs below are the actual printed outputs of that repeat run.

| Rerun | Accuracy | Predictions changed out of 1,000 | Output |
| --- | ---: | ---: | --- |
| HOG + SVM | 66.20% | 3 | [HOG log](hog_run.log) |
| Small CNN | 66.00% | 0 | [Neural log](neural_run.log) |
| ResNet-18 | 70.60% | 0 | [Neural log](neural_run.log) |

[Repeat predictions](rerun.csv) preserve the second run separately. The HOG difference amounts to one fewer correct prediction. Its exact cause is unknown. The ranking did not change. Run the verification command above to compare both files.

## Reproduce the experiment

Download [140k Real and Fake Faces](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces) as an intact ZIP and the [official ResNet-18 ImageNet weights](https://download.pytorch.org/models/resnet18-f37072fd.pth). Place both files in a local **data/** directory. Use a fresh Python 3.13 environment and run from the repository root.

~~~sh
python -m pip install -r requirements.txt
python hog_svm.py data/archive.zip --output runs/baseline
python train_models.py data/archive.zip runs/baseline data/resnet18-f37072fd.pth runs/neural
~~~

The new run writes its own files under **runs/**. Each neural model produces predictions, metrics and a classifier checkpoint. The ResNet checkpoint contains only the linear head and also requires the original backbone weights for inference. The summary CSV and error review above describe the archived run.

### Protocol

1. Sample 2,000 training and 1,000 test images from the official splits. Sample 400 validation images separately. Each split contains equal numbers of real and fake faces. All 3,400 sampled files had distinct SHA-256 hashes. This does not rule out near duplicates.
2. Extract HOG features from 64 × 64 grayscale images, standardize them and fit a linear SVM. The neural runner reads the baseline manifest and ordered test paths to match the examples.
3. Train the small CNN on 96 × 96 RGB images with random horizontal flips. For transfer learning, normalize RGB inputs with ImageNet statistics and extract 512 features from each image using the frozen backbone.
4. Train with AdamW and cross-entropy, choosing the lowest validation loss separately for each neural model. Evaluate the selected states on the held-out test set. The recorded run used PyTorch 2.7.1 on CPU with seed 4841. Results can vary across environments.

## Limitations

ResNet-18 still flagged 145 real photographs as fake and missed 149 generated faces. The evaluation covers one sampled dataset and a single generator family. Performance on newer generators, compressed social-media images and video remains untested. A prediction alone cannot establish image authenticity.

## Source and AI Disclosure

- Kaggle xhlulu supplied dataset images, split membership and labels.
- Dalal and Triggs (https://doi.org/10.1109/CVPR.2005.177) informed the baseline
  HOG descriptor, implemented with NumPy for grayscale faces and paired with LinearSVC.
- He et al. (https://arxiv.org/abs/1512.03385) supplied the ResNet architecture.
  Official PyTorch ImageNet weights were used in a frozen backbone. A new linear
  head was trained for this dataset on 96 × 96 RGB input.
- ChatGPT/Codex assisted with implementation, experimental evaluation, error review,
  slides and the speaker script. An initial HOG implementation relied on
  unavailable scikit-image. It was replaced with a NumPy implementation and run
  on the original data. The supplied baseline manifests were retained for comparison.


ChatGPT with Codex (GPT-6.3 Astra for the final review, earlier model version unrecorded) also helped prepare the report, verification code, documentation and repeat run. The missing scikit-image dependency was identified during the initial environment check. The project used NumPy gradient histograms instead. The project-specific work includes matching sample paths across methods, adapting the classifier to two labels, and comparing errors at the image level. See the inline source notes in the scripts.
