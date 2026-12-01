# Detecting AI-Generated Face Images

Computer Vision (CPS 4841-03) project. The task is binary classification of real and synthetic face images.

## Reproduce the baseline

Download the [140k Real and Fake Faces dataset](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces) as a ZIP file. Then run:

```sh
python -m pip install -r requirements.txt
python hog_svm.py /path/to/archive.zip --output results
```

The deterministic experiment uses 1,000 training images and 500 held-out test images per class. Real = 0 and fake = 1. Results include saved metrics, predictions and the training sample manifest.

| Method | Accuracy | Fake precision | Fake recall | Fake F1 |
| --- | ---: | ---: | ---: | ---: |
| HOG + linear SVM | 66.30% | 66.74% | 65.00% | 65.86% |
| Small CNN | Planned | — | — | — |
| ResNet-18 transfer learning | Planned | — | — | — |

## Source and AI Disclosure

The original Kaggle labels and split assignments were retained. The HOG descriptor is based on [Dalal and Triggs (2005)](https://doi.org/10.1109/CVPR.2005.177), adapted to grayscale face images and implemented with NumPy. Scikit-learn supplies scaling, linear SVM classification and evaluation metrics. Pillow decodes images. ChatGPT/Codex assisted with implementation, evaluation and documentation. An initial implementation relied on scikit-image, which the execution environment lacked. The descriptor was reimplemented with NumPy and evaluated on the official data.
