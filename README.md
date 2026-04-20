# Comp9517 Project

This repository implements two traditional computer vision pipelines for classifying aerial scenes from the [Skyview Aerial Landscape Dataset](https://www.kaggle.com/datasets/ankit1743/skyview-an-aerial-landscape-dataset):

- **SIFT + Bag-of-Words + SVM**: Extracts SIFT descriptors from RGB channels, clusters them into visual words, and classifies images using a linear SVM.
- **LBP + SVM**: Extracts uniform Local Binary Pattern (LBP) features from grayscale images and trains a linear SVM for classification.


## Requirements  
- Python 3.7+
- numpy
- opencv-python
- opencv-contrib-python  (for SIFT)
- scikit-image            (for LBP)
- scikit-learn

- Install with:
- pip install numpy pandas opencv-python opencv-contrib-python scikit-image scikit-learn

## Model Description

This project implements both traditional and deep learning pipelines for aerial image classification:

- [**SIFT + SVM**](https://github.com/mayuri0192/Image-classification): a feature-based pipeline that extracts SIFT descriptors from each RGB channel, clusters them into k visual words using KMeans (`k = 50, 100`), encodes each image as a Bag-of-Words histogram, and classifies using a linear Support Vector Machine (SVM).

- [**LBP + SVM**](https://github.com/RoshanEraniyan/LBP-based-Image-Classification): a texture-based pipeline that converts images to grayscale, computes uniform Local Binary Patterns with `P = 24` sampling points and radius `R = 6 or 12`, encodes patterns into 26-bin histograms, and classifies using a linear SVM.


The performance of these models is listed below:

| Method       | Hyperparameter     | Accuracy | Precision | Recall  | F1‑score |
|:------------:|:------------------:|:--------:|:---------:|:-------:|:--------:|
| **SIFT+SVM** | k = 50             | 0.6150   | 0.6089    | 0.6150  | 0.6103   |
| **SIFT+SVM** | k = 100            | 0.6150   | 0.6124    | 0.6150  | 0.6110   |
| **LBP+SVM**  | P = 24, R = 6      | 0.6233   | 0.6208    | 0.6233  | 0.6200   |
| **LBP+SVM**  | P = 24, R = 12     | 0.5162   | 0.5143    | 0.5162  | 0.5132   |

HINT: 
- LBP with radius 6 performs best, reaching 62.33% accuracy and achieving balanced performance across metrics.
- LBP with radius 12 drops significantly in accuracy (~51.6%), likely due to over-smoothed texture patterns
- All experiments use fixed settings with 256×256 image resizing, test_size=0.2, and linear SVM; only k (for SIFT) and radius (for LBP) are varied during evaluation.

## How to Run 

### SIFT + SVM:
<pre>
 python -m scripts.run_lbp_svm
</pre>

This will automatically evaluate the model on both k=50 and k=100.

### LBP + SVM:
<pre>
 python -m scripts.run_sift_svm
</pre>

This script runs the LBP + SVM model on both R=6 and R=12.

### Test model on dataset:


- Each script loads and splits the aerial dataset based on fixed settings (test_size=0.2, resize_dim=(256, 256), sample_ratio=1.0).
- For SIFT, descriptors are extracted from each RGB channel, clustered via KMeans to form visual words (k=50 or 100), and histograms are built for SVM classification.
- For LBP, uniform LBP histograms are extracted on grayscale images using radius=6 or 12.
- The extracted features are normalized using StandardScaler and then passed to a linear SVM.
- The extracted features are normalized using StandardScaler and then passed to a linear SVM.
Note: All results are produced in a controlled setting. Only one variable is changed in each experiment: k for SIFT and radius for LBP, allowing fair comparison across different parameter settings.

### Outputs:
The main outputs of this project are generated from run_sift_svm.py and run_lbp_svm.py. These scripts evaluate image classification performance using either SIFT + Bag-of-Words + SVM or LBP + SVM. The output includes:

Overall Evaluation Metrics
Accuracy, precision, recall, and F1-score (macro average) to summarize model performance.

Per-Class Performance
A detailed classification report with precision, recall, and F1-score for each of the 15 landscape categories (e.g., Beach, Forest, Parking, River, etc.).

Confusion Matrix
A matrix showing prediction distribution across true vs. predicted classes, helping visualize which categories were frequently confused.

These outputs are printed directly in the terminal upon running the scripts.

## References

- [mayuri0192/Image-classification](https://github.com/mayuri0192/Image-classification): Image Classification using SIFT, Bag of Words, KMeans, and SVM.
- [Akhilesh64/Image-Classification-using-SIFT](https://github.com/Akhilesh64/Image-Classification-using-SIFT): Image Classification using SIFT and SVM.
- [RoshanEraniyan/LBP-based-Image-Classification](https://github.com/RoshanEraniyan/LBP-based-Image-Classification): LBP-based Image Classification using SVM.
- [huangchuchuan/SVM-LBP-picture-classifier](https://github.com/huangchuchuan/SVM-LBP-picture-classifier): SVM-LBP Picture Classifier.
