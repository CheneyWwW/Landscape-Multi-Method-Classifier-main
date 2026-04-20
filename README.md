# CS Project

In this repo, we are exploring Aerial Landscape Images datasets.  Two deep learning architecture (ResNet, EfficientNet) and [**two traditional computer vision pipelines**](./README(S&L).md) are used to classifiy the different Landscape Images. This repository provides scripts to train and test image classification models (ResNet-18, ResNet-50, EfficientNet-B0, EfficientNet-B1) on an [**aerial landscape dataset**](https://www.kaggle.com/datasets/ankit1743/skyview-an-aerial-landscape-dataset). It also includes Grad-CAM heatmap generation and options to evaluate model robustness under various image corruptions (noise, blur, occlusion). 

## Requirements  
- matplotlib 3.9.2
- numpy 1.26.4
- OpenCV 4.10.0
- pillow 11.1.0
- Pytorch 2.5.1
- pytorch-cuda 12.1
- scikit-learn 1.6.1
- tqdm 4.67.1
- Python 3.9.0

### Conda install Pytorch 
<pre><code> conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia</code></pre>

## Model Description  

There are four CNN models evaluated in this study:

- [**ResNet18**](https://pytorch.org/vision/main/models/generated/torchvision.models.resnet18.html): an 18‑layer residual network built with basic residual blocks (each block contains two 3×3 convolutional layers and a skip connection), totaling 11.7 M parameters.  
- [**ResNet50**](https://pytorch.org/vision/main/models/generated/torchvision.models.resnet50.html): a 50‑layer residual network built with bottleneck residual blocks (each block contains a 1×1, 3×3, then 1×1 convolutional layers and a skip connection), totaling 25.6 M parameters.  
- [**EfficientNet_b0**](https://pytorch.org/vision/main/models/generated/torchvision.models.efficientnet_b0.html): a compound‑scaled model that balances network width, depth and input resolution using MBConv blocks, totaling 5.3 M parameters.  
- [**EfficientNet_b1**](https://pytorch.org/vision/main/models/generated/torchvision.models.efficientnet_b1.html): the next larger EfficientNet variant with increased width and depth compared to B0, totaling 7.8 M parameters.  

The performance of these models is listed below:

| Model             | Parameters | Augmentation (Random Horizontal Flips) | Freeze Acc. | Unfreeze Acc. | Training Time (s) | Test Time (s) |
|:-----------------:|:----------:|:--------------------------------------:|:-----------:|:-------------:|:-----------------:|:-------------:|
| ResNet18          |   11.7 M   |                  ✅                    |     91 %    |      98 %     |      441.57       |     15.46     |
| ResNet50          |   25.6 M   |                  ✅                    |     92 %    |      99 %     |      701.95       |     17.15     |
| EfficientNet_b0   |    5.3 M   |                  ✅                    |     83 %    |      98 %     |      527.87       |     16.30     |
| EfficientNet_b1   |    7.8 M   |                  ✅                    |     72 %    |      95 %     |      629.49       |     16.97     |

HINT: 
- the training and test time are benchmarked using a RTX-3070Ti GPU. Training time is the total time of all epochs.
- Freeze Acc.: The classification accuracy on the test set when the backbone network is frozen and only the classification head is trained.
- Unfreeze Acc.: Unfreeze the backbone network and the classification accuracy on the test set after end-to-end fine-tuning

The classification Accuracy of Models under Various Interference Conditions is list below:

| Model           | Test Set with no Interference | Noise (medium noise) | Blur | Occlusion | Combined Interference |
|:---------------:|:-----------------------------:|:--------------------:|:----:|:---------:|:---------------------:|
| ResNet18        |             98%               |         89%          | 93%  |    92%    |          90%         |
| ResNet50        |             99%               |         96%          | 95%  |    97%    |          96%         |
| EfficientNet_b0 |             98%               |         37%          | 90%  |    97%    |          74%         |
| EfficientNet_b1 |             96%               |         39%          | 92%  |    92%    |          72%         |

## Usage  

### Train a model on your dataset:
<pre>
python train.py --dataset_path /path/to/Aerial_Landscapes \ 
                --model resnet50 \
                --batch_size 32 \
                --epochs 15 \
                [--fine_tune] \
                [--sample_ratio 1.0] \
                [--test_size 0.2]
</pre>

- `--model`: choose one of resnet18, resnet50, efficientnet_b0, efficientnet_b1.

- `--fine_tune`: include this flag to unfreeze all layers (full fine-tuning). Omit to freeze backbone and only train classifier.

- `--sample_ratio`: fraction of data to sample for speed/experiments.

- `--test_size`: proportion of data held out as validation during training.

After training, the best model weights will be saved as model_landscape_best.pth and total training time will be printed.

### Test a model on your dataset:
<pre>
python test.py --dataset_path /path/to/Aerial_Landscapes \
                --model resnet50 \
                --batch_size 32 \
                [--test_size 0.2] 
</pre>

### Generate Grad-Cam attention maps:
<pre>
python generate_gradgam.py --image_path /path/to/image.jpg \
                --model resnet50 \
                --checkpoint model_landscape_best.pth \
                [--transform clean|noise|blur|occlusion|combined]
</pre>
- `--transform`: apply corruption to test images:
  - `clean`: no corruption
  - `noise`: add Gaussian noise
  - `blur`: apply Gaussian blur
  - `occlusion`: add random occlusion
  - `combined`: all of the above

### Outputs:

- Classification report and confusion matrix on test set.

- Generate and saved Grad-CAM overlay image named model_gradcam_image_name.jpg





## Reference
- [**ResNet18**](https://pytorch.org/vision/main/models/generated/torchvision.models.resnet18.html)
- [**ResNet50**](https://pytorch.org/vision/main/models/generated/torchvision.models.resnet50.html)
- [**EfficientNet_b0**](https://pytorch.org/vision/main/models/generated/torchvision.models.efficientnet_b0.html)
- [**EfficientNet_b1**](https://pytorch.org/vision/main/models/generated/torchvision.models.efficientnet_b1.html)
- [**Deep Residual Learning for Image Recognition**](https://arxiv.org/abs/1512.03385)
- [**EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks**](https://arxiv.org/abs/1905.11946)
- The pre-trained model and weights are all referenced from pytorch


## Flowchart
```mermaid
flowchart TB
  %% Input
  Input["Input: Trajectory & Context Features"]

  %% Prediction Module
  subgraph Prediction Module
    Transformer["Multi-Head Attention (Transformer)"]
    BiLSTM["Bidirectional LSTM"]
  end

  %% Risk-Aware Planning Module
  subgraph Risk-Aware Planning Module
    MLP["Risk Vector Fusion (MLP)"]
    MPC["MPC Optimizer"]
  end

  %% Domain Adaptation Module
  subgraph Domain Adaptation Module
    FE["Feature Extractor"]
    GRL["Gradient Reversal Layer 
    (GRL)"]
    DD["Domain Discriminator"]
  end

  %% Connections
  Input --> Transformer
  Transformer --> BiLSTM
  BiLSTM --> MLP
  MLP --> MPC
  BiLSTM --> FE
  FE --> GRL
  GRL --> DD
