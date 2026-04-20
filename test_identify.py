# test.py

import argparse
import time
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix

from scripts.dataset_utils import load_and_split_dataset, CustomImageDataset
from models.model_resnet18 import create_resnet18_model
from models.model_resnet50 import create_resnet50_model
from models.model_efficientnet_b0 import create_efficientnet_b0_model
from models.model_efficientnet_b1 import create_efficientnet_b1_model
from scripts.transforms_config import test_transform_clean, test_transform_noise, test_transform_blur, test_transform_occlusion, test_transform_combined
from scripts.grad_cam import GradCAM, show_cam_on_image

import cv2
import numpy as np
import matplotlib.pyplot as plt
from torchvision.transforms import ToPILImage

def parse_args():
    parser = argparse.ArgumentParser(
        description="Test a trained model and generate Grad-CAM heatmap"
    )
    parser.add_argument(
        "--dataset_path", type=str, required=True,
        help="Dataset directory path, one folder for each category"
    )
    parser.add_argument(
        "--model", type=str, default="resnet50",
        choices=["resnet18", "resnet50", "efficientnet_b0","efficientnet_b1"],
        help="Pre-trained model type selected: resnet18 or resnet50 or efficientnet_b0 or efficientnet_b1"
    )
    parser.add_argument(
        "--batch_size", type=int, default=32,
        help="Batch size default is 32"
    )
    parser.add_argument(
        "--test_size", type=float, default=0.2,
        help="Test set ratio default is 0.2"
    )
    parser.add_argument(
        "--corruption", type=str, default="clean",
        choices=["clean", "noise", "blur", "occlusion", "combined"],
        help="Choose corruption type for test images: clean, noise, blur, occlusion, or combined"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Use Device:", device)
    print("Dataset path:", args.dataset_path)
    print("Selected Model:", args.model)
    
    # 根据用户选择的 corruption 参数选择测试变换
    if args.corruption == "clean":
        test_transform = test_transform_clean
    elif args.corruption == "noise":
        test_transform = test_transform_noise
    elif args.corruption == "blur":
        test_transform = test_transform_blur
    elif args.corruption == "occlusion":
        test_transform = test_transform_occlusion
    elif args.corruption == "combined":
        test_transform = test_transform_combined
    else:
        raise ValueError("Unsupported corruption type: " + args.corruption)

    # Divide the data set only the test set is needed here
    (_, _), (test_images, test_labels), classes = load_and_split_dataset(
        dataset_path=args.dataset_path,
        test_size=args.test_size,
        sample_ratio=1.0
    )
    print("Total number of categories:", len(classes))
    print("Total number of test samples:", len(test_images))

    # Dataset & DataLoader
    test_dataset = CustomImageDataset(test_images, test_labels, transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)

    # Create the corresponding model according to the parameter selection
    if args.model == "resnet18":
        model = create_resnet18_model(num_classes=len(classes), feature_extract=True)
    elif args.model == "resnet50":
        model = create_resnet50_model(num_classes=len(classes), feature_extract=True)
    elif args.model == "efficientnet_b0":
        model = create_efficientnet_b0_model(num_classes=len(classes), feature_extract=True)
    elif args.model == "efficientnet_b1":
        model = create_efficientnet_b1_model(num_classes=len(classes), feature_extract=True)
    else:
        raise ValueError("Unsupported model type: " + args.model)

    model = model.to(device)

    # Load the best model weights
    checkpoint_path = f"{args.model}_landscape_best.pth"
    print("Loading checkpoint:", checkpoint_path)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    # -------------------- test model --------------------
    wrong_samples = []
    start_idx = 0
    test_start = time.time()
    all_preds, all_labels = [], []
    with torch.no_grad():
      for inputs, labels in test_loader:
          batch_size = labels.size(0)
          inputs = inputs.to(device)
          labels = labels.to(device)
          outputs = model(inputs)
          _, preds = torch.max(outputs, 1)

          
          for i in range(batch_size):
              true = labels[i].item()
              pred = preds[i].item()
              if true != pred:
                  
                  img_path = test_images[start_idx + i]
                  wrong_samples.append((img_path, classes[true], classes[pred]))

          
          all_preds.extend(preds.cpu().numpy())
          all_labels.extend(labels.cpu().numpy())

          start_idx += batch_size
            
    test_end = time.time()              
    total_test_time = test_end - test_start
    print(f"Total time spent in the testing phase: {total_test_time:.2f} seconds")
    
    print(f"\nA total of {len(wrong_samples)} images were misclassified:")
    for img_path, true_cls, pred_cls in wrong_samples:
        print(f"{img_path}  ⇒ truth: {true_cls}, prediction: {pred_cls}")

    print("=============================================================")


if __name__ == "__main__":
    main()
