import argparse
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm 

from scripts.dataset_utils import load_and_split_dataset, CustomImageDataset
from scripts.transforms_config import train_transform, test_transform_clean
from models.model_resnet18 import create_resnet18_model
from models.model_resnet50 import create_resnet50_model
from models.model_efficientnet_b0 import create_efficientnet_b0_model
from models.model_efficientnet_b1 import create_efficientnet_b1_model

def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a model (ResNet-50 or EfficientNet-B0) with a specified dataset."
    )
    parser.add_argument(
        "--dataset_path", type=str, required=True,
        help="Dataset directory path, one folder for each category"
    )
    parser.add_argument(
        "--model", type=str, default="resnet50",
        choices=["resnet18", "resnet50", "efficientnet_b0", "efficientnet_b1"],
        help="Pre-trained model type selected: resnet18 or resnet50 or efficientnet_b0 or efficientnet_b1"
    )
    parser.add_argument(
        "--batch_size", type=int, default=32,
        help="Batch size default is 32"
    )
    parser.add_argument(
        "--epochs", type=int, default=15,
        help="Number of training epochs default is 15"
    )
    parser.add_argument(
        "--sample_ratio", type=float, default=1.0,
        help="Sampling ratio (default is 1.0, which means using all data)"
    )
    parser.add_argument(
        "--test_size", type=float, default=0.2,
        help="Test set ratio (default is 0.2)"
    )
    parser.add_argument(
        "--fine_tune", action="store_true",
        help="Setting this parameter means fine-tuning the entire network (without freezing the layers), otherwise only fine-tuning the classifier."
    )
    return parser.parse_args()

def main():
    args = parse_args()
    start_time = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Use Device:", device)
    print("Dataset path:", args.dataset_path)
    print("Selected Model:", args.model)

    (train_images, train_labels), (test_images, test_labels), classes = load_and_split_dataset(
        dataset_path=args.dataset_path,
        test_size=args.test_size,
        sample_ratio=args.sample_ratio
    )
    print("Total number of categories:", len(classes))
    print("Total number of train samples:", len(train_images), "Total number of test samples:", len(test_images))


    train_dataset = CustomImageDataset(train_images, train_labels, transform=train_transform)
    test_dataset = CustomImageDataset(test_images, test_labels, transform=test_transform_clean)


    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)


    # If fine_tune is True, feature_extract is False, which means that the layer is not frozen.
    feature_extract = not args.fine_tune
    if args.model == "resnet18":
        model_ft = create_resnet18_model(num_classes=len(classes), feature_extract=feature_extract)
        optimizer_params = model_ft.fc.parameters() if feature_extract else model_ft.parameters()
    elif args.model == "resnet50":
        model_ft = create_resnet50_model(num_classes=len(classes), feature_extract=feature_extract)
        optimizer_params = model_ft.fc.parameters() if feature_extract else model_ft.parameters()
    elif args.model == "efficientnet_b0":
        model_ft = create_efficientnet_b0_model(num_classes=len(classes), feature_extract=feature_extract)
        optimizer_params = model_ft.classifier.parameters() if feature_extract else model_ft.parameters()
    elif args.model == "efficientnet_b1":
        model_ft = create_efficientnet_b1_model(num_classes=len(classes), feature_extract=feature_extract)
        optimizer_params = model_ft.classifier.parameters() if feature_extract else model_ft.parameters()
    else:
        raise ValueError("Unsupported model type: " + args.model)
    
    model_ft = model_ft.to(device)

    # Define loss function, optimizer and learning rate scheduler
    criterion = nn.CrossEntropyLoss()
    optimizer_ft = optim.SGD(optimizer_params, lr=0.001, momentum=0.9)
    scheduler = optim.lr_scheduler.StepLR(optimizer_ft, step_size=7, gamma=0.1)

    num_epochs = args.epochs
    best_acc = 0.0
    best_model_wts = None

    for epoch in range(num_epochs):
        print(f"Epoch {epoch+1}/{num_epochs}")
        print("-" * 20)

        #  tqdm 
        model_ft.train()
        running_loss = 0.0
        running_corrects = 0
        total_train = 0

        for inputs, labels in tqdm(train_loader, desc=f"Training Epoch {epoch+1}", ncols=80):
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer_ft.zero_grad()
            outputs = model_ft(inputs)
            _, preds = torch.max(outputs, 1)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer_ft.step()

            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)
            total_train += labels.size(0)

        scheduler.step()
        epoch_loss = running_loss / total_train
        epoch_acc = running_corrects.double() / total_train
        print(f"Train Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")

        #  tqdm 
        model_ft.eval()
        running_corrects_val = 0
        total_val = 0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for inputs, labels in tqdm(test_loader, desc=f"Testing Epoch {epoch+1}", ncols=80):
                inputs = inputs.to(device)
                labels = labels.to(device)

                outputs = model_ft(inputs)
                _, preds = torch.max(outputs, 1)

                running_corrects_val += torch.sum(preds == labels.data)
                total_val += labels.size(0)

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        test_acc = running_corrects_val.double() / total_val
        print(f"Test Acc: {test_acc:.4f}\n")

        
        if test_acc > best_acc:
            best_acc = test_acc
            best_model_wts = model_ft.state_dict()

    if best_model_wts is not None:
        model_ft.load_state_dict(best_model_wts)
        save_filename = f"{args.model}_landscape_best.pth"
        torch.save(model_ft.state_dict(), save_filename)
        print("The best model has been saved.")
        

    end_time = time.time()
    total_seconds = end_time - start_time

    print(f"Total training time: {total_seconds:.2f}s")


if __name__ == "__main__":
    main()
