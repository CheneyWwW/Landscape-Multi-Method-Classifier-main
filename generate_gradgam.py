# generate_gradcam.py
import argparse
import os
import torch
from PIL import Image
import numpy as np
import cv2
import matplotlib.pyplot as plt
from torchvision import transforms

# 从 transforms_config 中导入测试用的 transform 和自定义干扰类
from scripts.transforms_config import (
    test_transform_clean,
    test_transform_noise,
    test_transform_blur,
    test_transform_occlusion,
    test_transform_combined,
    NoiseTransform,
    BlurTransform,
    OcclusionTransform
)
from models.model_resnet18 import create_resnet18_model
from models.model_resnet50 import create_resnet50_model
from models.model_efficientnet_b0 import create_efficientnet_b0_model
from models.model_efficientnet_b1 import create_efficientnet_b1_model
from scripts.grad_cam import GradCAM


def infer_num_classes_from_checkpoint(cp_path: str) -> int:
    sd = torch.load(cp_path, map_location='cpu')
    for k, v in sd.items():
        k2 = k.replace("module.", "")  # 兼容 DataParallel 前缀
        if k2.endswith("fc.weight"):
            return v.size(0)
        if k2.endswith("classifier.weight") or k2.endswith("classifier.1.weight"):
            return v.size(0)
    raise ValueError("无法从 checkpoint 推断类别数，请手动指定 --num_classes")


def get_model(model_name: str, num_classes: int, checkpoint_path: str, device: torch.device):
    if model_name == "resnet18":
        model = create_resnet18_model(num_classes=num_classes, feature_extract=False)
    elif model_name == "resnet50":
        model = create_resnet50_model(num_classes=num_classes, feature_extract=False)
    elif model_name == "efficientnet_b0":
        model = create_efficientnet_b0_model(num_classes=num_classes, feature_extract=False)
    elif model_name == "efficientnet_b1":
        model = create_efficientnet_b1_model(num_classes=num_classes, feature_extract=False)
    else:
        raise ValueError(f"Unsupported model type: {model_name}")

    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    return model.to(device).eval()


def get_target_layer(model, model_name: str):
    if model_name == "resnet18":
        return model.layer4[-1].conv2
    elif model_name == "resnet50":
        return model.layer4[-1].conv3
    elif model_name == "efficientnet_b0":
        return model.features[-1][0]
    elif model_name == "efficientnet_b1":
        return model.features[-1][0]
    else:
        raise ValueError(f"Unsupported model type: {model_name}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate Grad-CAM heatmap for a single image using a trained model checkpoint"
    )
    parser.add_argument(
        "--image_path", type=str, required=True,
        help="Path to the single input image"
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True,
        help="Path to the model checkpoint (.pth)"
    )
    parser.add_argument(
        "--model", type=str, required=True,
        choices=["resnet18", "resnet50", "efficientnet_b0", "efficientnet_b1"],
        help="Model architecture name"
    )
    parser.add_argument(
        "--transform", type=str, default="clean",
        choices=["clean", "noise", "blur", "occlusion", "combined"],
        help="Which test transform to apply"
    )
    return parser.parse_args()


vis_basic = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
])


vis_distort = {
    "clean": vis_basic,
    "noise": transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        NoiseTransform(p=0.7),
    ]),
    "blur": transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        BlurTransform(radius=2, p=0.7),
    ]),
    "occlusion": transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        OcclusionTransform(max_occlusion_ratio=0.3, p=0.7),
    ]),
    "combined": transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        NoiseTransform(p=0.5),
        BlurTransform(radius=1, p=0.5),
        OcclusionTransform(max_occlusion_ratio=0.2, p=0.5),
    ]),
}


def main():
    args = parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    
    if not os.path.isfile(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    num_classes = infer_num_classes_from_checkpoint(args.checkpoint)

    
    model = get_model(args.model, num_classes, args.checkpoint, device)
    target_layer = get_target_layer(model, args.model)
    for p in target_layer.parameters():
        p.requires_grad = True
    grad_cam = GradCAM(model, target_layer)

    
    img = Image.open(args.image_path).convert("RGB")

   
    img_distorted = vis_distort[args.transform](img)
    img_np = np.array(img_distorted).astype(np.float32) / 255.0

    
    transform_map = {
        "clean": test_transform_clean,
        "noise": test_transform_noise,
        "blur": test_transform_blur,
        "occlusion": test_transform_occlusion,
        "combined": test_transform_combined
    }
    x = transform_map[args.transform](img).unsqueeze(0).to(device)

    
    cam_tensor = grad_cam(x)[0, 0]
    cam = cam_tensor.detach().cpu().numpy()

    
    heatmap = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB) / 255.0

    overlay = heatmap * 0.5 + img_np * 0.5

   
    plt.figure(figsize=(6, 6))
    plt.axis('off')
    plt.imshow(overlay)

    save_name = f"{args.model}_gradcam_{os.path.basename(args.image_path)}"
    plt.savefig(save_name, bbox_inches='tight', pad_inches=0)
    print("Grad-CAM saved to", save_name)


if __name__ == "__main__":
    main()