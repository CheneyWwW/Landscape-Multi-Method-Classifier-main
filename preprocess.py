# sift_preprocess.py
import os
import random
import cv2

def load_and_split_dataset(dataset_path, test_size, sample_ratio, resize_dim=None):

   
    classes = [
        d for d in sorted(os.listdir(dataset_path))
        if os.path.isdir(os.path.join(dataset_path, d))
    ]
    
    train_images, train_labels = [], []
    test_images, test_labels = [], []
    
   
    for class_id, class_name in enumerate(classes):
        class_folder = os.path.join(dataset_path, class_name)
       
        image_files = [
            f for f in os.listdir(class_folder)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ]
      
        random.shuffle(image_files)
     
        sample_count = int(len(image_files) * sample_ratio)
        sampled_files = image_files[:sample_count]
        
      
        split_idx = int(len(sampled_files) * test_size)
        test_files = sampled_files[:split_idx]
        train_files = sampled_files[split_idx:]
        
    
        for filename in test_files:
            img_path = os.path.join(class_folder, filename)
            img = cv2.imread(img_path)
            if img is None:
                continue
            if resize_dim is not None:
                img = cv2.resize(img, resize_dim)
            test_images.append(img)
            test_labels.append(class_id)
        
     
        for filename in train_files:
            img_path = os.path.join(class_folder, filename)
            img = cv2.imread(img_path)
            if img is None:
                continue
            if resize_dim is not None:
                img = cv2.resize(img, resize_dim)
            train_images.append(img)
            train_labels.append(class_id)
    
    return (train_images, train_labels), (test_images, test_labels), classes