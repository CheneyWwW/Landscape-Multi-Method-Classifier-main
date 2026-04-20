# sift_feature_bow.py
import cv2
import numpy as np
from sklearn.cluster import KMeans

def extract_sift_bow_descriptors(images, resize_dim=None):
    sift = cv2.SIFT_create()
    descriptors_list = []
    
    for img in images:
        if resize_dim is not None:
            img = cv2.resize(img, resize_dim)
       
        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
     
        channels = cv2.split(rgb_img)
        img_descriptors = []
        
        for ch in channels:
            keypoints, desc = sift.detectAndCompute(ch, None)
            if desc is not None:
                img_descriptors.append(desc)
        
        if img_descriptors:
            final_desc = np.vstack(img_descriptors)
        else:
            final_desc = np.array([], dtype=np.float32).reshape(0, 128)
        descriptors_list.append(final_desc)
    
    return descriptors_list

def create_visual_vocabulary(descriptors_list, k=100, random_state=42):

   
    valid_desc = [desc for desc in descriptors_list if desc.shape[0] > 0]
    if not valid_desc:
        raise ValueError("None")
    
    all_descriptors = np.vstack(valid_desc)
    kmeans = KMeans(n_clusters=k, random_state=random_state)
    kmeans.fit(all_descriptors)
    return kmeans

def extract_bow_features(descriptors_list, kmeans):
    
    k = kmeans.n_clusters
    features = []
    
    for desc in descriptors_list:
        if desc.shape[0] == 0:
            hist = np.zeros(k, dtype=np.float32)
        else:
            cluster_labels = kmeans.predict(desc)
            hist, _ = np.histogram(cluster_labels, bins=np.arange(k+1))
            hist = hist.astype(np.float32)
            hist /= (hist.sum() + 1e-7)
        features.append(hist)
    
    return features