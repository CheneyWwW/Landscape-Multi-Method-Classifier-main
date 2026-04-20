import itertools, numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

from configs.config import *
from utils.preprocess import load_and_split_dataset
from utils.bow import extract_sift_bow_descriptors, create_visual_vocabulary, extract_bow_features
from utils.evaluation import evaluate_model

def main():
    for k in K_VISUAL_WORDS_LIST:
        print(f"\n--- SIFT+SVM: k={k} ---")
        (tr_imgs, tr_lbls), (te_imgs, te_lbls), classes = load_and_split_dataset(
            DATASET_PATH, TEST_SIZE, SAMPLE_RATIO, resize_dim=RESIZE_DIM)
        tr_desc = extract_sift_bow_descriptors(tr_imgs, RESIZE_DIM)
        te_desc = extract_sift_bow_descriptors(te_imgs, RESIZE_DIM)
        kmeans = create_visual_vocabulary(tr_desc, k=k, random_state=RANDOM_STATE)
        Xtr = extract_bow_features(tr_desc, kmeans)
        Xte = extract_bow_features(te_desc, kmeans)
        scaler = StandardScaler().fit(Xtr)
        Xtr, Xte = scaler.transform(Xtr), scaler.transform(Xte)
        clf = SVC(kernel='linear', random_state=RANDOM_STATE).fit(Xtr, tr_lbls)
        y_pred = clf.predict(Xte)
        evaluate_model(te_lbls, y_pred, classes)

if __name__ == "__main__":
    main()
