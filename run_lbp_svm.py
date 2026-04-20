import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

from configs.config import *
from utils.preprocess import load_and_split_dataset
from utils.lbp import extract_lbp_features
from utils.evaluation import evaluate_model

def main():
    (tr_imgs, tr_lbls), (te_imgs, te_lbls), classes = load_and_split_dataset(
        DATASET_PATH, TEST_SIZE, SAMPLE_RATIO, resize_dim=RESIZE_DIM)
    for R in LBP_RADIUS_LIST:
        print(f"\n--- LBP+SVM: R={R} ---")
        Xtr = extract_lbp_features(tr_imgs, RESIZE_DIM, LBP_NUM_POINTS, R)
        Xte = extract_lbp_features(te_imgs, RESIZE_DIM, LBP_NUM_POINTS, R)
        scaler = StandardScaler().fit(Xtr)
        Xtr, Xte = scaler.transform(Xtr), scaler.transform(Xte)
        clf = SVC(kernel='linear', random_state=RANDOM_STATE).fit(Xtr, tr_lbls)
        y_pred = clf.predict(Xte)
        evaluate_model(te_lbls, y_pred, classes)

if __name__ == "__main__":
    main()
