import os
import pickle
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score


DATA_PATH = './data/keypoints.csv'
SAVE_PATH = './checkpoint/svm_keypoints.pkl'

if __name__ == '__main__':
    df = pd.read_csv(DATA_PATH)
    X  = df.drop('label', axis=1).values.astype(np.float32)
    y  = df['label'].values
    print(f'[data] {len(df)} | class: {sorted(set(y))}')

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    print('[Training] SVM (RBF kernel)...')
    clf = SVC(kernel='rbf', C=10, gamma='scale', probability=True)
    clf.fit(X_train, y_train)


    y_pred = clf.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    print(f'\n[Test Acc] {acc:.4%}')
    print(classification_report(y_test, y_pred))

    os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
    with open(SAVE_PATH, 'wb') as f:
        pickle.dump({'clf': clf, 'scaler': scaler}, f)
    print(f'[Save] {SAVE_PATH}')
