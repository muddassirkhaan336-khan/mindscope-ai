"""Re-train the MBTI text model on YOUR machine so it matches your scikit-learn version.
Usage:  python train_model.py mbti_1.csv
Creates mindscope_model.joblib (used by the 'AI Text Analyzer' tab)."""
import sys
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from ml_engine import add_post_features, build_features, POS


def main(path, limit=None):
    df = pd.read_csv(path)
    if limit:
        df = df.sample(limit, random_state=42).reset_index(drop=True)
    df['user_id'] = np.arange(len(df))
    long = df.assign(post=df.posts.str.split(r'\|\|\|')).explode('post').drop(columns='posts').reset_index(drop=True)
    long['post'] = long.post.str.strip()
    long = long[long.post.str.len() > 0].reset_index(drop=True)
    print('Building features for', len(long), 'posts ...')
    f, full = build_features(add_post_features(long))
    f['type'] = df.set_index('user_id').type.reindex(f.user_id).values
    num_cols = [c for c in f.columns if c not in ['user_id', 'type']]

    tfidf = TfidfVectorizer(stop_words='english', max_features=30000, ngram_range=(1, 2), min_df=3, sublinear_tf=True)
    sc = StandardScaler()
    X = hstack([tfidf.fit_transform(full), csr_matrix(sc.fit_transform(f[num_cols]))]).tocsr()

    targets = {'IE': f.type.str[0] == 'I', 'NS': f.type.str[1] == 'N', 'TF': f.type.str[2] == 'T', 'JP': f.type.str[3] == 'J'}
    models = {d: LogisticRegression(C=0.5, max_iter=2000, class_weight='balanced').fit(X, y.astype(int).values)
              for d, y in targets.items()}
    joblib.dump({'tfidf': tfidf, 'scaler': sc, 'models': models, 'num_cols': num_cols}, 'mindscope_model.joblib')
    print('Saved mindscope_model.joblib')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'mbti_1.csv', int(sys.argv[2]) if len(sys.argv) > 2 else None)
