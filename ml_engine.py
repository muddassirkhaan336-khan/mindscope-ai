"""ML engine for MindScope AI – the SAME feature pipeline used in training (see train_model.py)."""
import re
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

sia = SentimentIntensityAnalyzer()

URL = re.compile(r'https?://\S+')
IMG = re.compile(r'https?://\S+\.(?:jpg|jpeg|png|gif)\S*', re.I)
YT = re.compile(r'(?:youtube\.com|youtu\.be)', re.I)
EMO = re.compile(r"(?::\)|:\(|:D|;\)|:P|:p|:\/|xD|XD|<3|:-\)|:-\(|:\]|\^_\^)")
TYPES = ['infj', 'infp', 'intj', 'intp', 'enfj', 'enfp', 'entj', 'entp',
         'isfj', 'isfp', 'istj', 'istp', 'esfj', 'esfp', 'estj', 'estp']
TYPE_RE = re.compile(r'\b(?:' + '|'.join(TYPES) + r')s?\b', re.I)

POS = {'IE': 'Introvert', 'NS': 'Intuitive', 'TF': 'Thinking', 'JP': 'Judging'}
LETTERS = {'IE': ('I', 'E'), 'NS': ('N', 'S'), 'TF': ('T', 'F'), 'JP': ('J', 'P')}


def clean(p):
    p = URL.sub(' ', p)
    p = TYPE_RE.sub(' ', p)
    p = re.sub(r"[^A-Za-z\s']", ' ', p)
    return re.sub(r'\s+', ' ', p).strip().lower()


def add_post_features(long):
    long['clean'] = long.post.map(clean)
    long['sent'] = [sia.polarity_scores(URL.sub(' ', p))['compound'] for p in long.post]
    long['n_chars'] = long.post.str.len()
    long['n_words'] = long.post.str.split().str.len()
    long['n_q'] = long.post.str.count(r'\?')
    long['n_ex'] = long.post.str.count('!')
    long['n_ell'] = long.post.str.count(r'\.\.\.')
    long['n_url'] = long.post.map(lambda s: len(URL.findall(s)))
    long['n_yt'] = long.post.map(lambda s: len(YT.findall(s)))
    long['n_img'] = long.post.map(lambda s: len(IMG.findall(s)))
    long['n_emo'] = long.post.map(lambda s: len(EMO.findall(s)))
    long['n_caps'] = long.post.str.count(r'[A-Z]')
    long['n_alpha'] = long.post.str.count(r'[A-Za-z]')
    long['n_digit'] = long.post.str.count(r'\d')
    return long


def build_features(long):
    g = long.groupby('user_id')
    f = pd.DataFrame({
        'n_posts': g.size(),
        'avg_words_per_post': g.n_words.mean(),
        'avg_chars_per_post': g.n_chars.mean(),
        'std_post_length': g.n_chars.std().fillna(0),
        'questions_per_post': g.n_q.mean(),
        'exclaims_per_post': g.n_ex.mean(),
        'ellipsis_per_post': g.n_ell.mean(),
        'urls_per_post': g.n_url.mean(),
        'youtube_per_post': g.n_yt.mean(),
        'images_per_post': g.n_img.mean(),
        'emoticons_per_post': g.n_emo.mean(),
        'avg_sentiment': g.sent.mean(),
        'sentiment_std': g.sent.std().fillna(0),
        'pct_positive_posts': g.sent.apply(lambda s: (s > 0.05).mean()),
        'pct_negative_posts': g.sent.apply(lambda s: (s < -0.05).mean()),
    })
    f['caps_ratio'] = g.n_caps.sum() / g.n_alpha.sum().replace(0, 1)
    f['digit_ratio'] = g.n_digit.sum() / g.n_chars.sum()

    full = long.groupby('user_id').clean.apply(' '.join)
    tokens = full.str.split()
    f['total_words'] = tokens.str.len()
    f['lexical_diversity'] = tokens.map(lambda t: len(set(t)) / max(len(t), 1))
    f['avg_word_length'] = tokens.map(lambda t: np.mean([len(w) for w in t]) if t else 0)

    def ratio(words):
        ws = set(words)
        return tokens.map(lambda t: sum(w in ws for w in t) / max(len(t), 1))

    f['first_person_ratio'] = ratio(['i', 'me', 'my', 'mine', 'myself', "i'm", "i've", "i'll", "i'd"])
    f['we_ratio'] = ratio(['we', 'us', 'our', 'ours', 'ourselves'])
    f['you_ratio'] = ratio(['you', 'your', 'yours', 'yourself'])
    f['thinking_word_ratio'] = ratio(['think', 'thought', 'logic', 'logical', 'reason', 'analysis', 'rational', 'objective', 'fact', 'facts', 'true', 'false', 'because', 'therefore', 'argument'])
    f['feeling_word_ratio'] = ratio(['feel', 'feeling', 'feelings', 'love', 'heart', 'care', 'emotion', 'emotions', 'emotional', 'hurt', 'happy', 'sad', 'empathy', 'compassion', 'kind'])
    f['abstract_word_ratio'] = ratio(['idea', 'ideas', 'theory', 'possibility', 'possibilities', 'imagine', 'concept', 'meaning', 'abstract', 'future', 'potential', 'intuition', 'pattern', 'patterns', 'creative'])
    f['concrete_word_ratio'] = ratio(['today', 'yesterday', 'work', 'job', 'money', 'food', 'car', 'house', 'school', 'real', 'actual', 'practical', 'experience', 'details', 'specific'])
    f['social_word_ratio'] = ratio(['friend', 'friends', 'people', 'party', 'talk', 'together', 'group', 'social', 'fun', 'meet', 'everyone'])
    f['planning_word_ratio'] = ratio(['plan', 'schedule', 'organize', 'organized', 'deadline', 'list', 'goal', 'goals', 'decide', 'decision', 'finish', 'routine'])
    f['uncertainty_ratio'] = ratio(['maybe', 'perhaps', 'might', 'probably', 'possibly', 'guess', 'depends', 'unsure', 'seems'])
    f['intro_ratio'] = ratio(['alone', 'quiet', 'introvert', 'introverted', 'solitude', 'myself', 'shy', 'books', 'internal'])
    f['think_vs_feel'] = f.thinking_word_ratio / (f.thinking_word_ratio + f.feeling_word_ratio + 1e-9)
    return f.reset_index(), full


def load_model(path='mindscope_model.joblib'):
    import joblib
    return joblib.load(path)


def predict_from_posts(bundle, posts):
    """posts: list[str]. Returns (type_str, {dim: P(first letter)}, feature_row Series)."""
    posts = [p.strip() for p in posts if p and p.strip()]
    tmp = pd.DataFrame({'user_id': 0, 'post': posts})
    ft, txt = build_features(add_post_features(tmp))
    X = hstack([bundle['tfidf'].transform(txt),
                csr_matrix(bundle['scaler'].transform(ft[bundle['num_cols']]))]).tocsr()
    probs, out = {}, ''
    for d in POS:
        p = float(bundle['models'][d].predict_proba(X)[0, 1])
        probs[d] = p
        out += LETTERS[d][0] if p >= 0.5 else LETTERS[d][1]
    return out, probs, ft.iloc[0]
