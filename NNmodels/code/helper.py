import pandas as pd
import numpy as np
import random
import re
import json
import argparse
import string
import math
from tqdm import tqdm
from collections import defaultdict as ddict

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.extmath import safe_sparse_dot 
from scipy.special import expit as logistic_sigmoid

from sklearn.decomposition import PCA, FactorAnalysis, FastICA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score
from sklearn.preprocessing import StandardScaler


import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.enabled = True
    print(f"Seed set to {seed}")




### processing text and data ###
def process_text(text):
    text = str(text).lower()
    text = re.sub(
        f"[{re.escape(string.punctuation)}]", " ", text
    )
    text = " ".join(text.split())
    return text


def process_static_text(text, max_len=256):
    text = str(text).lower()

    text = re.sub(
        f"[{re.escape(string.punctuation)}]", " ", text
    )

    text = text.split()

    if len(text)< max_len:
        text = text + ['<PAD>'] * (max_len - len(text))
    else:
        text = text[:max_len]
    
    text = " ".join(text)
    return text



def fa_pathways(X, explained_variance_required=0.999):
    exp_var = 0.0
    k = 0

    scaler = StandardScaler()
    X_in = scaler.fit_transform(X)

    while exp_var < explained_variance_required and k < X.shape[1]:
        k += 1
        fa_k = FactorAnalysis(n_components=k).fit(X_in)
        fa_loadings = fa_k.components_.T
        total_var = X_in.var(axis=0).sum()

        var_exp = np.sum(fa_loadings ** 2, axis=0)
        prop_var_exp = var_exp / total_var
        exp_var = np.sum(prop_var_exp)

        if prop_var_exp[-1] == 0:
            k -= 1
            break

    fa = FactorAnalysis(n_components=k)

    print("Number of components: ", k)
    print("Explained variance: ", exp_var)

    pathways = fa.fit_transform(X_in)

    print("factor analysis components: ", fa.components_.shape)    

    fa_loadings = fa.components_.T
    total_var = X_in.var(axis=0).sum()

    var_exp = np.sum(fa_loadings ** 2, axis=0)
    prop_var_exp = var_exp / total_var

    return fa, pathways, fa.n_components, prop_var_exp, scaler
