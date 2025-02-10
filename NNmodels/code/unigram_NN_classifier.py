import pandas as pd
import numpy as np
import random
import re
import json
import argparse
import string
from tqdm import tqdm

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.extmath import safe_sparse_dot 
from scipy.special import expit as logistic_sigmoid


def process_text(text):
    text = str(text).lower()
    text = re.sub(
        f"[{re.escape(string.punctuation)}]", " ", text
    )
    text = " ".join(text.split())
    return text


def get_activations(model, X):
    """
    Efficiently extracts activations for each hidden layer and the output layer.
    :param model: Trained MLPClassifier
    :param X: Input sample or batch (numpy array)
    :return: A list of activations for each layer
    """
    
    activations_list = []
    activation      = X
    # Forward propagate
    # hidden_activation = np.tanh()
    for i in range(model.n_layers_ - 1):
        activation = safe_sparse_dot(activation, model.coefs_[i])
        activation += model.intercepts_[i]

        activations_list.append(activation)

        print(f"Layer {i} activation shape: {activation.shape}")

        if i != model.n_layers_ - 2:

            if model.activation == 'relu':
                activation = np.maximum(0, activation)
            elif model.activation == 'tanh':
                activation = np.tanh(activation)

            activations_list.append(activation)

    # output_activation = ACTIVATIONS[self.out_activation_]

    if model.out_activation_ == 'softmax':
        output_activation = nn_clf.predict_proba(X)
    elif model.out_activation_ == 'logistic':
        output_activation = logistic_sigmoid(activation)
    
    # activations_list.append(output_activation)

    return activations_list
        

def write_unigram_attributes_to_test_file(test, vec, y_nn_preds):

    ### using the vectorizer to create a bag of unigrams to facilitate text classification ####

    vocab       = vec.get_feature_names_out()

    test_feats  = vec.transform(test.clean_text)

    test_feats  = test_feats.toarray()

    test_feats  = np.where(test_feats > 0, 1, 0)
    # update test_feats if the feature is only 1 or 0 for unigram matching

    ### creating the attribute dataframe ####

    is_pittsburgh   = pd.Series([1 if c == "Pittsburgh" else 0 for c in test['city']])
    is_charlotte    = pd.Series([1 if c == "Charlotte" else 0 for c in test['city']])
    is_cleveland    = pd.Series([1 if c == "Cleveland" else 0 for c in test['city']])
    is_phoenix      = pd.Series([1 if c == "Phoenix" else 0 for c in test['city']])

    is_useful       = pd.Series([1 if v > 0 else 0 for v in test['useful']])
    is_funny        = pd.Series([1 if v > 0 else 0 for v in test['funny']])
    is_cool         = pd.Series([1 if v > 0 else 0 for v in test['cool']])

    is_grade_A      = pd.Series([1 if v == 'A' else 0 for v in test['holc_grade']])
    is_grade_D      = pd.Series([1 if v == 'D' else 0 for v in test['holc_grade']])

    preds           = pd.Series([1 if v == 'positive' else 0 for v in y_nn_preds])
    is_positive     = pd.Series([1 if v == 'positive' else 0 for v in test['rating']])

    attribute_df                    = pd.DataFrame()

    attribute_df['text']            = test['clean_text']
    attribute_df['is_pittsburgh']   = is_pittsburgh
    attribute_df['is_charlotte']    = is_charlotte
    attribute_df['is_cleveland']    = is_cleveland
    attribute_df['is_phoenix']      = is_phoenix
    attribute_df['is_useful']       = is_useful
    attribute_df['is_funny']        = is_funny
    attribute_df['is_cool']         = is_cool
    attribute_df['is_grade_A']      = is_grade_A
    attribute_df['is_grade_D']      = is_grade_D
    attribute_df['is_positive']     = is_positive
    attribute_df['predict_positive'] = preds

    positive_keywords = [
        "amazing", "beautiful", "brilliant", "excellent", "fantastic", 
        "friendly", "great", "happy", "inspiring", "joyful", 
        "kind", "loving", "outstanding", "pleasant", "remarkable", 
        "superb", "thoughtful", "uplifting", "wonderful", "satisfying"
    ]

    negative_keywords = [
        "awful", "bad", "bitter", "cruel", "damaging", 
        "disappointing", "frustrating", "horrible", "hateful", "incompetent", 
        "lousy", "miserable", "nasty", "painful", "regretful", 
        "sad", "terrible", "unpleasant", "useless", "wicked"
    ]

    pos_arr, neg_arr = [], []
    for idx, row in test.iterrows():
        pos_flag = 0
        neg_flag = 0

        for kw in positive_keywords:
            if kw in row['clean_text']:
                pos_flag = 1
                break
        
        for kw in negative_keywords:
            if kw in row['clean_text']:
                neg_flag = 1
                break
        
        pos_arr.append(pos_flag)
        neg_arr.append(neg_flag)

    attribute_df['positive_keyword'] = pos_arr
    attribute_df['negative_keyword'] = neg_arr

    # attribute_df.to_csv('yelp_review.attributes.with-text.csv', index=False)

    for word_idx, word in enumerate(vocab):
        unigram_flag = []
        for i in range(len(test_feats)):
            unigram_flag.append(test_feats[i][word_idx])
        attribute_df[word] = unigram_flag
            

    attribute_df.to_csv(f'../results/yelp_review.attributes.with-unigram.csv', index=False)



def train_models(args):

    #### Loading and preprocessing data #####
    train_df                = pd.read_csv('../data/yelp_review_train.csv')
    test_df                 = pd.read_csv('../data/yelp_review_test.csv')

    train_df["clean_text"]  = train_df.text.map(process_text)
    test_df["clean_text"]   = test_df.text.map(process_text)

    ### Vectorization to create a bag of unigrams to facilitate text classification ####

    vec = CountVectorizer(ngram_range=(1,1), stop_words="english", max_features=1000)

    X_train                 = vec.fit_transform(train_df.clean_text)
    X_test                  = vec.transform(test_df.clean_text)

    y_train                 = train_df.rating
    y_test                  = test_df.rating

    #### Defining the Model complexity ####

    if args.complexity      == 'simple':
        nn_clf = MLPClassifier(hidden_layer_sizes=(6,6), max_iter=100, activation='relu')
    elif args.complexity    == 'complex':
        nn_clf = MLPClassifier(hidden_layer_sizes=(64,64), max_iter=100, activation='relu')
    
    #### Training the model ####

    nn_clf.fit(X_train, y_train)

    #### Evaluating the model on the test set ####

    y_nn_preds = nn_clf.predict(X_test)

    print(classification_report(y_test, y_nn_preds))

    #### Getting the activations ####

    activations_list = get_activations(nn_clf, X_test)

    all_acts         = np.concatenate((activations_list[0], activations_list[1]), axis=1)

    act_dict         = {'hidden' : [[float(v) for v in a] for a in all_acts]}

    #### Saving the activations ####

    with open(f'../results/yelp_NN_activations_{args.complexity}.json', 'w') as f:
        json.dump(act_dict, f, indent=4)


    ### Create the unigram attributes and save to file ####

    write_unigram_attributes_to_test_file(test_df, vec, y_nn_preds)









if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--seed',        type=int,    default=42)
    parser.add_argument('--model',       type=str,    default='mlp')
    parser.add_argument('--complexity',  type=str,    default='simple')
    parser.add_argument('--step',        type=str,    default = 'train', help = 'Action to perform', required = True)
    

    args = parser.parse_args()

    if args.step == 'train':

        random.seed(args.seed)
        np.random.seed(args.seed)

        train_models(args)
    