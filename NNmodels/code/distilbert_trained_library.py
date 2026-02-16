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
from scipy.stats import pearsonr, spearmanr

import seaborn as sns
from matplotlib import pyplot as plt
sns.set(style="whitegrid")

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import transformers
from transformers import AutoTokenizer, AutoModel

from helper import *
from dataloader import *

import shap


class BERTClassifier(torch.nn.Module):
    def __init__(self, args):
        super(BERTClassifier, self).__init__()
        self.model = AutoModel.from_pretrained(args.model_name)

        for param in self.model.parameters():
            param.requires_grad = True

        self.args = args

        self.classifier     = nn.Sequential(
            nn.Linear(self.args.emb_dim, self.args.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.args.hidden_dim, self.args.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.args.hidden_dim, 2),
        )

    def forward(self, input_ids, attention_mask):

        # gives the last hidden states of the model output
        output_dict     = self.model(input_ids=input_ids, attention_mask=attention_mask, return_dict=True, output_attentions=True)

        # based on how we want to obtain the sentence representation, we either take the [CLS] token or the max pooling of the last hidden states
        output_embs         = output_dict.last_hidden_state

        output_attentions   = torch.stack(output_dict.attentions)
        avg_attention       = output_attentions.mean(dim=2).mean(dim=0) # average the attentions across all layers and heads 

        # avg_attention_cls   = avg_attention[:, 0, :].mean(dim=1)

        cls_token_attention = avg_attention[:, 0, :]


        if self.args.sent_rep == 'cls':
            hidden_state    = output_embs[:, 0, :]  # [CLS] token
        elif self.args.sent_rep == 'max':
            hidden_state    = torch.max(output_embs, dim=1).values  # max pooling
        
        # import pdb; pdb.set_trace()

        logits          = self.classifier(hidden_state)

        return {'logits': logits, 'attentions': cls_token_attention, 'hidden': output_embs, 'hidden_state': hidden_state}



def hook_fn(module, input, output):
    activations[module] = output  # Store layer output


def acts2paths(args):

    test_activations = json.load(open(f'../distilbert_trained_results/yelp_test_NN_activations_{args.complexity}.json'))['hidden']

    # import pdb; pdb.set_trace()

    fa, pathways, fa.n_components, prop_var_exp = fa_pathways(np.array(test_activations), explained_variance_required=0.9)

    '''
    Alternate calculation of the variance for each of these factors.

    # loadings = fa.components_

    # var_per_factor = (loadings ** 2).sum(axis=1)   # shape (8,)

    # # (A) Proportion of *common* variance explained (factors only)
    # prop_common = var_per_factor / var_per_factor.sum()

    # # (B) Proportion of *total* variance (factors + noise)
    # noise_var = fa.noise_variance_                 # shape (780,)
    # total_variance = var_per_factor.sum() + noise_var.sum()
    # prop_total = var_per_factor / total_variance

    # # import pdb; pdb.set_trace()
    '''

    var_dataframe = ddict(list)

    for idx, var in enumerate(prop_var_exp):
        var_dataframe['pathway'].append(idx)
        var_dataframe['proportion_variance_explained'].append(var)

    var_dataframe = pd.DataFrame(var_dataframe)
    var_dataframe.to_csv(f'../distilbert_trained_results/yelp_test_var_explained_{args.complexity}.csv', index=False)

    return fa

def get_pathway_prediction(text):
    curr_activations = []
    with torch.no_grad():
        inst_data       = get_single_instance(text, tokenizer, args)
        ids             = inst_data['ids'].to(device, dtype = torch.long)
        mask            = inst_data['mask'].to(device, dtype = torch.long)
        output_dict     = model(ids, mask)

        layer_cnt       = 0

        # import pdb; pdb.set_trace()
        curr_activations.extend(output_dict['hidden_state'].squeeze().cpu().numpy().tolist())                    

        for layer, activation in activations.items():
            if layer_cnt in [0, 2]:
                curr_activations.extend(activation.squeeze().cpu().numpy().tolist())
            layer_cnt += 1
        

    curr_pathways = fa.transform([curr_activations])

    # import pdb; pdb.set_trace()

    
    return curr_pathways[0][args.component]
    


def get_pathway_scores(texts):
    pathway_scores = []
    for text in texts:
        val = get_pathway_prediction(text)
        pathway_scores.append(val)

    return np.array(pathway_scores)

# def f(x):
#     tv = torch.tensor([tokenizer.encode(v, padding="max_length", max_length=128, truncation=True) for v in x]).cuda()
#     attention_mask = (tv != 0).type(torch.int64).cuda()
#     outputs = model(tv, attention_mask=attention_mask)[0].detach().cpu().numpy()
#     scores = (np.exp(outputs).T / np.exp(outputs).sum(-1)).T
#     val = sp.special.logit(scores)
#     return val


def get_textwise_activation(texts):
    eps                                                = 1e-10
    masker                                             = shap.maskers.Text(tokenizer=tokenizer)

    word_associations = ddict(list)

    for pnum in range(0, fa.n_components):
        args.component = pnum    
        # Now explicitly use the correct Explainer
        explainer = shap.Explainer(get_pathway_scores, masker=masker)
        # explainer = shap.Explainer(get_pathway_scores)

        for idx in range(0, len(texts)):

            sent_id         = idx
            text            = process_text(texts[idx])
            print(f"Processing sentence {sent_id} for pathway {pnum}", end='\r')

            unmasked_value  = get_pathway_prediction(text)
            activations     = {}
            shap_results    = explainer([text])

            # Get the pathway score for the text
            # import pdb; pdb.set_trace()

            words   =   shap_results.data[0]
            scores  =   shap_results.values[0]
            cnt     =   0

            tokens  =   tokenizer.tokenize(text)
            tokens  =   ['[CLS]'] + tokens + ['[SEP]']

            # import pdb; pdb.set_trace()

            for word, score, token in zip(words, scores, tokens):
                word_associations['sent_id'].append(idx)
                word_associations['word'].append(word)
                word_associations['pathway'].append(pnum)
                word_associations['score'].append(score)
                word_associations['text'].append(text)
                word_associations['tokens'].append(token)
                word_associations['base_value'].append(shap_results.base_values[0])
                word_associations['unmasked_value'].append(unmasked_value)
                word_associations['diff'].append(unmasked_value - shap_results.base_values[0])
                word_associations['frac'].append(score /(unmasked_value - shap_results.base_values[0] + eps))
                word_associations['position'].append(cnt)
                # word_associations['food_quality'].append(row['food_quality'])
                # word_associations['service_quality'].append(row['service_quality'])
                # word_associations['ambience_quality'].append(row['ambience_quality'])
                # word_associations['cuisine'].append(row['cuisine'])
                # word_associations['location'].append(row['city_location'])
                # review,food_quality,service_quality,ambience_quality,cuisine,city_location
                

    word_associations = pd.DataFrame(word_associations)
    return word_associations        



def join_tokens_df(df):

    new_data = ddict(list)
    position = 0

    for idx, row in df.iterrows():

        if idx == 0:
            curr_token = row['tokens']
            curr_score = row['score']
            curr_bv      = row['base_value']
            curr_uv      = row['unmasked_value']
            curr_pathway = row['pathway']
            curr_sent_id = row['sent_id']
            curr_diff    = row['diff']
            continue

        if row['tokens'].startswith('##'):
            curr_token += row['tokens'][2:]
            curr_score += row['score']
            curr_pathway = row['pathway']
            curr_sent_id = row['sent_id']
            curr_bv      = row['base_value']
            curr_uv      = row['unmasked_value']
            curr_diff    = row['diff']
        
        else:
            new_data['sent_id'].append(curr_sent_id)
            new_data['tokens'].append(curr_token)
            new_data['score'].append(curr_score)
            new_data['pathway'].append(curr_pathway)
            new_data['base_value'].append(curr_bv)
            new_data['unmasked_value'].append(curr_uv) 
            new_data['impact'].append(curr_score/(curr_uv+1e-20 - curr_bv))
            new_data['position'].append(position)
            new_data['diff'].append(curr_diff)
            position += 1

            if row['sent_id'] != curr_sent_id:
                position = 0

            curr_token = row['tokens']
            curr_score = row['score']
            curr_bv      = row['base_value']
            curr_uv      = row['unmasked_value']
            curr_pathway = row['pathway']
            curr_sent_id = row['sent_id']
            curr_diff    = row['diff']
            

    new_data['sent_id'].append(curr_sent_id)
    new_data['tokens'].append(curr_token)
    new_data['score'].append(curr_score)
    new_data['base_value'].append(curr_bv)
    new_data['unmasked_value'].append(curr_uv)
    new_data['impact'].append(curr_score/(curr_uv+1e-20 - curr_bv))
    new_data['pathway'].append(curr_pathway)
    new_data['position'].append(position)
    new_data['diff'].append(curr_diff)
    position += 1
    

    new_df = pd.DataFrame(new_data)
    return new_df


config_file                                        = '../distilbert_trained_results/experiment_config.json'

with open(config_file, 'r') as f:
    json_data   = json.load(f)

# Create a Namespace object from the JSON data
args                                               = argparse.Namespace(**json_data)
set_seed(args.seed)
device                                             = torch.device("cuda" if torch.cuda.is_available() else "cpu")   
tokenizer                                          = AutoTokenizer.from_pretrained(args.model_name)
model                                              = BERTClassifier(args)
model.to(device)

ckpt_file                                          = f'../ckpts/yelp_distilbert_trained_classifier_{args.complexity}.pt'
model.load_state_dict(torch.load(ckpt_file))
model.eval()

activations = {}

for name, layer in model.named_children():

    if name == 'classifier':
        for name2, layer2 in layer.named_children():
            layer2.register_forward_hook(hook_fn)


fa                                                 = acts2paths(args)