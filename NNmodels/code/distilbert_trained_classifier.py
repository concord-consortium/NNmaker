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

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.utils.extmath import safe_sparse_dot 
from scipy.special import expit as logistic_sigmoid
from scipy.stats import pearsonr, spearmanr

from pprint import pprint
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
import warnings
warnings.simplefilter("ignore", FutureWarning)

### set seed for reproducibility ###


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



def get_updated_attentions(model, modified_cls, hidden_state, mask):

    model.eval()

    num_layers  = len(model.model.transformer.layer)
    num_heads   = model.model.config.n_heads
    hidden_dim  = model.model.config.dim
    head_dim    = hidden_dim // num_heads

    modified_cls = torch.Tensor(modified_cls).to(device)

    all_layer_attentions    = []

    layer_idx = -1
    attention = model.model.transformer.layer[layer_idx].attention

    # Compute query from modified CLS
    Q_cls = attention.q_lin(modified_cls.unsqueeze(0))  # shape: [1, hidden_dim]

    # Compute keys from all tokens
    K_all = attention.k_lin(hidden_state)  # shape: [seq_len, hidden_dim]

    # Reshape for multi-head
    
    Q_split = Q_cls.view(-1, num_heads, head_dim).transpose(0, 1)     # shape: [num_heads, 1, head_dim]
    K_split = K_all.view(-1, num_heads, head_dim).transpose(0, 1)     # shape: [num_heads, seq_len, head_dim]

    # Attention computation
    scores = torch.matmul(Q_split, K_split.transpose(-1, -2)) / math.sqrt(head_dim)
    mask   = torch.log(mask)

    scores = scores + mask
    attn_weights = torch.softmax(scores, dim=-1)  # [num_heads, 1, seq_len]

    # Average across heads
    avg_heads = attn_weights.mean(dim=0).squeeze(0)  # shape: [seq_len]

    scores = avg_heads.detach().cpu().numpy().tolist()

    return scores


def train(model, training_loader, loss_function, optimizer, epoch):
    tr_loss = 0
    n_correct = 0
    nb_tr_steps = 0
    nb_tr_examples = 0
    model.train()

    y_true = []
    y_pred = []

    for data in tqdm(training_loader):
        ids         = data['ids'].to(device, dtype = torch.long)
        mask        = data['mask'].to(device, dtype = torch.long)
        targets     = data['targets'].to(device, dtype = torch.long)

        output_dict     = model(ids, mask)
        outputs         = output_dict['logits']
        attentions      = output_dict['attentions']

        loss        = loss_function(outputs, targets)
        tr_loss     += loss.item()

        big_val, big_idx = torch.max(outputs.data, dim=1)
        
        nb_tr_steps += 1
        nb_tr_examples+=targets.size(0)

        y_true.extend(targets.cpu().numpy())
        y_pred.extend(big_idx.cpu().numpy())
        
        optimizer.zero_grad()
        loss.backward()
        # # When using GPU
        optimizer.step()


    epoch_loss = tr_loss/nb_tr_steps
    print(f"Training Loss: {epoch_loss}")

    accuracy = (np.array(y_true) == np.array(y_pred)).mean()
    print(f"Training Accuracy: {accuracy}")
    

def valid(model, testing_loader):
    model.eval()
    y_true = []
    y_pred = []
    
    with torch.no_grad():
        for _, data in enumerate(testing_loader, 0):
            ids = data['ids'].to(device, dtype = torch.long)
            mask = data['mask'].to(device, dtype = torch.long)
            targets = data['targets'].to(device, dtype = torch.long)

            output_dict     = model(ids, mask)

            outputs         = output_dict['logits'].squeeze()

            big_val, big_idx = torch.max(outputs.data, dim=1)

            y_true.extend(targets.cpu().numpy())
            y_pred.extend(big_idx.cpu().numpy())
    
    accuracy = (np.array(y_true) == np.array(y_pred)).mean()


    return accuracy



def predict(model, testing_loader):
    model.eval()
    y_pred = []

    with torch.no_grad():
        for _, data in enumerate(testing_loader, 0):
            ids = data['ids'].to(device, dtype = torch.long)
            mask = data['mask'].to(device, dtype = torch.long)

            output_dict     = model(ids, mask)

            outputs         = output_dict['logits'].squeeze()

            big_val, big_idx = torch.max(outputs.data, dim=1)

            y_pred.extend(big_idx.cpu().numpy())

    return y_pred



def dump_attribute_df(test, model, testing_loader, tokenizer, args):
    y_true       = []
    y_pred       = []
    y_pred_probs = []

    datawise_attentions = ddict(lambda: ddict(dict))

    max_words   = 256

    
    is_pittsburgh   = pd.Series([1 if c == "Pittsburgh" else 0 for c in test['city']])
    is_charlotte    = pd.Series([1 if c == "Charlotte" else 0 for c in test['city']])
    is_cleveland    = pd.Series([1 if c == "Cleveland" else 0 for c in test['city']])
    is_phoenix      = pd.Series([1 if c == "Phoenix" else 0 for c in test['city']])

    is_useful       = pd.Series([1 if v > 0 else 0 for v in test['useful']])
    is_funny        = pd.Series([1 if v > 0 else 0 for v in test['funny']])
    is_cool         = pd.Series([1 if v > 0 else 0 for v in test['cool']])

    is_grade_A      = pd.Series([1 if v == 'A' else 0 for v in test['holc_grade']])
    is_grade_D      = pd.Series([1 if v == 'D' else 0 for v in test['holc_grade']])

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

    with torch.no_grad():

        for sent_idx, data in enumerate(testing_loader, 0):
            print(f"Processing sentence {sent_idx}", end='\r')
            ids             = data['ids'].to(device, dtype = torch.long)
            mask            = data['mask'].to(device, dtype = torch.long)
            targets         = data['targets'].to(device, dtype = torch.long)

            output_dict     = model(ids, mask)

            outputs         = output_dict['logits'].squeeze()

            big_val, big_idx = torch.max(outputs.data, dim=0)
            probabilities   = F.softmax(outputs, dim=0)[1].cpu().item()

            y_pred_probs.append(probabilities)
            y_true.append(targets.cpu().item())
            y_pred.append(big_idx.cpu().item())


            tokens                  = tokenizer.convert_ids_to_tokens(ids.squeeze().cpu().numpy()) 
            tokenwise_attentions    = output_dict['attentions'].squeeze().cpu().numpy()

            curr_attns              = []
            word_idx                = 0 
            curr_tokens             = []

            for idx, token in enumerate(tokens):
                if token in ['[CLS]', '[SEP]', '[PAD]']:
                    continue
                
                elif token.startswith('##') == False and len(curr_tokens) > 0:                        
            
                    word = ''.join(curr_tokens)
                    word = word.replace('##', '')
                    wordwise_attn = np.sum(np.array(curr_attns), axis=0)
                    word_idx += 1

                    datawise_attentions[sent_idx][word_idx]['attn'] = wordwise_attn
                    datawise_attentions[sent_idx][word_idx]['word'] = word

                    curr_attns = []
                    curr_tokens = []

                curr_attns.append(tokenwise_attentions[idx].item())                    
                curr_tokens.append(token)                
            

            word = ''.join(curr_tokens)
            word = word.replace('##', '')
            wordwise_attn = np.sum(np.array(curr_attns), axis=0)
            word_idx += 1

            datawise_attentions[sent_idx][word_idx]['attn'] = wordwise_attn
            datawise_attentions[sent_idx][word_idx]['word'] = word


    with open(f'../distilbert_trained_results/yelp_test_wordwise_attns_{args.complexity}.json', 'w') as f:
        json.dump(datawise_attentions, f, indent=4)

    new_cols = {}
    for word_idx in range(0, 256):
        attn_arr        = []
        for sent_idx in datawise_attentions:
            if word_idx in datawise_attentions[sent_idx]:
                attn_arr.append(datawise_attentions[sent_idx][word_idx]['attn'])
            else:
                attn_arr.append(0)

        # attribute_df[f'attn_{word_idx}'] = attn_arr
        new_cols[f'attn_{word_idx}'] = attn_arr

    new_cols_df                              = pd.DataFrame(new_cols)
    attribute_df                             = pd.concat([attribute_df, new_cols_df], axis=1)
    
    attribute_df['is_positive']              = y_true
    attribute_df['predict_positive']         = y_pred
    attribute_df['predict_probability']      = y_pred_probs

    # how to keep only specific columns in the dataframe
    
    attribute_df.to_csv(f'../distilbert_trained_results/yelp_test_attributes_{args.complexity}.csv', index=False)
    

### DEPRECATED AT THE MOMENT ###
def dump_pathwise_attn(test_df, model, testing_loader, tokenizer, args):

    y_true       = []
    y_pred       = []
    y_pred_probs = []

    datawise_attentions = ddict(list)
    max_words   = 256

    model.eval()

    instancewise_activations = json.load(open(f'../distilbert_trained_results//NN_activations_{args.complexity}.json', 'r'))['hidden']

    pathway_loadings         = pd.read_csv(f'../distilbert_trained_results/pathway_loadings.csv')

    num_pathways             = list(pathway_loadings['Pathway'].unique())
    num_neurons              = args.hidden_dim

    first_mlp_loading        = ddict(list)

    for pathway in num_pathways:
        for neuron in range(num_neurons):
            first_mlp_loading[pathway].append(pathway_loadings[(pathway_loadings['Pathway'] == pathway)& (pathway_loadings['Neuron']== neuron)]['Loading'].values[0])

    # import pdb; pdb.set_trace()

    
    with torch.no_grad():

        cls_bias        = model.classifier[0].bias.detach().cpu().numpy()
        cls_weight      = np.array(model.classifier[0].weight.detach().cpu().numpy())
        cls_weight_inv  = np.linalg.pinv(cls_weight)

        for sent_idx, data in enumerate(testing_loader, 0):
            print(f"Processing sentence {sent_idx}", end='\r')

            ids             = data['ids'].to(device, dtype = torch.long)
            mask            = data['mask'].to(device, dtype = torch.long)
            targets         = data['targets'].to(device, dtype = torch.long)

            output_dict     = model(ids, mask)

            hidden_state    = output_dict['hidden']
            outputs         = output_dict['logits'].squeeze()

            big_val, big_idx = torch.max(outputs.data, dim=0)
            probabilities    = F.softmax(outputs, dim=0)[1].cpu().item()

            y_pred_probs.append(probabilities)
            y_true.append(targets.cpu().item())
            y_pred.append(big_idx.cpu().item())

            tokens                  = tokenizer.convert_ids_to_tokens(ids.squeeze().cpu().numpy())

            for pathway in num_pathways:
                neuron_activations = instancewise_activations[sent_idx][:num_neurons]
                
                #elementwise operations of neuron activations and pathway loadings

                pathway_activations = neuron_activations * np.array(first_mlp_loading[pathway])

                biased_pathway_activations = pathway_activations + cls_bias

                biased_pathway_activations = biased_pathway_activations.reshape(-1, 1)

                updated_cls_embedding   = np.matmul(cls_weight_inv, biased_pathway_activations).squeeze()

                
                scores     = get_updated_attentions(model, updated_cls_embedding, hidden_state, mask)        

                curr_attns              = []
                word_idx                = 0 
                curr_tokens             = []

                for idx, token in enumerate(tokens):
                
                    if token in ['[CLS]', '[SEP]', '[PAD]']:
                        continue
                    
                    elif token.startswith('##') == False and len(curr_tokens) > 0:                        

                        word = ''.join(curr_tokens)
                        word = word.replace('##', '')
                        wordwise_attn = np.sum(np.array(curr_attns), axis=0)
                        word_idx += 1
                        
                        datawise_attentions['sentence'].append(sent_idx)
                        datawise_attentions['word_idx'].append(word_idx)
                        datawise_attentions['word'].append(word)
                        datawise_attentions['attn'].append(wordwise_attn)
                        datawise_attentions['pathway'].append(pathway)


                        curr_attns = []
                        curr_tokens = []

                    curr_attns.append(scores[idx])                    
                    curr_tokens.append(token)

                    
                word = ''.join(curr_tokens)
                word = word.replace('##', '')
                wordwise_attn = np.sum(np.array(curr_attns), axis=0)
                word_idx += 1

                datawise_attentions['sentence'].append(sent_idx)
                datawise_attentions['word_idx'].append(word_idx)
                datawise_attentions['word'].append(word)
                datawise_attentions['attn'].append(wordwise_attn)
                datawise_attentions['pathway'].append(pathway)

    datawise_attentions = pd.DataFrame(datawise_attentions)
    datawise_attentions.to_csv(f'../distilbert_trained_results/yelp_review.pathwise_attns_distilbert_trained_classifier_{args.complexity}.csv', index=False)

    # with open(f'../distilbert_trained_results/yelp_review.pathwise_attns_distilbert_trained_classifier_{args.complexity}.json', 'w') as f:
    #     json.dump(datawise_attentions, f, indent=4)


# def hook_fn(module, input, output):
#     activations[module] = output  # Store layer output

def make_hook(name):
    def hook(module, inp, out):
        activations[name] = out.detach()
    return hook


def acts2paths(args):

    if args.fa_mode == 'test':
        load_activations = json.load(open(f'../distilbert_trained_results/yelp_test_NN_activations_{args.complexity}.json'))['hidden']
    elif args.fa_mode == 'dev':
        dev_activations = json.load(open(f'../distilbert_trained_results/yelp_dev_NN_activations_{args.complexity}.json'))['hidden']
        train_activations = json.load(open(f'../distilbert_trained_results/yelp_train_NN_activations_{args.complexity}.json'))['hidden']
        load_activations = dev_activations + train_activations

    print(f'Size of the activation dataset: {len(load_activations)} for FA mode: {args.fa_mode}')
    fa, pathways, fa.n_components, prop_var_exp, scaler = fa_pathways(np.array(load_activations), explained_variance_required=0.9)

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
    var_dataframe.to_csv(f'../distilbert_trained_results/yelp_{args.fa_mode}_var_explained_{args.complexity}.csv', index=False)

    return fa, pathways, fa.n_components, prop_var_exp, scaler

def get_pathway_prediction(text):
    curr_activations = []
    with torch.no_grad():
        inst_data       = get_single_instance(text, tokenizer, args)
        ids             = inst_data['ids'].to(device, dtype = torch.long)
        mask            = inst_data['mask'].to(device, dtype = torch.long)
        output_dict     = model(ids, mask)
        layer_cnt       = 0
        curr_activations.extend(output_dict['hidden_state'].squeeze().cpu().numpy().tolist())                    
        curr_activations.extend(activations["classifier.linear0"].squeeze(0).cpu().numpy().tolist())    # 6 or 64
        curr_activations.extend(activations["classifier.linear2"].squeeze(0).cpu().numpy().tolist())    # 6 or 64
        # for layer, activation in activations.items():
        #     if layer_cnt in [0, 2]:
        #         curr_activations.extend(activation.squeeze().cpu().numpy().tolist())
        #     layer_cnt += 1    
        
    # import pdb; pdb.set_trace()
    curr_pathways = fa.transform(scaler.transform([curr_activations]))
    
    return curr_pathways[0][args.component]
    

def get_textwise_pathways(text):
    curr_activations = []
    with torch.no_grad():
        inst_data       = get_single_instance(text, tokenizer, args)
        ids             = inst_data['ids'].to(device, dtype = torch.long)
        mask            = inst_data['mask'].to(device, dtype = torch.long)
        output_dict     = model(ids, mask)
        layer_cnt       = 0
        curr_activations.extend(output_dict['hidden_state'].squeeze().cpu().numpy().tolist())                    

        curr_activations.extend(activations["classifier.linear0"].squeeze(0).cpu().numpy().tolist())    # 6 or 64
        curr_activations.extend(activations["classifier.linear2"].squeeze(0).cpu().numpy().tolist())    # 6 or 64

        # for layer, activation in activations.items():
        #     if layer_cnt in [0, 2]:
        #         curr_activations.extend(activation.squeeze().cpu().numpy().tolist())
        #     layer_cnt += 1    
        
    # import pdb; pdb.set_trace()
    curr_pathways = fa.transform(scaler.transform([curr_activations]))
    
    # return curr_pathways[0][args.component]
    return curr_pathways[0]




def get_pathway_scores(texts):
    pathway_scores = []
    for text in texts:
        val = get_pathway_prediction(text)
        pathway_scores.append(val)

    return np.array(pathway_scores)


def get_all_pathway_scores(texts):
    """Score masked texts for all pathways at once via batched model inference.

    Args:
        texts: list of strings (masked review variants from SHAP)

    Returns:
        np.array of shape (len(texts), n_pathways)
    """
    if len(texts) == 0:
        return np.array([]).reshape(0, fa.n_components)

    # Tokenize all texts in one call
    encoded = tokenizer(
        list(texts),
        padding=True,
        truncation=True,
        max_length=args.max_len,
        return_tensors='pt',
    )
    ids = encoded['input_ids'].to(device)
    mask = encoded['attention_mask'].to(device)

    with torch.no_grad():
        output_dict = model(ids, mask)

    # Extract activations: hidden_state is (batch, 768),
    # hook outputs are (batch, hidden_dim)
    hidden = output_dict['hidden_state'].cpu().numpy()
    act0 = activations["classifier.linear0"].cpu().numpy()
    act2 = activations["classifier.linear2"].cpu().numpy()

    # Concatenate to get (batch, 780) activation vectors
    all_acts = np.concatenate([hidden, act0, act2], axis=1)

    # Project through scaler + FA to get (batch, n_pathways)
    return fa.transform(scaler.transform(all_acts))


def dump_activations(model, ckpt_file, testing_loader, validation_loader, training_loader, args):

    model.load_state_dict(torch.load(ckpt_file, map_location=device))
    model.eval()
    
    test_activations        = {'hidden':[], 'targets': [], 'text': []}

    with torch.no_grad():
        for _, data in enumerate(testing_loader, 0):
            
            tot_activations = []
            ids             = data['ids'].to(device, dtype = torch.long)
            mask            = data['mask'].to(device, dtype = torch.long)
            targets         = data['targets'].to(device, dtype = torch.long)
            output_dict     = model(ids, mask)
            
            layer_cnt       = 0

            tot_activations.extend(output_dict['hidden_state'].squeeze().cpu().numpy().tolist())
            tot_activations.extend(activations["classifier.linear0"].squeeze(0).cpu().numpy().tolist())    # 6 or 64
            tot_activations.extend(activations["classifier.linear2"].squeeze(0).cpu().numpy().tolist())    # 6 or 64
            
            test_activations['hidden'].append(tot_activations)
            test_activations['targets'].append(targets.cpu().item())
                

    with open(f'../distilbert_trained_results/yelp_test_NN_activations_{args.complexity}.json', 'w') as f:
        json.dump(test_activations, f, indent=4)
    
    print("Dumped test activations, now dumping dev activations")


    dev_activations        = {'hidden':[], 'targets': [], 'text': []}

    with torch.no_grad():
        for _, data in enumerate(validation_loader, 0):

            tot_activations = []
            ids             = data['ids'].to(device, dtype = torch.long)
            mask            = data['mask'].to(device, dtype = torch.long)
            targets         = data['targets'].to(device, dtype = torch.long)
            output_dict     = model(ids, mask)
            
            layer_cnt       = 0

            tot_activations.extend(output_dict['hidden_state'].squeeze().cpu().numpy().tolist())
            
            tot_activations.extend(activations["classifier.linear0"].squeeze(0).cpu().numpy().tolist())    # 6 or 64
            tot_activations.extend(activations["classifier.linear2"].squeeze(0).cpu().numpy().tolist())    # 6 or 64
            
            dev_activations['hidden'].append(tot_activations)
            dev_activations['targets'].append(targets.cpu().item())
                

    with open(f'../distilbert_trained_results/yelp_dev_NN_activations_{args.complexity}.json', 'w') as f:
        json.dump(dev_activations, f, indent=4)
    
    
    print("Dumped dev activations, now dumping train activations")

    train_activations        = {'hidden':[], 'targets': [], 'text': []}

    with torch.no_grad():
        for _, data in enumerate(training_loader, 0):

            tot_activations = []
            ids             = data['ids'].to(device, dtype = torch.long)
            mask            = data['mask'].to(device, dtype = torch.long)
            targets         = data['targets'].to(device, dtype = torch.long)
            output_dict     = model(ids, mask)

            layer_cnt       = 0

            tot_activations.extend(output_dict['hidden_state'].squeeze().cpu().numpy().tolist())
            
            tot_activations.extend(activations["classifier.linear0"].squeeze(0).cpu().numpy().tolist())    # 6 or 64
            tot_activations.extend(activations["classifier.linear2"].squeeze(0).cpu().numpy().tolist())    # 6 or 64
            
            train_activations['hidden'].append(tot_activations)
            train_activations['targets'].append(targets.cpu().item())
                

    with open(f'../distilbert_trained_results/yelp_train_NN_activations_{args.complexity}.json', 'w') as f:
        json.dump(train_activations, f, indent=4)



def dump_gpt_activations(model, ckpt_file, args):
    model.load_state_dict(torch.load(ckpt_file, map_location=device))
    model.eval()
    
    pred_activations        = {'hidden':[]}

    df                      = pd.read_csv('../data/synthetic_gpt_reviews.csv')

    texts                   = df.review.tolist()        
    texts                   = [process_text(t) for t in texts]

    prediction_loader, pred_df = load_predict_data(texts, tokenizer, args)

    with torch.no_grad():

        for _, data in enumerate(prediction_loader, 0):

            tot_activations = []
            ids             = data['ids'].to(device, dtype = torch.long)
            mask            = data['mask'].to(device, dtype = torch.long)
            targets         = data['targets'].to(device, dtype = torch.long)
            output_dict     = model(ids, mask)

            # import pdb; pdb.set_trace()
            
            layer_cnt       = 0

            tot_activations.extend(output_dict['hidden_state'].squeeze().cpu().numpy().tolist())
            
            for layer, activation in activations.items():
                if layer_cnt in [0, 2]:
                    tot_activations.extend(activation.squeeze().cpu().numpy().tolist())
                layer_cnt += 1
            
            pred_activations['hidden'].append(tot_activations)
                

    with open(f'../distilbert_trained_results/gpt_gen_NN_activations_{args.complexity}.json', 'w') as f:
        json.dump(pred_activations, f, indent=4)


def get_lr_coefficients():

    train_activations = json.load(open(f'../distilbert_trained_results/yelp_train_NN_activations_{args.complexity}.json'))
    val_activations   = json.load(open(f'../distilbert_trained_results/yelp_dev_NN_activations_{args.complexity}.json'))
    test_activations  = json.load(open(f'../distilbert_trained_results/yelp_test_NN_activations_{args.complexity}.json'))

    X_train           = fa.transform(scaler.transform(train_activations['hidden']))
    X_val             = fa.transform(scaler.transform(val_activations['hidden']))
    X_test            = fa.transform(scaler.transform(test_activations['hidden']))

    ### standardize these pathway activations for each of the individual dimension ###

    scaler_lr         =  StandardScaler()

    X_train           =  scaler_lr.fit_transform(X_train)
    X_val             =  scaler_lr.transform(X_val)
    X_test            =  scaler_lr.transform(X_test)
    
    y_train, y_val, y_test   = train_activations['targets'], val_activations['targets'], test_activations['targets']

    lr_model                 = LogisticRegression(max_iter=1000)
    lr_model.fit(X_train, y_train)
    
    y_pred                   = lr_model.predict(X_test)

    ### modify the X_test to ensure the pathway values apart from the first are 0's
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))
    # Coefficients
    print("Intercept:", lr_model.intercept_)
    print("Coefficients:", lr_model.coef_)

    # copy X_test into new_X_test

    new_X_test = X_test.copy()

    new_X_test[:, 1:]  =0
    y_pred2                   = lr_model.predict(new_X_test)

    for idx in range(0, len(X_test)):
        yt, yp, yp2, = y_test[idx], y_pred[idx], y_pred2[idx]
        if yt == yp and yp != yp2:
            print("--------------------------------------------------------------------------------")
            print(test_df.iloc[idx]['text'])
            print(f'Correct value: {yt}, All pathways predicted: {yp}, Pathway 1 only predicted: {yp2}, All pathway activations: {X_test[idx]}')
            print("--------------------------------------------------------------------------------")



    ### modify the X_test to ensure the pathway values apart from the first are 0's
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    beta       = lr_model.coef_[0]
    importance = np.abs(beta)
    importance = 100* importance / importance.sum()

    for idx, imp in enumerate(importance):
        print(f"Pathway {idx}: {imp:.2f}%")

    print("Now calculating importance without standardization")
    importance_df = pd.DataFrame({'Pathway': [f'{i}' for i in range(len(importance))], 'Importance': importance})    
    importance_df.to_csv(f'../distilbert_trained_results/pathway_importance_{args.complexity}_{args.fa_mode}.csv', index=False)


def compare_pathway_importance():

    variation_df = pd.read_csv(f'../distilbert_trained_results/yelp_{args.fa_mode}_var_explained_{args.complexity}.csv')
    importance_df = pd.read_csv(f'../distilbert_trained_results/pathway_importance_{args.complexity}_{args.fa_mode}.csv')

    variation_scores = variation_df['proportion_variance_explained'].values
    variation_scores = variation_scores / variation_scores.sum() * 100
    importance_scores = importance_df['Importance'].values
    pathway_indices = np.arange(len(variation_scores))

    results = ddict(list)

    for idx in pathway_indices:
        results['pathway'].append(idx)
        results['score'].append(importance_scores[idx])
        results['src'].append('LR Coefficient Importance')
        
        results['pathway'].append(idx)
        results['score'].append(variation_scores[idx])
        results['src'].append('Variance Explained')

    results_df = pd.DataFrame(results)
    # results_df.to_csv(f'../distilbert_trained_results/pathway_importance_comparison_{args.complexity}_{args.fa_mode}.csv', index=False)
    sns.set_style("whitegrid")
    plt.figure(figsize=(10, 6))
    sns.barplot(x='pathway', y='score', hue='src', data=results_df)
    plt.title('Comparison of Pathway Importance Scores')    
    plt.xlabel('Pathway')
    plt.ylabel('Score (%)')
    plt.legend(title='Source')
    plt.tight_layout()
    plt.savefig(f'../distilbert_trained_results/pathway_importance_comparison_{args.complexity}_{args.fa_mode}.png')
    

def compute_shap_word_associations(sent_ids, texts, output_csv, label=None):
    """Run SHAP word-level attribution for all pathways on a set of reviews.

    Args:
        sent_ids: list of integer IDs for each review
        texts: list of raw review texts (will be cleaned via process_text)
        output_csv: path to write the resulting CSV
        label: optional prefix for progress messages (e.g. "train", "dev")
    """
    model.load_state_dict(torch.load(ckpt_file, map_location=device))
    model.eval()

    print(f"Fitted FA with {fa.n_components} components")

    masker = shap.maskers.Text(tokenizer=tokenizer)
    word_associations = ddict(list)

    total_available = len(sent_ids)
    if args.max_reviews > 0:
        sent_ids = sent_ids[:args.max_reviews]
        texts = texts[:args.max_reviews]
        print(f"Limiting{' ' + label if label else ''} to {args.max_reviews} reviews (of {total_available})")

    prefix = f"[{label}] " if label else ""

    # Single explainer for all pathways at once (multi-output)
    explainer = shap.Explainer(get_all_pathway_scores, masker=masker)

    for review_num, (sent_id, org_text) in enumerate(zip(sent_ids, texts)):
        text = process_text(org_text)
        print(f"{prefix}Review {review_num+1}/{len(sent_ids)} (id={sent_id})", end='\r')

        # Get unmasked pathway scores for all pathways
        all_unmasked = get_all_pathway_scores([text])  # shape (1, n_pathways)
        unmasked_values = all_unmasked[0]  # shape (n_pathways,)

        # Run SHAP — returns values of shape (n_words, n_pathways)
        shap_results = explainer([text])

        tokens = tokenizer.tokenize(text)
        tokens = ['[CLS]'] + tokens + ['[SEP]']

        words = shap_results.data[0]
        scores = shap_results.values[0]  # shape (n_words, n_pathways)
        base_values = shap_results.base_values[0]  # shape (n_pathways,)

        for pnum in range(fa.n_components):
            for word_idx, (word, token) in enumerate(zip(words, tokens)):
                word_associations['sent_id'].append(sent_id)
                word_associations['word'].append(word)
                word_associations['pathway'].append(pnum)
                word_associations['score'].append(scores[word_idx, pnum])
                word_associations['text'].append(text)
                word_associations['tokens'].append(token)
                word_associations['base_value'].append(base_values[pnum])
                word_associations['unmasked_value'].append(unmasked_values[pnum])

    print()
    word_associations = pd.DataFrame(word_associations)
    word_associations.to_csv(output_csv, index=False)
    print(f"Wrote {output_csv}")


def SHAP_yelp_test():
    test_df = pd.read_csv('../data/yelp_review_test_gpt_rated.csv')
    print(len(test_df))
    compute_shap_word_associations(
        sent_ids=test_df['idx'].tolist(),
        texts=test_df['review'].tolist(),
        output_csv=f'../distilbert_trained_correlations/yelp_test_shap_pathway_associations_{args.fa_mode}_fa_{args.complexity}.csv',
    )


def SHAP_yelp_train():
    # Split train/dev the same way as load_data() and generate_s3_data.py
    full_df = pd.read_csv('../data/yelp_review_train.csv')
    dev_df = full_df.sample(frac=0.1, random_state=42)
    train_df = full_df.drop(dev_df.index).reset_index(drop=True)
    dev_df = dev_df.reset_index(drop=True)

    print(f"Train reviews: {len(train_df)}, Dev reviews: {len(dev_df)}")

    for split_name, split_df in [("train", train_df), ("dev", dev_df)]:
        texts = split_df['text'].tolist()
        sent_ids = list(range(len(texts)))
        out_path = f'../distilbert_trained_correlations/yelp_{split_name}_shap_pathway_associations_{args.fa_mode}_fa_{args.complexity}.csv'
        compute_shap_word_associations(sent_ids, texts, out_path, label=split_name)



def SHAP_gpt_gen():
    model.load_state_dict(torch.load(ckpt_file, map_location=device))
    model.eval()
    eps = 1e-10

    print(f"Fitted FA with {fa.n_components} components")

    labels = ['negative', 'positive']
    # Explain using SHAP

    masker = shap.maskers.Text(tokenizer=tokenizer)

    word_associations = ddict(list)

    df = pd.read_csv('../data/synthetic_gpt_reviews_and_labels.csv')

    for pnum in range(0, fa.n_components):
        args.component = pnum    
        # Now explicitly use the correct Explainer
        explainer = shap.Explainer(get_pathway_scores, masker=masker)
        # explainer = shap.Explainer(get_pathway_scores)

        for idx, row in df.iterrows():

            sent_id = idx
            org_text        = row['review']
            text            = process_text(org_text)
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
                word_associations['sent_id'].append(sent_id)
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
                word_associations['food_quality'].append(row['food_quality'])
                word_associations['service_quality'].append(row['service_quality'])
                word_associations['ambience_quality'].append(row['ambience_quality'])
                word_associations['cuisine'].append(row['cuisine'])
                word_associations['location'].append(row['city_location'])
                # review,food_quality,service_quality,ambience_quality,cuisine,city_location
                

    word_associations = pd.DataFrame(word_associations)
    word_associations.to_csv(f'../distilbert_trained_correlations/gpt_gen_reviews_pathway_associations_{args.fa_mode}_fa_{args.complexity}.csv', index=False)
        

def get_dataset_correlations():
    fa, pathways, fa.n_components, prop_var_exp, scaler = acts2paths(args)

    model.load_state_dict(torch.load(ckpt_file, map_location=device))
    model.eval()
    
    eps = 1e-10

    print(f"Fitted FA with {fa.n_components} components")

    df = pd.read_csv('../data/synthetic_gpt_reviews_and_labels.csv')

    columns = ['food_quality', 'service_quality', 'ambience_quality', 'cuisine', 'rating']

    curr_df      = df

    # replace the values in the columns with 1 if they are good and 0 if they are bad
    curr_df      = pd.get_dummies(curr_df, columns=columns)

    print(curr_df.columns)

    covariates = ['food_quality_terrible', 'food_quality_wonderful', 'service_quality_terrible', 'service_quality_wonderful','ambience_quality_terrible', 'ambience_quality_wonderful','cuisine_American', 'cuisine_Italian', 'rating_positive']

    texts = curr_df.review.tolist()        
    texts = [process_text(t) for t in texts]
    
    pathway_dict = ddict(list)
    corr_dict    = ddict(list)

    for pnum in range(0, fa.n_components):
        args.component = pnum    
        pathway_scores = get_pathway_scores(texts)
        pathway_dict[f'pathway_{pnum}'] = pathway_scores.tolist()
        print(f"Computed pathway {pnum} scores", end='\r')

        for cov in covariates:
            
            corr, sig = pearsonr(curr_df[cov], pathway_scores)

            corr_dict['pathway'].append(pnum)
            corr_dict['var'].append(cov)
            corr_dict['correlation'].append(corr)
            corr_dict['p_value'].append(sig)
            corr_dict['significant'].append(sig < 0.05)
            corr_dict['dataset'].append('GEN-GPT')
            

    corr_df = pd.DataFrame(corr_dict)

    #### NOW SIG TESTING ON THE TEST DATASET ####

    # df = pd.read_csv(f'../distilbert_trained_results/ALL-reviews-gpt_rated-shap_pathway_sampled_associations_{args.complexity}.csv')
    curr_df = pd.read_csv('../data/yelp_review_test_gpt_rated.csv')

    # covs = ['american','italian','food_quality','service_quality','ambience_quality']

    curr_df['food_quality'] = curr_df['food_quality'].replace({1: 'wonderful', 0: 'neutral', -1:'terrible'})
    curr_df['service_quality'] = curr_df['service_quality'].replace({1: 'wonderful', 0: 'neutral', -1:'terrible'})
    curr_df['ambience_quality'] = curr_df['ambience_quality'].replace({1: 'wonderful', 0: 'neutral', -1:'terrible'})

    curr_df.rename(columns={'american': 'cuisine_American', 'italian':'cuisine_Italian'}, inplace=True)

    curr_df = pd.get_dummies(curr_df, columns=['food_quality', 'service_quality', 'ambience_quality', 'rating'])

    texts = curr_df.review.tolist()        
    texts = [process_text(t) for t in texts]
    
    pathway_dict = ddict(list)
    corr_dict    = ddict(list)

    covariates = ['food_quality_terrible', 'food_quality_wonderful', 'service_quality_terrible', 'service_quality_wonderful','ambience_quality_terrible', 'ambience_quality_wonderful','cuisine_American', 'cuisine_Italian', 'rating_positive']

    for pnum in range(0, fa.n_components):
        args.component = pnum    
        pathway_scores = get_pathway_scores(texts)
        pathway_dict[f'pathway_{pnum}'] = pathway_scores.tolist()
        print(f"Computed pathway {pnum} scores", end='\r')

        for cov in covariates:
            
            corr, sig = pearsonr(curr_df[cov], pathway_scores)

            corr_dict['pathway'].append(pnum)
            corr_dict['var'].append(cov)
            corr_dict['correlation'].append(corr)
            corr_dict['p_value'].append(sig)
            corr_dict['significant'].append(sig < 0.05)
            corr_dict['dataset'].append('TEST-ORG')
            
    corr_df2 = pd.DataFrame(corr_dict)

    df = pd.concat([corr_df, corr_df2], axis=0)

    df.to_csv(f'../distilbert_trained_correlations/pathway_quality_correlation_{args.fa_mode}_both.csv', index=False)

    ### modified DF to plot the graphs
    df = df[df['significant'] == True]

    df = df[df['var'].isin(['food_quality_wonderful', 'service_quality_wonderful', 'ambience_quality_wonderful', 'cuisine_American', 'cuisine_Italian', 'rating_positive'])]

    sns.set_theme(font_scale=2.0)
    plt.figure(figsize=(12, 50))

    g = sns.catplot(data=df, x='pathway',  y="correlation",  col='var', hue="dataset", kind="bar", col_wrap=3,
    height=5, aspect=1.5, legend='full', errorbar= None, facet_kws=dict(sharex=False, sharey=True))

    g.savefig(f'../distilbert_trained_correlations/pathway_correlation_{args.fa_mode}_both.pdf', bbox_inches='tight')
    plt.clf()
    plt.close()


    df = pd.concat([corr_df, corr_df2], axis=0)
    sns.set_theme(font_scale=2.0)
    plt.figure(figsize=(12, 50))

    g = sns.catplot(data=df, x='pathway',  y="correlation",  col='var', hue="dataset", kind="bar", col_wrap=3,
    height=5, aspect=1.5, legend='full', errorbar= None, facet_kws=dict(sharex=False, sharey=True))

    g.savefig(f'../distilbert_trained_correlations/nosigtest_pathway_correlation_{args.fa_mode}_both.pdf', bbox_inches='tight')
    plt.clf()
    plt.close()


def compare_correlations():    
    fa, pathways, fa.n_components, prop_var_exp, scaler = acts2paths(args)
    model.load_state_dict(torch.load(ckpt_file, map_location=device))
    model.eval()

    eps = 1e-10

    print(f"Fitted FA with {fa.n_components} components")

    
    #### NOW SIG TESTING ON THE TEST DATASET ####

    curr_df = pd.read_csv('../data/yelp_review_test_gpt_rated.csv')

    curr_df = pd.get_dummies(curr_df, columns=['rating'])

    texts = curr_df.review.tolist()        
    texts = [process_text(t) for t in texts]
    
    pathway_dict = ddict(list)
    corr_dict    = ddict(list)

    covariates = ['rating_positive']

    test_activations = json.load(open(f'../distilbert_trained_results/yelp_test_NN_activations_{args.complexity}.json'))['hidden']

    test_results = fa.transform(scaler.transform(test_activations))

    # import pdb; pdb.set_trace()
    ind_results = []
    
    for text in texts:
        curr_pathways = get_textwise_pathways(text)
        ind_results.append(curr_pathways)

    for pnum in range(0, fa.n_components):
        args.component = pnum    
        pathway_scores = get_pathway_scores(texts)

        pathway_dict[f'pathway_{pnum}'] = pathway_scores.tolist()
        print(f"Computed pathway {pnum} scores", end='\r')

        for cov in covariates:
            
            corr, sig = pearsonr(curr_df[cov], pathway_scores)

            corr_dict['pathway'].append(pnum)
            corr_dict['var'].append('is_positive')
            corr_dict['correlation'].append(corr)
            corr_dict['p_value'].append(sig)
            corr_dict['significant'].append(sig < 0.05)
            corr_dict['dataset'].append('TEST-SAMPLED')

            print(f'Length of pathway scores: {len(pathway_scores)}, length of covariate values: {len(curr_df[cov])} for pathway {pnum}', end='\r')
    

    
    corr_df2 = pd.DataFrame(corr_dict)


    attribute_df    = pd.read_csv(f'../distilbert_trained_results/yelp_test_attributes_{args.complexity}.csv')

    texts       = attribute_df['text'].tolist()
    texts       = [process_text(t) for t in texts]

    covariates = ['is_positive']
    
    for pnum in range(0, fa.n_components):
        args.component = pnum    
        pathway_scores = get_pathway_scores(texts)
        pathway_dict[f'pathway_{pnum}'] = pathway_scores.tolist()
        print(f"Computed pathway {pnum} scores", end='\r')

        for cov in covariates:
            
            corr, sig = pearsonr(attribute_df[cov], pathway_scores)

            corr_dict['pathway'].append(pnum)
            corr_dict['var'].append(cov)
            corr_dict['correlation'].append(corr)
            corr_dict['p_value'].append(sig)
            corr_dict['significant'].append(sig < 0.05)
            corr_dict['dataset'].append('TEST-ORG')

            print(f'Length of pathway scores: {len(pathway_scores)}, length of covariate values: {len(attribute_df[cov])} for pathway {pnum}', end='\r')

    corr_df = pd.DataFrame(corr_dict)

    df = pd.concat([corr_df, corr_df2], axis=0)

    g = sns.catplot(data=df, x='pathway',  y="correlation",  col='var', hue="dataset", kind="bar", height=5, aspect=1.5, legend='full', errorbar= None, facet_kws=dict(sharex=False, sharey=True))

    g.savefig(f'../distilbert_trained_correlations/compare_yelp_dataset_pathway_correlation_{args.fa_mode}_both.pdf', bbox_inches='tight')
    plt.clf()
    plt.close()



def obtain_gpt_salient_examples():

    attribute_df      = pd.read_csv(f'../data/synthetic_gpt_reviews_and_labels.csv')

    pred_activations  = np.array(json.load(open(f'../distilbert_trained_results/gpt_gen_NN_activations_{args.complexity}.json'))['hidden'])

    pred_pathways     = fa.transform(scaler.transform(pred_activations))

    pathway_dict      = ddict(list)

    # food_quality,service_quality,ambience_quality,cuisine,city_location,rating

    for idx in range(pred_pathways.shape[0]):
        pathway_dict['review'].append(attribute_df.review[idx])
        pathway_dict['food_quality'].append(attribute_df.food_quality[idx])
        pathway_dict['service_quality'].append(attribute_df.service_quality[idx])
        pathway_dict['ambience_quality'].append(attribute_df.ambience_quality[idx])
        pathway_dict['rating'].append(attribute_df.rating[idx])

        for pnum in range(pred_pathways.shape[1]):
            pathway_dict[f'pathway_{pnum}'].append(pred_pathways[idx][pnum])
    
    pathway_df = pd.DataFrame(pathway_dict)

    ### for each pathway_num get the top 3 reviews that have the highest value for that pathway and the bottom 3 reviews that have the lowest value for that pathway ### 

    outfile = open(f'../distilbert_trained_results/gpt_gen_pathway_extremes_examples_{args.fa_mode}_fa_{args.complexity}.txt', 'w')


    for pnum in range(pred_pathways.shape[1]):
        curr_df = pathway_df.sort_values(by=f'pathway_{pnum}', ascending=False)
        # top_reviews = curr_df.head(3)['review'].tolist()
        # bottom_reviews = curr_df.tail(3)['review'].tolist()

        outfile.write(f"Pathway {pnum}:\n")
        outfile.write("\nTop Reviews:\n")

        for idx, row in curr_df.head(3).iterrows():
            outfile.write(f"Pathway Score: {row[f'pathway_{pnum}']}\n")
            outfile.write(f"Review: {row['review']}\n\n")
            outfile.write(f"Food Quality: {row['food_quality']}, Service Quality: {row['service_quality']}, Ambience Quality: {row['ambience_quality']}, Rating: {row['rating']}\n")
            outfile.write("\n")


        outfile.write("\nBottom Reviews:\n")

        for idx, row in curr_df.tail(3).iterrows():
            outfile.write(f"Pathway Score: {row[f'pathway_{pnum}']}\n")
            outfile.write(f"Review: {row['review']}\n\n")
            outfile.write(f"Food Quality: {row['food_quality']}, Service Quality: {row['service_quality']}, Ambience Quality: {row['ambience_quality']}, Rating: {row['rating']}\n")
            outfile.write("\n")
        
        outfile.write("\n\n")
        outfile.write("------------------------------------------------------------------------------------------------------------------------------------------\n")
        outfile.flush()

    outfile.close()



def obtain_yelp_test_salient_examples():

    curr_df = pd.read_csv('../data/yelp_review_test_gpt_rated.csv')

    pathway_dict = ddict(list)

    curr_df['food_quality'] = curr_df['food_quality'].replace({1: 'wonderful', 0: 'neutral', -1:'terrible'})
    curr_df['service_quality'] = curr_df['service_quality'].replace({1: 'wonderful', 0: 'neutral', -1:'terrible'})
    curr_df['ambience_quality'] = curr_df['ambience_quality'].replace({1: 'wonderful', 0: 'neutral', -1:'terrible'})

    for idx, row in curr_df.iterrows():
        text = curr_df.review[idx]
        processed_text = process_text(text)

        pathway_dict['review'].append(text)
        pathway_dict['food_quality'].append(row['food_quality'])
        pathway_dict['service_quality'].append(row['service_quality'])
        pathway_dict['ambience_quality'].append(row['ambience_quality'])
        pathway_dict['rating'].append(row['rating'])

        for pnum in range(0, fa.n_components):
            args.component = pnum    
            pathway_scores = get_pathway_scores([processed_text])
            pathway_dict[f'pathway_{pnum}'].append(pathway_scores[0])
            
    
    pathway_df = pd.DataFrame(pathway_dict)

    ### for each pathway_num get the top 3 reviews that have the highest value for that pathway and the bottom 3 reviews that have the lowest value for that pathway ### 

    outfile = open(f'../distilbert_trained_results/yelp_test_pathway_extremes_examples_{args.fa_mode}_fa_{args.complexity}.txt', 'w')


    for pnum in range(0, fa.n_components):
        curr_df = pathway_df.sort_values(by=f'pathway_{pnum}', ascending=False)        

        outfile.write(f"Pathway {pnum}:\n")
        outfile.write("\nTop Reviews:\n")

        for idx, row in curr_df.head(3).iterrows():
            outfile.write(f"Pathway Score: {row[f'pathway_{pnum}']}\n")
            outfile.write(f"Review: {row['review']}\n\n")
            outfile.write(f"Food Quality: {row['food_quality']}, Service Quality: {row['service_quality']}, Ambience Quality: {row['ambience_quality']}, Rating: {row['rating']}\n")
            outfile.write("\n\n")


        outfile.write("\nBottom Reviews:\n")

        for idx, row in curr_df.tail(3).iterrows():
            outfile.write(f"Pathway Score: {row[f'pathway_{pnum}']}\n")
            outfile.write(f"Review: {row['review']}\n\n")
            outfile.write(f"Food Quality: {row['food_quality']}, Service Quality: {row['service_quality']}, Ambience Quality: {row['ambience_quality']}, Rating: {row['rating']}\n")
            outfile.write("\n")
        
        outfile.write("\n\n")
        outfile.write("------------------------------------------------------------------------------------------------------------------------------------------\n")
        outfile.write("\n\n")
        outfile.flush()

    outfile.close()


'''
TODOS: 

Identify the cases where the pathway 0's activations are actually zero/negligible and the results flip from adding in the activations of the other pathways.

Define a function that can retrieve cases where the input is the pathway number and the corresponding activation range, and the output is the corresponding review.

'''







if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', type=str, default='distilbert-base-uncased')
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--emb_dim', type=int, default=768)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--complexity', type=str, default='simple')
    parser.add_argument('--max_len', type=int, default=512)
    parser.add_argument('--sent_rep', type=str, default='cls')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--mode', type=str, default='predict')
    parser.add_argument('--component', type=int, default=0, help='Pathway component to analyze')
    parser.add_argument('--fa_mode', type=str, default='dev', help='Whether to fit the FA on the dev set or the test set activations')
    parser.add_argument('--max_reviews', type=int, default=0, help='Limit SHAP to first N reviews (0 = all)')
    args = parser.parse_args()

    set_seed(args.seed)

    if args.complexity == 'simple':
        args.hidden_dim = 6
    elif args.complexity == 'complex':
        args.hidden_dim = 64
    
    if 'dump' in args.mode:
        args.batch_size = 1
    

    args_dict   = vars(args)

    with open('../distilbert_trained_results/experiment_config.json', 'w') as f:
        json.dump(args_dict, f, indent=4)        

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    tokenizer                                          = AutoTokenizer.from_pretrained(args.model_name)

    training_loader, validation_loader, testing_loader, train_df, validation_df, test_df  = load_data(tokenizer, args)

    model = BERTClassifier(args)
    model.to(device)

    activations = {}

    # Register hooks on specific classifier submodules
    # Your classifier is: Linear(0), ReLU(1), Linear(2), ReLU(3), Linear(4)
    model.classifier[0].register_forward_hook(make_hook("classifier.linear0"))
    model.classifier[2].register_forward_hook(make_hook("classifier.linear2"))

    loss_function   = torch.nn.CrossEntropyLoss()
    optimizer       = torch.optim.Adam(params =  model.parameters(), lr=args.lr)

    best_accuracy    = 0.0

    ckpt_file = f'../ckpts/yelp_distilbert_trained_classifier_{args.complexity}.pt'
    
    try:
        model.load_state_dict(torch.load(ckpt_file, map_location=device))
        model.eval()
    except Exception as e:
        print("No existing checkpoint found, starting training from scratch. Error details:", e)
        print("Run with mode train first :", e)
        

    # Register hooks for all layers

    try:
        fa, pathways, fa.n_components, prop_var_exp, scaler = acts2paths(args)
    except Exception as e:
        print("Error in FA computation, proceeding without loading FA results. Error details:", e)
        print('It is posible the activations have not been created. You should run with mode "dump_yelp_act" first' )
        

    #### Training the BERT based classifier ####
    if args.mode == 'train':
        for epoch in range(args.epochs):
            print(f"Epoch {epoch+1}")
            train(model, training_loader, loss_function, optimizer, epoch)
            valid_accu = valid(model, validation_loader)

            if valid_accu > best_accuracy:
                best_accuracy = valid_accu
                torch.save(model.state_dict(), ckpt_file)
                print(f"Best Accuracy: {best_accuracy}")

    #### Using the predicted BERT model for predicting on the test/validation YELP dataset ####            
    elif args.mode == 'predict':

        model.load_state_dict(torch.load(ckpt_file, map_location=device))
        testing_accuracy    = valid(model, testing_loader)
        print(f"Testing Accuracy: {testing_accuracy}")
        validation_accuracy = valid(model, validation_loader)
        print(f"Validation Accuracy: {validation_accuracy}")
        # model.eval()

    #### Using the predicted BERT model for predicting on the generated GPT dataset ####            
    elif args.mode == 'predict-gpt':
        model.load_state_dict(torch.load(ckpt_file, map_location=device))

        df = pd.read_csv('../data/synthetic_gpt_reviews.csv')

        texts = df['review'].tolist()

        prediction_loader, pred_df = load_predict_data(texts, tokenizer, args)

        preds = predict(model, prediction_loader)

        df['rating'] = ['positive' if pred ==1 else 'negative' for pred in preds]            

        df.to_csv(f'../data/synthetic_gpt_reviews_and_labels.csv', index=False)

        pred_counter_dict = ddict(lambda: ddict(int))

        for idx, row in df.iterrows():
            fq, sq, aq = row['food_quality'], row['service_quality'], row['ambience_quality']
            pred_counter_dict[preds[idx]][(fq, sq, aq)] += 1
        
        pprint(pred_counter_dict)
        

    ## Dumps the attributes for the YELP test data (in a CSV FILE) and the corresponding attention for each word in the review (word-wise attention)
    elif args.mode == 'dump_yelp_attr':

        model.load_state_dict(torch.load(ckpt_file, map_location=device))
        model.eval()

        dump_attribute_df(test_df, model, testing_loader, tokenizer, args)


    ## Dumps the activations for the YELP test data (in a JSON FILE), each entry corresponds to the 780 activations of a single review (768 from DistilBERT + 6 from each hidden layer of the NN classifier)

    elif args.mode == 'dump_yelp_act':

        dump_activations(model, ckpt_file, testing_loader, validation_loader, training_loader, args)

    ## Dumps the activations for the synthetic GPT data (in a JSON FILE), each entry corresponds to the 780 activations of a single review (768 from DistilBERT + 6 from each hidden layer of the NN classifier)

    elif args.mode == 'dump_gpt_act':

        dump_gpt_activations(model, ckpt_file, args)

    ### Compute the associations of the pathway activations with the attributes for the YELP test data and compute the correlation between them, dump the results in a CSV file ### 

    elif args.mode == 'yelp_test_pathway_corr':

        
        attribute_df    = pd.read_csv(f'../distilbert_trained_results/yelp_test_attributes_{args.complexity}.csv')
        # remove the attention columns
        attn_cols       = [col for col in attribute_df.columns if 'attn_' in col]
        attribute_df    = attribute_df.drop(columns=attn_cols)


        pred_activations    = np.array(json.load(open(f'../distilbert_trained_results/yelp_test_NN_activations_{args.complexity}.json'))['hidden'])
        # targets             = np.array(json.load(open(f'../distilbert_trained_results/yelp_test_NN_activations_{args.complexity}.json'))['targets']) 

        pred_pathways       = fa.transform(scaler.transform(pred_activations))

        pathway_df = ddict(list)

        for idx in range(pred_pathways.shape[0]):
            for pnum in range(pred_pathways.shape[1]):
                pathway_df[f'pathway_{pnum}'].append(pred_pathways[idx][pnum])
        
        pathway_df = pd.DataFrame(pathway_df)

        attribute_cols = [col for col in attribute_df.columns if 'is_' in col] + ['predict_probability', 'predict_positive']
        # compute the correlation between the attributes and the pathways

        corr_dict = ddict(list)
        
        for pnum in range(fa.n_components):
            try:
                corr,sig  = pearsonr(attribute_df['is_positive'], pathway_df[f'pathway_{pnum}'])
                corr_dict['pathway'].append(pnum)
                corr_dict['correlation'].append(corr)
                corr_dict['p_value'].append(sig)
                print(f"Correlation between positive class and pathway {pnum}: {corr}")
            except Exception as e:
                print(e)
                

        corr_df = pd.DataFrame(corr_dict)
        corr_df.to_csv(f'../distilbert_trained_correlations/yelp_test_attribute_pathways_correlation_{args.fa_mode}_fa_{args.complexity}.csv', index=False)

    ### Compute the associations of the pathway activations with the attributes for the generated GPT sythetic  and compute the correlation between them, dump the results in a CSV file ### 
    elif args.mode == 'gpt_gen_pathway_corr':

        # fa, pathways, fa.n_components, prop_var_exp, scaler = acts2paths(args)
        
        attribute_df     = pd.read_csv(f'../data/synthetic_gpt_reviews_and_labels.csv')

        pred_activations  = np.array(json.load(open(f'../distilbert_trained_results/gpt_gen_NN_activations_{args.complexity}.json'))['hidden'])

        pred_pathways     = fa.transform(scaler.transform(pred_activations))

        pathway_df        = ddict(list)

        for idx in range(pred_pathways.shape[0]):
            for pnum in range(pred_pathways.shape[1]):
                pathway_df[f'pathway_{pnum}'].append(pred_pathways[idx][pnum])
        
        pathway_df = pd.DataFrame(pathway_df)

        columns = ['food_quality', 'service_quality', 'ambience_quality', 'cuisine', 'rating']

        curr_df      = attribute_df

        # replace the values in the columns with 1 if they are good and 0 if they are bad
        curr_df      = pd.get_dummies(curr_df, columns=columns)

        print(curr_df.columns)

        attribute_cols = ['food_quality_terrible', 'food_quality_wonderful', 'service_quality_terrible', 'service_quality_wonderful','ambience_quality_terrible', 'ambience_quality_wonderful','cuisine_American', 'cuisine_Italian', 'rating_positive']

        final_df    = pd.concat([curr_df[attribute_cols], pathway_df], axis=1)

        # compute the correlation between the attributes and the pathways
        corr_dict = ddict(list)


        for attr in attribute_cols:
            for pnum in range(fa.n_components):
                corr,sig  = pearsonr(final_df[attr], final_df[f'pathway_{pnum}'])

                corr_dict['attribute'].append(attr)
                corr_dict['pathway'].append(pnum)
                corr_dict['correlation'].append(corr)
                corr_dict['p_value'].append(sig)


                print(f"Correlation between {attr} and pathway {pnum}: {corr}")

        corr_df = pd.DataFrame(corr_dict)
        corr_df.to_csv(f'../distilbert_trained_correlations/gpt_gen_attribute_pathways_correlation_{args.fa_mode}_fa_{args.complexity}.csv', index=False)

    
    ### Use SHAP to compute the association of the pathway activations with the words in the reviews for the YELP test data, dump the results in a CSV file ###

    elif args.mode == 'SHAP-yelp-test':
        SHAP_yelp_test()

    ### Use SHAP to compute the association of the pathway activations with the words in the reviews for the GPT generated data and dump the results in a CSV file ###

    elif args.mode == 'SHAP-gpt-gen':
        SHAP_gpt_gen()

    ### Use SHAP for yelp train and dev reviews ###

    elif args.mode == 'SHAP-yelp-train':
        SHAP_yelp_train()

        ### Compute the logistic regression coefficients to get the importance of each pathway and dump the results in a CSV file ### 
        
        #### One of the simplest options to get a feeling for the "influence" of a given parameter in a linear classification model (logistic being one of those), is to consider the magnitude of its coefficient times the standard deviation of the corresponding parameter in the data.
        
    
    
    elif args.mode == 'gpt-salient-exs':
        obtain_gpt_salient_examples()
    
    elif args.mode == 'yelp-salient-exs':
        obtain_yelp_test_salient_examples()
        
    
    elif args.mode == 'do_lr':    
        get_lr_coefficients()

        #### Additional analysis results which are not included in the main paper but are in the supplementary material ####

    elif args.mode == 'both-corr':
        get_dataset_correlations()
        compare_correlations()
                
    elif args.mode == 'pathway_imp':
        compare_pathway_importance()