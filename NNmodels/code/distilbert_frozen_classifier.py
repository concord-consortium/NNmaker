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

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import transformers
from transformers import AutoTokenizer, AutoModel

from helper import *
from dataloader import *

import shap

### set seed for reproducibility ###



class BERTClassifier(torch.nn.Module):
    def __init__(self, args):
        super(BERTClassifier, self).__init__()
        self.model = AutoModel.from_pretrained(args.model_name)
        for param in self.model.parameters():
            param.requires_grad = False

        self.args = args
        
        # if args.complexity      == 'simple':
        #     nn_clf = MLPClassifier(hidden_layer_sizes=(6,6), max_iter=100, activation='relu')
        # elif args.complexity    == 'complex':
        #     nn_clf = MLPClassifier(hidden_layer_sizes=(64,64), max_iter=100, activation='relu')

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

        return {'logits': logits, 'attentions': cls_token_attention, 'hidden': output_embs}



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


    with open(f'../distilbert_results/yelp_review.distilbert_frozen_classifier_{args.complexity}.attns.json', 'w') as f:
        json.dump(datawise_attentions, f, indent=4)


    for word_idx in range(0, 256):
        attn_arr        = []
        for sent_idx in datawise_attentions:
            if word_idx in datawise_attentions[sent_idx]:
                attn_arr.append(datawise_attentions[sent_idx][word_idx]['attn'])
            else:
                attn_arr.append(0)

        attribute_df[f'attn_{word_idx}'] = attn_arr

    # test_df['y_true'] = y_true
    # test_df['y_pred'] = y_pred

    attribute_df['is_positive']              = y_true
    attribute_df['predict_positive']         = y_pred
    attribute_df['predict_probability']      = y_pred_probs

    # how to keep only specific columns in the dataframe
    
    attribute_df.to_csv(f'../distilbert_results/yelp_review.attributes_distilbert_frozen_classifier_{args.complexity}.csv', index=False)
    

def dump_pathwise_attn(test_df, model, testing_loader, tokenizer, args):

    y_true       = []
    y_pred       = []
    y_pred_probs = []

    datawise_attentions = ddict(list)
    max_words   = 256

    model.eval()

    instancewise_activations = json.load(open(f'../distilbert_results/yelp_NN_activations_frozen_distilbert_{args.complexity}.json', 'r'))['hidden']

    pathway_loadings         = pd.read_csv(f'../distilbert_results/pathway_loadings.csv')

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
    datawise_attentions.to_csv(f'../distilbert_results/yelp_review.pathwise_attns_distilbert_frozen_classifier_{args.complexity}.csv', index=False)

    # with open(f'../distilbert_results/yelp_review.pathwise_attns_distilbert_frozen_classifier_{args.complexity}.json', 'w') as f:
    #     json.dump(datawise_attentions, f, indent=4)


def hook_fn(module, input, output):
    activations[module] = output  # Store layer output


def acts2paths(args):

    test_activations = json.load(open(f'../distilbert_results/yelp_NN_activations_frozen_distilbert_{args.complexity}.json'))['hidden']

    # import pdb; pdb.set_trace()

    fa, pathways, fa.n_components, prop_var_exp = fa_pathways(np.array(test_activations), explained_variance_required=0.9)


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



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', type=str, default='distilbert-base-uncased')
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--emb_dim', type=int, default=768)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--complexity', type=str, default='simple')
    parser.add_argument('--max_len', type=int, default=256)
    parser.add_argument('--sent_rep', type=str, default='cls')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--mode', type=str, default='predict')
    parser.add_argument('--component', type=int, default=0, help='Pathway component to analyze')
    args = parser.parse_args()

    print(args)

    set_seed(args.seed)

    if args.complexity == 'simple':
        args.hidden_dim = 6
    elif args.complexity == 'complex':
        args.hidden_dim = 64
    
    if 'dump' in args.mode:
        args.batch_size = 1


    device                                             = torch.device("cuda" if torch.cuda.is_available() else "cpu")   
    # device                                             = torch.device("cpu")                   

    tokenizer                                          = AutoTokenizer.from_pretrained(args.model_name)

    training_loader, validation_loader, testing_loader, train_df, validation_df, test_df  = load_data(tokenizer, args)

    model = BERTClassifier(args)
    model.to(device)

    # import pdb; pdb.set_trace()
    activations = {}

    for name, layer in model.named_children():
        if name == 'classifier':
            for name2, layer2 in layer.named_children():
                layer2.register_forward_hook(hook_fn)
            # layer.register_forward_hook(hook_fn)
    
    loss_function   = torch.nn.CrossEntropyLoss()
    optimizer       = torch.optim.Adam(params =  model.parameters(), lr=args.lr)

    best_accuracy    = 0.0

    ckpt_file = f'../ckpts/yelp_distilbert_frozen_classifier_{args.complexity}.pt'
    
    # Register hooks for all layers


    if args.mode == 'train':

        for epoch in range(args.epochs):
            print(f"Epoch {epoch+1}")
            train(model, training_loader, loss_function, optimizer, epoch)
            valid_accu = valid(model, validation_loader)

            if valid_accu > best_accuracy:
                best_accuracy = valid_accu
                torch.save(model.state_dict(), ckpt_file)
                print(f"Best Accuracy: {best_accuracy}")
            
    elif args.mode == 'predict':

        model.load_state_dict(torch.load(ckpt_file))

        testing_accuracy    = valid(model, testing_loader)

        print(f"Testing Accuracy: {testing_accuracy}")

        validation_accuracy = valid(model, validation_loader)

        print(f"Validation Accuracy: {validation_accuracy}")
        # model.eval()


    elif args.mode == 'dump_attr':

        model.load_state_dict(torch.load(ckpt_file))
        model.eval()

        dump_attribute_df(test_df, model, testing_loader, tokenizer, args)

    elif args.mode == 'dump_act':

        model.load_state_dict(torch.load(ckpt_file))
        model.eval()

        test_activations        = {'hidden':[]}

        with torch.no_grad():
            for _, data in enumerate(testing_loader, 0):

                tot_activations = []
                ids             = data['ids'].to(device, dtype = torch.long)
                mask            = data['mask'].to(device, dtype = torch.long)
                targets         = data['targets'].to(device, dtype = torch.long)
                output_dict     = model(ids, mask)

                # import pdb; pdb.set_trace()
                
                layer_cnt       = 0
                
                for layer, activation in activations.items():
                    if layer_cnt in [0, 2]:
                        tot_activations.extend(activation.squeeze().cpu().numpy().tolist())
                    layer_cnt += 1
                
                test_activations['hidden'].append(tot_activations)
                    

        with open(f'../distilbert_results/yelp_NN_activations_frozen_distilbert_{args.complexity}.json', 'w') as f:
            json.dump(test_activations, f, indent=4)


    elif args.mode == 'dump_path_attn':
        
        model.load_state_dict(torch.load(ckpt_file))
        model.eval()

        dump_pathwise_attn(test_df, model, testing_loader, tokenizer, args)



    elif args.mode == 'SHAP-all':

        fa = acts2paths(args)

        model.eval()

        print(f"Fitted FA with {fa.n_components} components")

        labels = ['negative', 'positive']
        # Explain using SHAP

        masker = shap.maskers.Text(tokenizer=tokenizer)

        word_associations = ddict(list)

        for pnum in range(0, fa.n_components):
            args.component = pnum    
            # Now explicitly use the correct Explainer
            explainer = shap.Explainer(get_pathway_scores, masker=masker)
            # explainer = shap.Explainer(get_pathway_scores)

            texts = test_df['clean_text'].tolist()
            for sent_id, text in enumerate(texts):
                print(f"Processing sentence {sent_id} for pathway {pnum}", end='\r')

                unmasked_value  = get_pathway_prediction(text)
                activations     = {}
                shap_results    = explainer([text])

                # Get the pathway score for the text
                # import pdb; pdb.set_trace()
                tokens  =   tokenizer.tokenize(text)
                tokens  =   ['[CLS]'] + tokens + ['[SEP]']
                
                words   = shap_results.data[0]
                scores  = shap_results.values[0]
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

        word_associations = pd.DataFrame(word_associations)
        word_associations.to_csv(f'../distilbert_results/yelp_review.shap_pathway_associations_{args.complexity}.csv', index=False)


    elif args.mode == 'SHAP-inspect':

        fa = acts2paths(args)

        model.eval()

        print(f"Fitted FA with {fa.n_components} components")

        labels = ['negative', 'positive']
        # Explain using SHAP

        masker = shap.maskers.Text(tokenizer=tokenizer)

        word_associations = ddict(list)

        df = pd.read_csv('../data/yelp_review_inspect.csv')

        for pnum in range(0, fa.n_components):
            args.component = pnum    
            # Now explicitly use the correct Explainer
            explainer = shap.Explainer(get_pathway_scores, masker=masker)
            # explainer = shap.Explainer(get_pathway_scores)

            for idx, row in df.iterrows():

                sent_id = idx
                text = row['Sample Reviews']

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
                    
                    for col in "Food Item,Overall rating,Overall key words,Food rating,Food key words,Service rating,Service key words,Overall".split(','):
                        word_associations[col].append(row[col])
                    
                    cnt += 1

        word_associations = pd.DataFrame(word_associations)
        word_associations.to_csv(f'../distilbert_results/yelp_review_inspect.shap_pathway_associations_{args.complexity}.csv', index=False)



    elif args.mode == 'SHAP-test':

        fa = acts2paths(args)

        model.eval()

        print(f"Fitted FA with {fa.n_components} components")

        labels = ['negative', 'positive']
        # Explain using SHAP

        masker = shap.maskers.Text(tokenizer=tokenizer)

        word_associations = ddict(list)

        eps = 1e-10

        for pnum in range(0, fa.n_components):
            args.component = pnum    
            # Now explicitly use the correct Explainer
            explainer = shap.Explainer(get_pathway_scores, masker=masker)
            # explainer = shap.Explainer(get_pathway_scores)
            texts = ['we love the pizza here', 'we hate the pizza here','best pizza in town', 'worst pizza in town', 'we used to love the pizza here but now we do not', 'we used to hate the pizza here but now we do not', 'we adore the brownies here', 'we abhore the brownies here' ]
            # outputs = ['positive', 'negative', 'positive', 'negative']

            # texts = test_df['clean_text'].tolist()
            for sent_id, text in enumerate(texts):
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
                    cnt += 1
                
        word_associations = pd.DataFrame(word_associations)
        word_associations.to_csv(f'../distilbert_results/yelp_review_with_tokens_results.csv')
        


        



        

