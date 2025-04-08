import pandas as pd
import numpy as np
import random
import re
import json
import argparse
import string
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

### set seed for reproducibility ###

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


class Triage(Dataset):
    def __init__(self, dataframe, tokenizer, max_len):
        self.len = len(dataframe)
        self.data = dataframe
        self.tokenizer = tokenizer
        self.max_len = max_len
        
    def __getitem__(self, index):
        title = str(self.data.clean_text[index])
        inputs = self.tokenizer.encode_plus(
            title,
            None,
            add_special_tokens=True,
            max_length=self.max_len,
            padding='max_length',
            return_token_type_ids=True,
            truncation=True
        )
        ids = inputs['input_ids']
        mask = inputs['attention_mask']

        return {
            'ids': torch.tensor(ids, dtype=torch.long),
            'mask': torch.tensor(mask, dtype=torch.long),
            'targets': torch.tensor(self.data.label[index], dtype=torch.long)
        } 
    
    def __len__(self):
        return self.len


def load_data(tokenizer, args):
    
    train_df                = pd.read_csv('../data/yelp_review_train.csv')
    test_df                 = pd.read_csv('../data/yelp_review_test.csv')

    train_df["clean_text"]  = train_df.text.map(process_text)
    test_df["clean_text"]   = test_df.text.map(process_text)

    train_df['label']       = train_df['rating'].map(lambda x: 1 if x == 'positive' else 0)
    test_df['label']        = test_df['rating'].map(lambda x: 1 if x == 'positive' else 0)

    validation_df           = train_df.sample(frac=0.1, random_state=42)
    train_df                = train_df.drop(validation_df.index)

    train_df                = train_df.reset_index(drop=True)
    validation_df           = validation_df.reset_index(drop=True)

    training_set            = Triage(train_df, tokenizer, args.max_len)
    validation_set          = Triage(validation_df, tokenizer, args.max_len)
    testing_set             = Triage(test_df, tokenizer, args.max_len)

    train_params            = {'batch_size': args.batch_size, 'shuffle': True, 'num_workers': 0}
    test_params             = {'batch_size': args.batch_size, 'shuffle': False, 'num_workers': 0}

    training_loader         = DataLoader(training_set, **train_params)
    validation_loader       = DataLoader(validation_set, **test_params)
    testing_loader          = DataLoader(testing_set, **test_params)

    return training_loader, validation_loader, testing_loader, train_df, validation_df, test_df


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

        return {'logits': logits, 'attentions': cls_token_attention}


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
                
                elif token.startswith('##') == False:                        
            
                    word = ''.join(curr_tokens)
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


    with open(f'../results/yelp_review.distilbert_frozen_classifier_{args.complexity}.attns.json', 'w') as f:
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
    
    attribute_df.to_csv(f'../results/yelp_review.attributes_distilbert_frozen_classifier_{args.complexity}.csv', index=False)
    

def hook_fn(module, input, output):
    activations[module] = output  # Store layer output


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
                    

        with open(f'../results/yelp_NN_activations_frozen_distilbert_{args.complexity}.json', 'w') as f:
            json.dump(test_activations, f, indent=4)


        

