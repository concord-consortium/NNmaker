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
            pad_to_max_length=True,
            # padding='max_length',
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

    return training_loader, validation_loader, testing_loader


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
        output_embs     = self.model(input_ids=input_ids, attention_mask=attention_mask)[0]

        # based on how we want to obtain the sentence representation, we either take the [CLS] token or the max pooling of the last hidden states

        if self.args.sent_rep == 'cls':
            hidden_state    = output_embs[:, 0, :]  # [CLS] token
        elif self.args.sent_rep == 'max':
            hidden_state    = torch.max(output_embs, dim=1).values  # max pooling
        
        logits          = self.classifier(hidden_state)
        return logits


def calcuate_accu(big_idx, targets):
    n_correct = (big_idx==targets).sum().item()
    return n_correct

def train(model, training_loader, loss_function, optimizer, epoch):
    tr_loss = 0
    n_correct = 0
    nb_tr_steps = 0
    nb_tr_examples = 0
    model.train()

    for data in tqdm(training_loader):
        ids         = data['ids'].to(device, dtype = torch.long)
        mask        = data['mask'].to(device, dtype = torch.long)
        targets     = data['targets'].to(device, dtype = torch.long)

        outputs     = model(ids, mask)
        loss        = loss_function(outputs, targets)
        tr_loss     += loss.item()

        big_val, big_idx = torch.max(outputs.data, dim=1)
        n_correct += calcuate_accu(big_idx, targets)

        nb_tr_steps += 1
        nb_tr_examples+=targets.size(0)
        
        optimizer.zero_grad()
        loss.backward()
        # # When using GPU
        optimizer.step()

    print(f'The Total Accuracy for Epoch {epoch}: {(n_correct*100)/nb_tr_examples}')
    epoch_loss = tr_loss/nb_tr_steps
    epoch_accu = (n_correct*100)/nb_tr_examples
    print(f"Training Loss Epoch: {epoch_loss}")
    print(f"Training Accuracy Epoch: {epoch_accu}")


def valid(model, testing_loader):
    model.eval()
    n_correct = 0; n_wrong = 0; total = 0
    tr_loss = 0
    nb_tr_steps = 0
    nb_tr_examples = 0
    with torch.no_grad():
        for _, data in enumerate(testing_loader, 0):
            ids = data['ids'].to(device, dtype = torch.long)
            mask = data['mask'].to(device, dtype = torch.long)
            targets = data['targets'].to(device, dtype = torch.long)
            outputs = model(ids, mask).squeeze()
            loss = loss_function(outputs, targets)
            tr_loss += loss.item()
            big_val, big_idx = torch.max(outputs.data, dim=1)
            n_correct += calcuate_accu(big_idx, targets)

            nb_tr_steps += 1
            nb_tr_examples+=targets.size(0)

    epoch_loss = tr_loss/nb_tr_steps
    epoch_accu = (n_correct*100)/nb_tr_examples
    print(f"Validation Loss Epoch: {epoch_loss}")
    print(f"Validation Accuracy Epoch: {epoch_accu}")
    
    return epoch_accu


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', type=str, default='distilbert-base-uncased')
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--emb_dim', type=int, default=768)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--complexity', type=str, default='simple')
    parser.add_argument('--max_len', type=int, default=256)
    parser.add_argument('--sent_rep', type=str, default='cls')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)

    if args.complexity == 'simple':
        args.hidden_dim = 6
    elif args.complexity == 'complex':
        args.hidden_dim = 64


    device                                             = torch.device("cuda" if torch.cuda.is_available() else "cpu")                      

    tokenizer                                          = AutoTokenizer.from_pretrained(args.model_name)

    training_loader, validation_loader, testing_loader = load_data(tokenizer, args)

    model = BERTClassifier(args)
    model.to(device)

    loss_function   = torch.nn.CrossEntropyLoss()
    optimizer       = torch.optim.Adam(params =  model.parameters(), lr=args.lr)

    best_accuracy    = 0.0
    
    for epoch in range(args.epochs):
        print(f"Epoch {epoch+1}")
        train(model, training_loader, loss_function, optimizer, epoch)
        valid_accu = valid(model, validation_loader)

        if valid_accu > best_accuracy:
            best_accuracy = valid_accu
            torch.save(model.state_dict(), f'../ckpts/yelp_distilbert_frozen_classifier_{args.complexity}.pt')
            print(f"Best Accuracy: {best_accuracy}")
        


 