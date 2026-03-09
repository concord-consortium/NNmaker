import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import transformers
from transformers import AutoTokenizer, AutoModel
from helper import *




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


def load_predict_data(texts, tokenizer, args):

    pred_df                 = pd.DataFrame(texts, columns=['text'])
    pred_df["clean_text"]   = pred_df.text.map(process_text)
    pred_df['label']        = 0

    prediction_set          = Triage(pred_df, tokenizer, args.max_len)

    pred_params             = {'batch_size': args.batch_size, 'shuffle': False, 'num_workers': 0}

    prediction_loader       = DataLoader(prediction_set, **pred_params)

    return prediction_loader, pred_df




def get_single_instance(text, tokenizer, args):
    max_len = args.max_len

    inputs = tokenizer.encode_plus(
            text,
            None,
            add_special_tokens=True,
            max_length=max_len,
            padding='max_length',
            return_token_type_ids=True,
            truncation=True
        )
    
    ids     = inputs['input_ids']
    mask    = inputs['attention_mask']

    return {
        'ids': torch.tensor(ids, dtype=torch.long),
        'mask': torch.tensor(mask, dtype=torch.long)
    }


#### For Static Embeddings #####

class TextDataset(Dataset):
    def __init__(self, X, y, vocab2idx):

        X = [[vocab2idx.get(word, vocab2idx['<OOV>']) for word in text.split()] for text in X]
        
        self.X = torch.tensor(X, dtype=torch.long)
        self.y = torch.tensor(y, dtype=torch.long)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        # return self.X[idx], self.y[idx]
        return {
            'ids': torch.tensor(self.X[idx], dtype=torch.long),
            'mask': torch.tensor([1 if id_ != 0 else 0 for id_ in self.X[idx]], dtype=torch.long),
            'targets': torch.tensor(self.y[idx], dtype=torch.long)
        }


### load the Glove Vectors



def load_glove_vectors(glove_filepath):

    """
    Loads GloVe vectors into a dictionary.
    """

    glove_content = open(glove_filepath, 'r', encoding='utf8').read()
    
    vocab         = {'<PAD>': np.zeros(300), '<OOV>': np.random.randn(300).astype(np.float32)}  # Initialize with padding and OOV tokens
    
    for line in glove_content.split('\n'):
        values = line.split()
        if len(values) > 0:
            word = values[0]
            coefs = np.asarray(values[1:], dtype='float32')
            # embeddings_index[word] = coefs
            vocab[word] = coefs

    vocab2idx               = {word: idx for idx, word in enumerate(vocab.keys())}  # +2 for padding and OOV tokens
    # vocab                   = embeddings_index
    embedding_dim           = 300
    num_embeddings          = len(vocab)  # +2 for padding and OOV tokens
    embedding_matrix        = torch.zeros((num_embeddings, embedding_dim))

    for word, idx in vocab.items():
        if word in vocab:
            embedding_matrix[idx] = torch.tensor(vocab[word], dtype=torch.float32)
        
    embedding_matrix         = torch.tensor(embedding_matrix, dtype=torch.float32)

    return embedding_matrix, vocab2idx



def load_static_data(args, vocab2idx):
    
    train_df                = pd.read_csv('../data/yelp_review_train.csv')
    test_df                 = pd.read_csv('../data/yelp_review_test.csv')

    train_df["clean_text"]  = train_df.text.map(process_static_text)
    test_df["clean_text"]   = test_df.text.map(process_static_text)

    train_df['label']       = train_df['rating'].map(lambda x: 1 if x == 'positive' else 0)
    test_df['label']        = test_df['rating'].map(lambda x: 1 if x == 'positive' else 0)

    validation_df           = train_df.sample(frac=0.1, random_state=42)
    train_df                = train_df.drop(validation_df.index)

    train_df                = train_df.reset_index(drop=True)
    validation_df           = validation_df.reset_index(drop=True)

    X_train, X_val, X_test   = list(train_df.clean_text), list(validation_df.clean_text), list(test_df.clean_text)
    y_train, y_val, y_test   = list(train_df.label), list(validation_df.label), list(test_df.label)

    # X_train, X_val, y_train, y_val = train_test_split(encoded_texts, labels, test_size=0.3, random_state=42)
    training_loader          = DataLoader(TextDataset(X_train, y_train, vocab2idx), batch_size=args.batch_size, shuffle=True)
    validation_loader        = DataLoader(TextDataset(X_val, y_val, vocab2idx), batch_size=args.batch_size)
    testing_loader           = DataLoader(TextDataset(X_test, y_test, vocab2idx), batch_size=args.batch_size)


    return training_loader, validation_loader, testing_loader, train_df, validation_df, test_df

