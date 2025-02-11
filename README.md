# NNmaker
Neural Network Maker for visualizing neural pathways


The repository has two main components:

## Model Training

The code for training neural network models on our predefined datasets, designing attributes file, and storing the activations of our model is present in the NNmodels directory. 

```
|-- NNmaker
|   |-- NNmodels
|   |   |-- code
|   |   |-- data
|   |   |-- results
```

`'code'` contains the code for training the models, `'data'` contains the datasets, and `'results'` contains the trained models and their activations.


We store the yelp review dataset in the `'data'` directory which is already split into test and train sets. 
The code for training the model(s) is present in the `code` directory. Presently it has only the unigram model for training.

To run the code for training the models, simply use the command:

```python3 unigram_NN_classifier.py  --step train``` 

The results of the training will create the attributes file and the activations of the model will be stored in the `results` directory.


## Pathway Analysis

Having obtained the attributes.csv file and the activations.json file in the `'results`' directory, we can now visualize the neural pathways of the model using the NeuralPathways tool.

```
|-- NNmaker 
|   |-- NeuralPathways
|   |-- main.py
```

The `main.py` file is the main entry point for the NeuralPathways tool. Launching it will open a GUI that allows you to visualize the neural pathways of the model.

The main steps are:

1. First load the attributes.csv file into the Attributes tab; the CSV file in question is `'NNmaker/NNmodels/results/yelp_review.attributes.with-unigram.csv`'

2. Load the attributes.json file into the Extract tab; the JSON file in question is  `'NNmaker/NNmodels/results/yelp_NN_activations_simple.json`' and click on the Extract Pathways button to extract the pathways. This will also create a loadings file which correlates the extent of the pathways with each node in the Neural Network.

3. Finally having extracted the pathways, we dump the alignments between the attributes and the pathways into a JSON file. 

All the results of the pathway analysis will be stored in the `NNmodels/results` directory.


## Requirements

The packages required to run the code are present in the `requirements.txt` file:









