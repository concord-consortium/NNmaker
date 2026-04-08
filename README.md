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


## Repository Setup (CC Developers)

This is a Concord Consortium (CC) fork of [ShoRit/NNmaker](https://github.com/ShoRit/NNmaker). The two repos may diverge — CC-specific work lives here and is not necessarily submitted upstream.

### Remotes

After cloning this repo, add the upstream remote:

```
git remote add upstream https://github.com/ShoRit/NNmaker.git
```

This gives you:
- **origin** — `concord-consortium/NNmaker` (CC fork, where your PRs go)
- **upstream** — `ShoRit/NNmaker` (Ritam's repo)

### Branching workflow

Your local `main` tracks `origin/main`. CC-specific feature branches are created from `main` as usual:

```
git checkout main
git checkout -b NPW-123-my-feature
# ... work, commit, push to origin, PR into origin/main
```

#### Pulling changes from upstream

When Ritam makes changes you want in the CC fork:

```
git fetch upstream
git checkout main
git merge upstream/main   # or cherry-pick specific commits
git push origin main
```

#### Contributing back upstream

If you want to submit a PR to Ritam's repo, start your branch from `upstream/main` — not from `main` — so it stays free of CC-only changes:

```
git fetch upstream
git checkout -b fix-for-upstream upstream/main
# ... make changes, commit ...
git push upstream fix-for-upstream
# Open PR targeting upstream/main on ShoRit/NNmaker
```

To use those changes in the CC fork right away (without waiting for upstream acceptance), **merge** the branch into `main`:

```
git checkout main
git merge fix-for-upstream
git push origin main
```

Use `merge`, not `cherry-pick`. Merging preserves shared commit history, so when the PR is accepted upstream and you later `merge upstream/main`, git recognizes the common ancestors and avoids duplicate conflicts.

**Note:** If upstream squash-merges the PR, the shared history is lost (the squashed commit has no common ancestor with your original commits). To reconnect history cleanly:

```
git fetch upstream

# 1. Merge upstream history up to just before the squash commit.
#    This incorporates any other upstream changes first, isolating
#    those conflicts from the contributed work.
git checkout main
git merge <commit-before-squash>

# 2. Rebase the original branch so it descends from the squash commit.
#    The original commits drop away since they're already in the squash.
git checkout fix-for-upstream
git rebase upstream/main

# 3. Merge the rebased branch into main. This should be clean since
#    the only new commit is the squash, whose content is already in main.
git checkout main
git merge fix-for-upstream
git push origin main
```

This ensures future `merge upstream/main` operations recognize the shared ancestry and avoid duplicate conflicts.

Do not create a local `main` branch that tracks `upstream/main`. The local `main` should always track `origin/main`.


## Requirements

The packages required to run the code are present in the `requirements.txt` file:







