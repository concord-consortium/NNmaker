import os
import time
import json
import pandas as pd
import numpy as np
from collections import defaultdict as ddict
import random
from pprint import pprint
import uuid
import argparse
from tqdm import tqdm
import torch
import wandb
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments, AutoConfig, AutoModelForSeq2SeqLM, Seq2SeqTrainingArguments, Seq2SeqTrainer, DataCollatorForSeq2Seq, pipeline, Conversation
from datasets import load_dataset, Dataset, load_metric, disable_caching
from sklearn.metrics import f1_score, accuracy_score
import deepspeed
import transformers
import openai
import asyncio
from typing import Any
import argparse
from ast import literal_eval as make_tuple

## PLEASE SPECIFY YOUR ORGANIZATION AND API KEYS HERE ##

openai.organization = ""
openai.api_key = ""

disable_caching()

def seed_everything(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True
    torch.cuda.manual_seed_all(seed)
    transformers.set_seed(seed)

def get_synthetic_data():                

    review_dict     = ddict(list)        

    for location in ['urban', 'suburban', 'rural']:
        for cuisine in ["Japanese", "Indian", "Mexican", "Italian", "American", "Thai"]:
            for food_quality in ["wonderful", "terrible"]:
                for service_quality in ["wonderful", "terrible"]:
                    for ambience_quality in ["wonderful", "terrible"]:

                        print(f"Generating reviews for {cuisine} in {location} with food quality {food_quality}, service quality {service_quality}, ambience quality {ambience_quality}")
                        time.sleep(1)  # to avoid rate limiting

                        try:

                            input_text = f"I want to generate 3 short reviews (fewer than 80 words) for a restaurant that serves {cuisine} food in {location} USA where the food quality is {food_quality}, the service quality is {service_quality}, and the ambience is {ambience_quality}. The reviews should vary in professional tone, writing style, and content, including the name of the restaurant, its location, and the type of food served. Each review should be nested within the <review> and </review> tags."

                            response = openai.ChatCompletion.create(
                                model=args.model_name,
                                messages=[
                                        {"role": "system", "content": "You are a helpful agent that produces consistent and structured output.\n"},
                                        {"role": "user",   "content": f"{input_text}"},
                                    ],
                                temperature=0,
                            )

                            gen_response = response["choices"][0]["message"]["content"]

                            ### extract reviews from the response under the <review> tags

                            reviews = []
                            start_tag = "<review>"
                            end_tag = "</review>"
                            start = 0

                            while True:
                                start = gen_response.find(start_tag, start)
                                if start == -1:
                                    break
                                end = gen_response.find(end_tag, start)
                                if end == -1:
                                    break
                                review = gen_response[start + len(start_tag):end].strip()
                                reviews.append(review)
                                start = end + len(end_tag)

                            
                            for review in reviews:
                                review_dict['review'].append(review)
                                review_dict['food_quality'].append(food_quality)
                                review_dict['service_quality'].append(service_quality)
                                review_dict['ambience_quality'].append(ambience_quality)
                                review_dict['cuisine'].append(cuisine)
                                review_dict['city_location'].append(location)

                        except Exception as e:
                            print(f"Error generating review for {cuisine} in {location} with food quality {food_quality}, service quality {service_quality}, ambience quality {ambience_quality}: {e}")
                            continue
            
    review_df = pd.DataFrame(review_dict)
    review_df.to_csv("../data/synthetic_restaurant_reviews_2.csv", index=False)
    review_df.head()

    


def rate_test_data():                

    test_df = pd.read_csv("../data/yelp_review_test.csv")
    ruca_df = pd.read_csv("../data/RUCA-codes.csv")

    try:
        saved_df     = pd.read_csv('../data/yelp_review_test_gpt_rated.csv')
        saved_ids    = set(saved_df['idx'].tolist())
    except:
        saved_ids    = set()

    zip2ruca = {}

    for idx, row in ruca_df.iterrows():

        # ZIPCode,State,ZIPCodeType,POName,PrimaryRUCA,SecondaryRUCA

        if row['PrimaryRUCA'] >=1 and row['PrimaryRUCA'] <= 3:
            zip2ruca[row['ZIPCode']] = 'urban'
        elif row['PrimaryRUCA'] >=4 and row['PrimaryRUCA'] <= 6:
            zip2ruca[row['ZIPCode']] = 'suburban'
        elif row['PrimaryRUCA'] >=7 and row['PrimaryRUCA'] <= 10:
            zip2ruca[row['ZIPCode']] = 'rural'
    
    
    test_reviews_dict = ddict(list)

    for idx, row in test_df.iterrows():

        if idx in saved_ids: continue

        zipcode= int(row['postal_code'])

        if zipcode in zip2ruca:

            american_flag = 0
            italian_flag  = 0
            mexican_flag  = 0
            change_flag   = 0

            cats = row['categories'].strip()

            if "American (New)" in cats or "American (Traditional)" in cats:
                american_flag = 1
                change_flag = 1

            if "Italian" in cats:
                italian_flag = 1
                change_flag = 1
                
            if "Mexican" in cats:
                mexican_flag = 1
                change_flag = 1

            if change_flag == 1:

                try:
                    review      = row['text']
                    input_text  = f"{review}.\n Analyse the review and rate it for food quality, service quality, and ambience. For each dimension rate the review as wonderful (1), terrible (-1) or neutral (0), i.e., there is not enough information. Generate only the rating as a tuple, in the format (food quality, service quality, ambience quality) with the assigned ratings as numbers and nothing else."

                    response = openai.ChatCompletion.create(
                        model=args.model_name,
                        messages=[
                                {"role": "system", "content": "You are a helpful agent that produces consistent and structured output.\n"},
                                {"role": "user",   "content": f"{input_text}"},
                            ],
                        temperature=0,
                    )

                    gen_response = response["choices"][0]["message"]["content"]

                    print(review)
                    print(gen_response)

                    fq, sq, aq = make_tuple(gen_response.strip())

                    cols = "name,address,city,state,postal_code,latitude,longitude,stars,categories,review_stars,useful,funny,cool,date,num_sentences,num_words,year,rating,holc_grade".split(",")

                    for col in cols:
                        test_reviews_dict[col].append(row[col])
                        
                    test_reviews_dict['idx'].append(idx)
                    test_reviews_dict['review'].append(row['text'])
                    test_reviews_dict['location'].append(zip2ruca[zipcode])
                    test_reviews_dict['american'].append(american_flag)
                    test_reviews_dict['italian'].append(italian_flag)
                    test_reviews_dict['mexican'].append(mexican_flag)
                    test_reviews_dict['food_quality'].append(fq)
                    test_reviews_dict['service_quality'].append(sq)
                    test_reviews_dict['ambience_quality'].append(aq)
                    
                except Exception as e:
                    continue
            

            if idx % 50 == 0:
                print(f"Processed {idx} reviews")

                test_df = pd.DataFrame(test_reviews_dict)

                try:
                    saved_df = pd.read_csv('../data/yelp_review_test_gpt_rated.csv')
                    combined_df = pd.concat([saved_df, test_df], ignore_index=True)
                except Exception as e:
                    combined_df = test_df

                combined_df.to_csv('../data/yelp_review_test_gpt_rated.csv', index=False)

                test_reviews_dict = ddict(list)

                time.sleep(2)
        

    test_df = pd.DataFrame(test_reviews_dict)
    saved_df = pd.read_csv('../data/yelp_review_test_gpt_rated.csv')
    combined_df = pd.concat([saved_df, test_df], ignore_index=True)
    combined_df.to_csv('../data/yelp_review_test_gpt_rated.csv', index=False)
    
    print(f"Total test reviews processed: {len(combined_df)}")


 
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="gpt-4o")
    parser.add_argument("--step",       type=str, default="rate", required=True)
    args = parser.parse_args()
    seed_everything(42)

    # get_synthetic_data()

    if args.step == "rate":
        rate_test_data()
    
    if args.step == "generate":
        get_synthetic_data()

