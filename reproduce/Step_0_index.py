# from huggingface_hub import login
# your_token = "INPUT YOUR TOKEN HERE"
# login(your_token)

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


from minirag import MiniRAG
from minirag.llm import (
    openai_custom_complete,
    openai_embed,
)
from src.settings import settings

import argparse


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-32B-Instruct")
    parser.add_argument("--outputpath", type=str, default="./logs/Default_output.csv")
    parser.add_argument("--workingdir", type=str, default="./LiHua-World")
    parser.add_argument("--datapath", type=str, default="./dataset/LiHua-World/data/")
    parser.add_argument(
        "--querypath", type=str, default="./dataset/LiHua-World/qa/query_set.csv"
    )
    args = parser.parse_args()
    return args

args = get_args()

# args = (
#     argparse.ArgumentParser(description="microsoft/Phi-3.5-mini-instruct")
#     .add_argument("--model", type=str, default="PHI")
#     .add_argument("--outputpath", type=str, default="./logs/Default_output.csv")
#     .add_argument("--workingdir", type=str, default="./LiHua-World")
#     .add_argument("--datapath", type=str, default="./dataset/LiHua-World/data/")
#     .add_argument(
#         "--querypath", type=str, default="./dataset/LiHua-World/qa/query_set.csv"
#     )
#     .parse_args()
# )

LLM_MODEL = args.model
WORKING_DIR = args.workingdir
DATA_PATH = args.datapath
QUERY_PATH = args.querypath
OUTPUT_PATH = args.outputpath
print("USING LLM:", LLM_MODEL)
print("USING WORKING DIR:", WORKING_DIR)

if not os.path.exists(WORKING_DIR):
    os.mkdir(WORKING_DIR)

rag = MiniRAG(
    working_dir=WORKING_DIR,
    llm_model_func=openai_custom_complete,
    llm_model_max_token_size=200,
    llm_model_name=LLM_MODEL,
    llm_model_max_async=settings.openai_llm_max_async,
    embedding_func=openai_embed,
    embedding_func_max_async=settings.openai_emb_max_async,
)


# Now indexing
def find_txt_files(root_path):
    txt_files = []
    for root, dirs, files in os.walk(root_path):
        for file in files:
            if file.endswith(".txt"):
                txt_files.append(os.path.join(root, file))
    return txt_files


WEEK_LIST = find_txt_files(DATA_PATH)
contents = []
for idx, week_path in enumerate(WEEK_LIST):
    print(f"{idx}/{len(WEEK_LIST)}")
    with open(week_path) as f:
        contents.append(f.read())

if contents:
    rag.insert(contents)
