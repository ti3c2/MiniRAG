# from huggingface_hub import login
# your_token = "INPUT YOUR TOKEN HERE"
# login(your_token)

import sys
import os

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


from minirag import MiniRAG
from minirag.llm import (
    gpt_4o_mini_complete,
    hf_embed,
    openai_custom_complete,
)
from minirag.utils import EmbeddingFunc
from transformers import AutoModel, AutoTokenizer

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

os.environ.setdefault("HF_HUB_TIMEOUT", "30")


@retry(
    reraise=True,
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=2, max=20),
    retry=retry_if_exception_type((httpx.ReadTimeout, TimeoutError, OSError)),
)
def load_tokenizer(model_name: str):
    return AutoTokenizer.from_pretrained(model_name)


@retry(
    reraise=True,
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=2, max=20),
    retry=retry_if_exception_type((httpx.ReadTimeout, TimeoutError, OSError)),
)
def load_embed_model(model_name: str):
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    return model

import argparse


def get_args():
    parser = argparse.ArgumentParser(description="microsoft/Phi-3.5-mini-instruct")
    parser.add_argument("--model", type=str, default="PHI")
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

tokenizer = load_tokenizer(EMBEDDING_MODEL)
embed_model = load_embed_model(EMBEDDING_MODEL)

rag = MiniRAG(
    working_dir=WORKING_DIR,
    # llm_model_func=hf_model_complete,
    llm_model_func=openai_custom_complete,
    llm_model_max_token_size=200,
    llm_model_name=LLM_MODEL,
    embedding_func=EmbeddingFunc(
        embedding_dim=384,
        max_token_size=1000,
        func=lambda texts: hf_embed(
            texts,
            tokenizer=tokenizer,
            embed_model=embed_model,
        ),
    ),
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
for WEEK in WEEK_LIST:
    id = WEEK_LIST.index(WEEK)
    print(f"{id}/{len(WEEK_LIST)}")
    with open(WEEK) as f:
        rag.insert(f.read())
