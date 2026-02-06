# from huggingface_hub import login
# your_token = "INPUT YOUR TOKEN HERE"
# login(your_token)

import sys
import os
import asyncio

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


import csv
from tqdm.asyncio import tqdm_asyncio
from minirag import MiniRAG, QueryParam
from minirag.llm import (
    openai_custom_complete,
    openai_embed,
)
from src.settings import settings

import argparse


def get_args():
    parser = argparse.ArgumentParser(description="MiniRAG")
    parser.add_argument("--model", type=str, default=settings.openai_model)
    parser.add_argument("--outputpath", type=str, default="./logs/Default_output.csv")
    parser.add_argument("--workingdir", type=str, default="./LiHua-World")
    parser.add_argument("--datapath", type=str, default="./dataset/LiHua-World/data/")
    parser.add_argument(
        "--querypath", type=str, default="./dataset/LiHua-World/qa/query_set.csv"
    )
    args = parser.parse_args()
    return args


args = get_args()


# if args.model == "PHI":
#     LLM_MODEL = "microsoft/Phi-3.5-mini-instruct"
# elif args.model == "GLM":
#     LLM_MODEL = "THUDM/glm-edge-1.5b-chat"
# elif args.model == "MiniCPM":
#     LLM_MODEL = "openbmb/MiniCPM3-4B"
# elif args.model == "qwen":
#     LLM_MODEL = "Qwen/Qwen2.5-3B-Instruct"
# else:
#     print("Invalid model name")
#     exit(1)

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
    embedding_func=openai_embed,
)

# Now QA
QUESTION_LIST = []
GA_LIST = []
with open(QUERY_PATH, mode="r", encoding="utf-8") as question_file:
    reader = csv.DictReader(question_file)
    for row in reader:
        QUESTION_LIST.append(row["Question"])
        GA_LIST.append(row["Gold Answer"])


async def run_experiment(output_path):
    headers = ["Question", "Gold Answer", "minirag"]

    q_already = []
    if os.path.exists(output_path):
        with open(output_path, mode="r", encoding="utf-8") as question_file:
            reader = csv.DictReader(question_file)
            for row in reader:
                q_already.append(row["Question"])

    row_count = len(q_already)
    print("row_count", row_count)

    semaphore = asyncio.Semaphore(max(1, settings.max_parallel_qa))

    async def _ask(question: str) -> str:
        async with semaphore:
            try:
                answer = await rag.aquery(question, param=QueryParam(mode="mini"))
                return answer.replace("\n", "").replace("\r", "")
            except Exception as e:
                print("Error in minirag_answer", e)
                return "Error"

    questions = QUESTION_LIST[row_count:]
    gold_answers = GA_LIST[row_count:]

    # Run all questions concurrently
    tasks = [_ask(question) for question in questions]
    results = await tqdm_asyncio.gather(*tasks, desc="Answering", unit="q")

    rows = [
        [question, gold_answer, answer]
        for question, gold_answer, answer in zip(questions, gold_answers, results)
    ]

    with open(output_path, mode="a", newline="", encoding="utf-8") as log_file:
        writer = csv.writer(log_file)
        if row_count == 0:
            writer.writerow(headers)
        writer.writerows(rows)

    print(f"Experiment data has been recorded in the file: {output_path}")


# if __name__ == "__main__":

asyncio.run(run_experiment(OUTPUT_PATH))
