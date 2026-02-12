# from huggingface_hub import login
# your_token = "INPUT YOUR TOKEN HERE"
# login(your_token)

import sys
import os
import asyncio

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


import csv
import logging

import pandas as pd
from pydantic import BaseModel
from tenacity import retry, stop_after_attempt, wait_exponential
from tqdm.asyncio import tqdm_asyncio
from minirag import MiniRAG, QueryParam
from minirag.operate import MiniRagQueryContext
from minirag.llm import (
    openai_custom_complete,
    openai_embed,
)
from src.settings import settings

import argparse

logger = logging.getLogger(__name__)


class QAQueryResult(BaseModel):
    answer: str
    context_obj: MiniRagQueryContext | None = None
    error: str | None = None


def get_args():
    parser = argparse.ArgumentParser(description="MiniRAG")
    parser.add_argument("--model", type=str, default=settings.openai_model)
    parser.add_argument("--outputpath", type=str, default="./logs/Default_output.csv")
    parser.add_argument("--workingdir", type=str, default="./LiHua-World")
    parser.add_argument("--datapath", type=str, default="./dataset/LiHua-World/data/")
    parser.add_argument(
        "--querypath", type=str, default="./dataset/LiHua-World/qa/query_set.csv"
    )
    parser.add_argument("--maxparallel", type=int, default=settings.max_parallel_qa)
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
    headers = ["Question", "Gold Answer", "minirag", "entities", "relationships", "sources"]

    q_already = []
    if os.path.exists(output_path):
        with open(output_path, mode="r", encoding="utf-8") as question_file:
            reader = csv.DictReader(question_file)
            for row in reader:
                q_already.append(row["Question"])

    row_count = len(q_already)
    print("row_count", row_count)

    semaphore = asyncio.Semaphore(max(1, args.maxparallel))

    @retry(
        stop=stop_after_attempt(max(1, settings.qa_retry_attempts)),
        wait=wait_exponential(
            min=settings.qa_retry_wait_min_seconds,
            max=settings.qa_retry_wait_max_seconds,
        ),
        reraise=True,
    )
    async def _ask_with_retry(question: str) -> tuple[str, MiniRagQueryContext]:
        answer, context_obj = await rag.aquery(question, param=QueryParam(mode="mini"))
        if context_obj is None:
            raise ValueError("MiniRAG returned no context object")
        return answer.replace("\n", "").replace("\r", ""), context_obj

    async def _ask(question: str) -> QAQueryResult:
        async with semaphore:
            try:
                answer, context_obj = await _ask_with_retry(question)
                return QAQueryResult(answer=answer, context_obj=context_obj)
            except Exception as e:
                logger.exception("Error in minirag_answer for question: %s", question)
                return QAQueryResult(answer="Error", context_obj=None, error=str(e))

    questions = QUESTION_LIST[row_count:]
    gold_answers = GA_LIST[row_count:]

    # Run all questions concurrently
    tasks = [_ask(question) for question in questions]
    results = await tqdm_asyncio.gather(*tasks, desc="Answering", unit="q")

    rows = []
    failed_context_count = 0
    for question, gold_answer, result in zip(questions, gold_answers, results):
        if result.context_obj is None:
            failed_context_count += 1
            if settings.qa_skip_missing_context_rows:
                continue
            rows.append([question, gold_answer, result.answer, [], [], []])
            continue
        rows.append(
            [
                question,
                gold_answer,
                result.answer,
                result.context_obj.entities,
                result.context_obj.relationships,
                result.context_obj.sources,
            ]
        )
    if failed_context_count:
        print(
            f"Questions without context after retries: {failed_context_count}/{len(results)}"
        )

    df_new = pd.DataFrame(rows, columns=headers)
    df_new.to_csv(
        output_path,
        mode="a",
        header=row_count == 0,
        index=False,
        encoding="utf-8",
    )

    print(f"Experiment data has been recorded in the file: {output_path}")


# if __name__ == "__main__":

asyncio.run(run_experiment(OUTPUT_PATH))
