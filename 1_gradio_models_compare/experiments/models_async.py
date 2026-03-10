import asyncio
import time

from transformers import pipeline

sentiment_model_names = [
    "seara/rubert-tiny2-russian-sentiment",
    "seara/rubert-base-cased-russian-sentiment",
]

sentiment_pipelines = {
    model_name: pipeline("sentiment-analysis", model=model_name, cache_dir="./models")
    for model_name in sentiment_model_names
}

text = "Мне нравится этот фильм, он очень интересный и захватывающий!"


async def predict_async(pipe, text) -> tuple:
    start = time.time()
    result = await asyncio.to_thread(pipe, text)
    end = time.time()
    return result, end - start


def predict_sync(pipe, text) -> tuple:
    start = time.time()
    result = pipe(text)
    end = time.time()
    return result, end - start


async def main():
    print("\n--- Async ---\n")
    start = time.time()
    tasks = [predict_async(pipe, text) for pipe in sentiment_pipelines.values()]
    results = await asyncio.gather(*tasks)

    for model_name, (result, duration) in zip(sentiment_model_names, results):
        print(f"Model: {model_name}")
        print(f"Result: {result}")
        print(f"Duration: {duration:.4f} seconds\n")

    end = time.time()
    print(f"Total duration: {end - start:.4f} seconds")

    print("\n--- Sync ---\n")
    start = time.time()
    for model_name, pipe in sentiment_pipelines.items():
        result, duration = predict_sync(pipe, text)
        print(f"Model: {model_name}")
        print(f"Result: {result}")
        print(f"Duration: {duration:.4f} seconds\n")
    end = time.time()
    print(f"Total duration: {end - start:.4f} seconds")


if __name__ == "__main__":
    asyncio.run(main())
