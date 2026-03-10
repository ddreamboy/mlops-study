import time
from concurrent.futures import ProcessPoolExecutor

from transformers import pipeline

sentiment_model_names = [
    "seara/rubert-tiny2-russian-sentiment",
    "seara/rubert-base-cased-russian-sentiment",
]

sentiment_pipelines = {}


def load_pipelines():
    global sentiment_pipelines
    for model_name in sentiment_model_names:
        sentiment_pipelines[model_name] = pipeline(
            "sentiment-analysis", model=model_name, cache_dir="./models"
        )


def predict(pipe, text) -> tuple:
    start = time.time()
    result = pipe(text)
    end = time.time()

    return result, end - start


def predict_async(pipe, text) -> tuple:
    with ProcessPoolExecutor(
        max_workers=2,
        initializer=load_pipelines,
        initargs=("seara/rubert-base-cased-russian-sentiment",),
    ) as executor:
        future = executor.submit(predict, pipe, text)
        return future.result()


def main():
    text = "Мне нравится этот фильм, он очень интересный и захватывающий!"
    print("\n--- Async ---\n")
    start = time.time()
    for model_name, pipe in sentiment_pipelines.items():
        result, duration = predict_async(pipe, text)
        print(f"Model: {model_name}")
        print(f"Result: {result}")
        print(f"Duration: {duration:.4f} seconds\n")
    end = time.time()
    print(f"Total duration: {end - start:.4f} seconds")


if __name__ == "__main__":
    main()
