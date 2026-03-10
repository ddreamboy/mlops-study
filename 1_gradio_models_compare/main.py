import time

import gradio as gr
from transformers import pipeline

sentiment_model_names = [
    "seara/rubert-tiny2-russian-sentiment",
    "seara/rubert-base-cased-russian-sentiment",
]

sentiment_pipelines = {
    model_name: pipeline("sentiment-analysis", model=model_name, cache_dir="./models")
    for model_name in sentiment_model_names
}


def predict(pipe, text) -> tuple:
    start = time.time()
    result = pipe(text)
    end = time.time()
    return result, end - start


def compare(text: str):
    results = {}
    for name, pipe in sentiment_pipelines.items():
        result, elapsed = predict(pipe, text)
        results[name] = {
            "label": result[0]["label"],
            "score": result[0]["score"],
            "time": elapsed,
        }

    tiny, base = results[sentiment_model_names[0]], results[sentiment_model_names[1]]
    match = "[+] Совпадают" if tiny["label"] == base["label"] else "[x] Не совпадают"

    return (
        tiny["label"],
        f"{tiny['score']:.4f}",
        f"{tiny['time'] * 1000:.1f} мс",
        base["label"],
        f"{base['score']:.4f}",
        f"{base['time'] * 1000:.1f} мс",
        match,
    )


with gr.Blocks(title="Сравнение sentiment моделей") as demo:
    gr.Markdown("## Сравнение sentiment моделей")

    text_input = gr.Textbox(
        label="Введите текст на русском",
        lines=3,
        placeholder="Супер пупер классный день!",
    )

    btn = gr.Button("Сравнить", variant="primary")

    with gr.Row():
        with gr.Column():
            gr.Markdown("### rubert-tiny2")
            out_tiny_label = gr.Textbox(label="класс")
            out_tiny_score = gr.Textbox(label="score")
            out_tiny_time = gr.Textbox(label="время ответа")

        with gr.Column():
            gr.Markdown("### rubert-base-cased")
            out_base_label = gr.Textbox(label="класс")
            out_base_score = gr.Textbox(label="score")
            out_base_time = gr.Textbox(label="время ответа")

    out_match = gr.Textbox(label="Предсказания")

    btn.click(
        fn=compare,
        inputs=text_input,
        outputs=[
            out_tiny_label,
            out_tiny_score,
            out_tiny_time,
            out_base_label,
            out_base_score,
            out_base_time,
            out_match,
        ],
    )

if __name__ == "__main__":
    demo.launch()
