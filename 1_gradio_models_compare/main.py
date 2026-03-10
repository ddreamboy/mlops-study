import time

import gradio as gr
from transformers import pipeline

COLS_PER_ROW = 2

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
    flat = []
    labels = []
    for name, pipe in sentiment_pipelines.items():
        result, elapsed = predict(pipe, text)
        label = result[0]["label"]
        score = result[0]["score"]
        labels.append(label)
        flat.extend([label, f"{score:.4f}", f"{elapsed * 1000:.1f} мс"])

    match = "[+] Совпадают" if len(set(labels)) == 1 else "[x] Не совпадают"
    flat.append(match)
    return flat


with gr.Blocks(title="Сравнение sentiment моделей") as demo:
    gr.Markdown("## Сравнение sentiment моделей")

    text_input = gr.Textbox(
        label="Введите текст на русском",
        lines=3,
        placeholder="Супер пупер классный день!",
    )

    btn = gr.Button("Сравнить", variant="primary")

    model_outputs = []

    for i in range(0, len(sentiment_model_names), COLS_PER_ROW):
        with gr.Row():
            for model_name in sentiment_model_names[i : i + COLS_PER_ROW]:
                with gr.Column():
                    gr.Markdown(f"### {model_name}")
                    out_label = gr.Textbox(label="класс")
                    out_score = gr.Textbox(label="score")
                    out_time = gr.Textbox(label="время ответа")
                    model_outputs.append((out_label, out_score, out_time))

    out_match = gr.Textbox(label="Предсказания")

    flat_outputs = [comp for trio in model_outputs for comp in trio] + [out_match]

    btn.click(
        fn=compare,
        inputs=text_input,
        outputs=flat_outputs,
    )

if __name__ == "__main__":
    demo.launch()
