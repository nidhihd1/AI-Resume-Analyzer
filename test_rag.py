import gradio as gr


def show_audio(audio):
    if audio is None:
        return "No audio received."

    sample_rate, data = audio

    return f"Audio received successfully!\nSample rate: {sample_rate}\nSamples: {len(data)}"


with gr.Blocks() as demo:

    gr.Markdown("# 🎙️ Microphone Test")

    audio = gr.Audio(
        sources=["microphone"],
        type="numpy",
        label="Record a test answer"
    )

    result = gr.Textbox(
        label="Result"
    )

    audio.change(
        fn=show_audio,
        inputs=audio,
        outputs=result
    )


if __name__ == "__main__":
    demo.launch()