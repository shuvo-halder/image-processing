"""Optional Gradio front-end (``python app.py --ui``).

Gradio is imported lazily so the core toolkit and CLI work without it.
Install it with ``pip install gradio``.
"""

from . import ops, pipeline, presets, utils


def execute(image, operation="gray", params_text="", pipeline_text=""):
    """Run one operation or a pipeline on ``image`` (pure helper for the UI).

    Returns ``(result, summary)``; ``result`` can be ``None`` for report-only
    operations such as ``stats``.
    """
    if pipeline_text and str(pipeline_text).strip():
        result, report = pipeline.run_pipeline(str(pipeline_text), image)
        lines = [
            f"{index}. {step['step']}: {step['summary']}"
            for index, step in enumerate(report, start=1)
        ]
        return result, "\n".join(lines)

    if not operation:
        raise ValueError("choose an operation or enter a pipeline")
    explicit = pipeline.parse_kwargs(params_text)
    result, summary = ops.run_named(operation, image, explicit)
    return result, summary


def build_ui():
    """Create the Gradio Blocks app (requires the ``gradio`` package)."""
    try:
        import gradio as gr
    except ImportError as exc:
        raise ValueError(
            "the web UI needs gradio (pip install gradio)"
        ) from exc

    def run(image, operation, params_text, pipeline_text):
        if image is None:
            return None, "Please upload an image first."
        try:
            result, summary = execute(
                image, operation, params_text, pipeline_text
            )
        except Exception as exc:  # surface errors in the UI instead of crashing
            return None, f"error: {exc}"
        if result is not None and result.ndim == 3 and result.shape[2] == 4:
            result = result[:, :, :3]
        if result is not None:
            result = utils.to_rgb(result)
        return result, summary or "(done)"

    operation_choices = sorted(ops.OPERATIONS)
    examples = "\n".join(
        f"{name}: {text}" for name, text in sorted(presets.BUILTIN_PRESETS.items())
    )

    with gr.Blocks(title="improc") as demo:
        gr.Markdown("# improc — Image Processing Toolkit")
        with gr.Row():
            with gr.Column():
                image_input = gr.Image(label="Input image")
                operation = gr.Dropdown(
                    choices=operation_choices,
                    value="gray",
                    label="Operation",
                )
                params_text = gr.Textbox(
                    label="Operation parameters (key=value, comma separated)",
                    placeholder="e.g. ksize=9, sigma=2",
                )
                pipeline_text = gr.Textbox(
                    label="Pipeline (optional, overrides operation)",
                    placeholder="gray,blur(ksize=9),canny(low=80,high=160)",
                )
                run_button = gr.Button("Run", variant="primary")
            with gr.Column():
                image_output = gr.Image(label="Result")
                summary_output = gr.Textbox(label="Summary", lines=6)
        gr.Markdown("**Built-in presets** (paste one into the pipeline box)\n\n```\n" + examples + "\n```")
        run_button.click(
            run,
            inputs=[image_input, operation, params_text, pipeline_text],
            outputs=[image_output, summary_output],
        )
    return demo


def launch(share=False):
    demo = build_ui()
    demo.launch(share=bool(share))
