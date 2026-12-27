
import gradio as gr
from transformers import pipeline

# Tai mo hinh nhan dien mon an
food_model = pipeline(
    "image-classification",
    model="nateraw/food"
)

# Ham nhan dien mon an
def recognize_food(image):
    if image is None:
        return "Vui long tai anh mon an!"

    image = image.convert("RGB")
    results = food_model(image)

    output = "KET QUA NHAN DIEN MON AN\n\n"

    for i, result in enumerate(results[:5]):
        name = result["label"]
        confidence = result["score"] * 100

        output += (
            f"{i+1}. {name}\n"
            f"Do tin cay: {confidence:.2f}%\n\n"
        )

    return output

# Giao dien website
with gr.Blocks(
    theme=gr.themes.Soft(),
    title="FoodAI - Nhan dien mon an"
) as demo:

    gr.Markdown("""
    # FOODAI
    ### Ung dung tri tue nhan tao nhan dien mon an qua hinh anh

    Tai anh mon an len va nhan nut de nhan dien.
    """)

    with gr.Row():
        input_image = gr.Image(
            type="pil",
            label="Hinh anh mon an"
        )

        output_text = gr.Textbox(
            label="Ket qua nhan dien",
            lines=12
        )

    button = gr.Button(
        "NHAN DIEN MON AN",
        variant="primary"
    )

    button.click(
        fn=recognize_food,
        inputs=input_image,
        outputs=output_text
    )

demo.launch(server_name="0.0.0.0", server_port=10000)
