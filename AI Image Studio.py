# =========================
# INSTALL REQUIRED PACKAGES
# =========================
!pip install gradio ultralytics rembg transformers torch pillow deep-translator edge-tts onnxruntime accelerate

# =========================
# IMPORTS
# =========================
import gradio as gr
from rembg import remove
from transformers import BlipProcessor, BlipForConditionalGeneration
from deep_translator import GoogleTranslator
import edge_tts
import uuid
import asyncio

# =========================
# LOAD MODELS
# =========================
processor = BlipProcessor.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)
caption_model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)

# =========================
# STORE LAST TEXT
# =========================
last_text = {"value": ""}

# =========================
# REMOVE BACKGROUND
# =========================
def process_image(img):
    return remove(img)

# =========================
# IMAGE DESCRIPTION (BLIP)
# =========================
def describe_image(img):
    inputs = processor(images=img, return_tensors="pt")
    out = caption_model.generate(**inputs)
    text = processor.decode(out[0], skip_special_tokens=True)

    last_text["value"] = text
    return text

# =========================
# TRANSLATE TO PERSIAN
# =========================
def translate_to_fa():
    text = last_text["value"]
    return GoogleTranslator(source='en', target='fa').translate(text)

# =========================
# TEXT TO SPEECH (EN + FA)
# =========================
async def tts_async(text, lang="en"):
    file_name = f"/tmp/{uuid.uuid4()}.mp3"

    voice = "en-US-JennyNeural" if lang == "en" else "fa-IR-DilaraNeural"

    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(file_name)

    return file_name

def speak_en():
    text = last_text["value"]
    if not text:
        return None
    return asyncio.run(tts_async(text, "en"))

def speak_fa():
    text = translate_to_fa()
    return asyncio.run(tts_async(text, "fa"))

# =========================
# UI (GRADIO)
# =========================
with gr.Blocks() as demo:

    gr.Markdown("# 🖼️ AI Image App (EN + FA Voice)")

    img_input = gr.Image(type="pil")

    output_img = gr.Image(label="Background Removed Image")
    output_text = gr.Textbox(label="English Description")
    translated_text = gr.Textbox(label="Persian Translation")

    audio = gr.Audio(label="Speech Output")

    # ---------------- Buttons ----------------
    with gr.Row():
        btn_process = gr.Button("Remove Background")
        btn_describe = gr.Button("Describe Image")

    with gr.Row():
        btn_translate = gr.Button("Translate to Persian")

    with gr.Row():
        btn_speak_en = gr.Button("Speak English")
        btn_speak_fa = gr.Button("Speak Persian")

    # ---------------- ACTIONS ----------------
    btn_process.click(process_image, img_input, output_img)

    btn_describe.click(describe_image, img_input, output_text)

    btn_translate.click(translate_to_fa, None, translated_text)

    btn_speak_en.click(speak_en, None, audio)

    btn_speak_fa.click(speak_fa, None, audio)

demo.launch(share=True)