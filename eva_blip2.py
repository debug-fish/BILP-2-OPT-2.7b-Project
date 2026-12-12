import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import Blip2Processor, Blip2ForConditionalGeneration, BitsAndBytesConfig

@torch.no_grad()
def get_blip2_image_embedding(image, processor, model):
    inputs = processor(images=image, return_tensors="pt").to(model.device)
    vision_outputs = model.vision_model(**inputs)
    image_embeds = vision_outputs[0]

    query_tokens = model.qformer.query_tokens.expand(image_embeds.shape[0], -1, -1)
    q_out = model.qformer(
        query_embeds=query_tokens,
        encoder_hidden_states=image_embeds
    )
    img_feat = q_out.last_hidden_state[:, 0, :]
    img_feat = F.normalize(img_feat, dim=-1)
    return img_feat

@torch.no_grad()
def get_text_embedding(text, processor, model):
    txt_inputs = processor(text=text, return_tensors="pt").to(model.device)
    txt_emb = model.text_model(**txt_inputs)[0]
    txt_emb = F.normalize(txt_emb[:, 0, :], dim=-1)
    return txt_emb

def main():
    print("torch版本:", torch.__version__)
    print("cuda可用:", torch.cuda.is_available())
    print("GPU:", torch.cuda.get_device_name(0))

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )

    processor = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b")
    model = Blip2ForConditionalGeneration.from_pretrained(
        "Salesforce/blip2-opt-2.7b",
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16
    )
    model.eval()

    import requests
    from io import BytesIO
    url = "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg"
    resp = requests.get(url)
    image = Image.open(BytesIO(resp.content)).convert("RGB")

    img_emb = get_blip2_image_embedding(image, processor, model)
    print(f"\n图像特征 shape: {img_emb.shape}")

    candidate_texts = ["a red cup", "a white dog", "a black cat"]
    for txt in candidate_texts:
        txt_emb = get_text_embedding(txt, processor, model)
        sim = (img_emb @ txt_emb.T).item()
        print(f"文本 [{txt}] 相似度: {sim:.4f}")

if __name__ == "__main__":
    main()