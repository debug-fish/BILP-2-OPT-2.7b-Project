import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"     #屏蔽Windows软链接警告
import torch
from PIL import Image
from transformers import BitsAndBytesConfig, Blip2Processor, Blip2ForConditionalGeneration

def main():
    print("torch版本:", torch.__version__)
    print("cuda可用:", torch.cuda.is_available())
    print("GPU:", torch.cuda.get_device_name(0))

    # 4bit量化配置
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb__4bit_use_double_quant=True,
        bnb__4bit_quant_type="nf4",
        bnb__4bit_compute_dtype=torch.bfloat16
    )

    processor = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b")
    model = Blip2ForConditionalGeneration.from_pretrained(
        "Salesforce/blip2-opt-2.7b",
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16
    )
    model.eval()
    print("量化配置:", model.config.quantization_config)

    import requests
    from io import BytesIO
    url = "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg"
    resp = requests.get(url)
    image = Image.open(BytesIO(resp.content)).convert("RGB")

    inputs = processor(image, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=64)
    res = processor.decode(outputs[0], skip_special_tokens=True)
    print("\n====图片描述 caption ====")
    print(res)

'''
    inputs_img = processor(images=image, return_tensors="pt").to(model.device)
    with torch.no_grad():
        vision_out = model.vision_model(**inputs_img)
        q_out = model.qformer(
            pixel_values=inputs_img["pixel_values"],
            output_hidden_states=True
        )
    img_feat = q_out.last_hidden_state[:, 0, :]
    print(f"\n图像全局特征shape: {img_feat.shape}")'''

if __name__ == "__main__":
    main() 