import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
import torch
from PIL import Image
from transformers import BitsAndBytesConfig, Blip2Processor, Blip2ForConditionalGeneration

def main():
    print("torch版本:", torch.__version__)
    print("cuda可用:", torch.cuda.is_available())
    print("GPU:", torch.cuda.get_device_name(0))
    print("量化配置:", model.config.quantization_config)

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

    # ========================= 图片文件夹路径 ==========================
    img_folder = r"D:\code\blip_2_opt_2.7b_project\test_img"
    # 输出结果文件
    out_txt_path = r"D:\code\blip_2_opt_2.7b_project\caption_result.txt"
    out_csv_path = r"D:\code\blip_2_opt_2.7b_project\caption_result.csv"
    # 支持的图片后缀
    ext_list = (".jpg", ".jpeg", ".png")
    # =================================================================

    # 收集图片
    img_files = [f for f in os.listdir(img_folder) if f.lower().endswith(ext_list)]
    if len(img_files) == 0:
        print("文件夹里面没有找到图片！检查路径")
        return

    print(f"一共找到 {len(img_files)} 张图片，开始推理...\n")

    with open(out_txt_path, "w", encoding="utf-8") as f_txt, \
         open(out_csv_path, "w", encoding="utf-8") as f_csv:
        f_csv.write("filename,caption\n")
        for fname in img_files:
            full_path = os.path.join(img_folder, fname)
            try:
                image = Image.open(full_path).convert("RGB")
            except Exception as e:
                msg = f"{fname} 打开失败：{str(e)}"
                print(msg)
                f_txt.write(msg + "\n")
                f_csv.write(f'"{fname}","打开失败"\n')
                continue

            inputs = processor(image, return_tensors="pt").to(model.device)
            with torch.no_grad():
                outputs = model.generate(**inputs, max_new_tokens=64)
            caption = processor.decode(outputs[0], skip_special_tokens=True)

            line = f"【{fname}】 : {caption}"
            print(line)
            f_txt.write(line + "\n")
            f_csv.write(f'"{fname}","{caption}"\n')

    print(f"\n全部跑完！")
    print(f"文本记录：{out_txt_path}")
    print(f"csv表格：{out_csv_path}")

if __name__ == "__main__":
    main()