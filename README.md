# BLIP-2 OPT-2.7b Local Experiment
This repository holds my practice code for investigating vision-language models, with the goal of understanding their fundamental zero-shot capabilities and laying a foundation for my subsequent study of Compositional Zero-Shot Learning (CZSL).

## Project Content
- `test_blip2.py` / `eva_blip2.py` / `test.py`:  BLIP-2 main inference scripts

- `caption_result.csv`: exported model prediction results

- `test_img/`: attribute-object combination test images

## Modification
Given that the original BLIP-2 OPT-2.7B requires large GPU memory, a 4-bit quantization lightweight optimization is added by using `bitsandbytes`
>Quantization is optional, which can be removed directly if environment incaompatibility occurs.

## Environment
- Python 3.10 + PyTorch 2.8.0+cu128 

- NVIDIA GeForce RTX 5060 Laptop GPU
- `transformers`/ `accelerate`/ `Pillow`
- `bitsandbytes` (optional)

## Model
BLIP-2 OPT-2.7B from HuggingFace mirror

## Run Command
```bash
python test.py
```
## Conclusion
1. Successfully implemented batch image captioning and result export;

2. Solved out-of-memory problem on local device via 4-bit quantization lightweight modification


> This is preliminary work. I have successfully run the model and experimented with 4-bit quantization for memory optimization. That said, I have not yet systematically investigated its underlying mechanisms and implementation details, which I intend to study further. For this reason, I failed to implement model evaluation and output feature extraction in this work consequently.
