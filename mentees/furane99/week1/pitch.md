# Week 1 Pitch: Vatsal Kabra (@furane99)

## 1. My question

How does reducing the precision of Qwen2.5-1.5B-Instruct affect its accuracy, memory usage and generation speed on Hindi arithmetic word problems, and are higher-step questions more affected than lower-step questions?

## 2. Model

| | |
|---|---|
| Model | `Qwen/Qwen2.5-1.5B-Instruct` |
| Why this one | The model can run on a free NVIDIA T4 GPU, supports multiple quantization formats and can understand Hindi prompts. I also used it in the Week 1 warm-up, which gives me a starting point for the experiment. |
| Quantization methods I'll compare | FP16 as the reference, bitsandbytes 8-bit (LLM.int8), bitsandbytes 4-bit (NF4), and the official GGUF Q4_K_M version. |
| Bit-widths | 16, 8, 4 and 4 bits per weight (nominally; GGUF uses block-wise quantization). |

## 3. Task and data

| | |
|---|---|
| Task | Solving grade-school arithmetic word problems written in Hindi, including questions with different numbers of arithmetic steps. |
| Dataset and link | [AI4Bharat Indic-GSM8K](https://huggingface.co/datasets/ai4bharat/indic-gsm8k). I will use the Hindi question and answer translation columns from its test split. |
| Licence | Apache License 2.0, as specified on the dataset card. |
| How an answer is checked | I will compare the final numerical answer with the reference answer using exact matching. Devanagari digits will first be converted into standard 0–9 digits, and number formatting such as commas will be normalised. |
| My 200 problems | I will select 200 problems from the 1,319 available test examples using a fixed random seed of 0. I will save the selected questions and answers in `problems.jsonl` and keep this exact set unchanged throughout the project. I will group questions by reasoning depth using the number of arithmetic steps in their reference solutions (2–4 steps versus 5–8 steps). |

## 4. Metric

The main metric will be exact-answer accuracy, calculated as the number of problems answered correctly divided by the total number of problems (200). I will also report accuracy separately for the lower-step and higher-step groups to see whether quantization affects the two types differently.

Along with accuracy, I will record model weight memory, peak GPU memory usage and generation speed in tokens per second. I will use the confidence intervals and paired comparisons provided by the evaluation notebook to understand whether differences between configurations are meaningful.

## 5. Hypothesis

I expect higher-step arithmetic questions to be affected more by quantization than lower-step questions, with the difference becoming more noticeable at lower precision. My reasoning is that questions requiring more calculations make the model keep track of more intermediate values, so small changes caused by quantization might make these tasks harder.

## 6. Risks and plan B

One possible issue is that the shared evaluation harness does not include Hindi as a built-in task. I will handle this by adding a small custom Hindi task adapter in my own notebook, using the existing evaluation framework without changing the shared repository files.

Another risk is that the model may produce explanations or use Devanagari digits instead of returning only a standard numerical answer. I will inspect the first eight FP16 responses, check the answer extraction and digit-normalisation rules, and correct any grading issues before running all configurations.

If the initial accuracy is unexpectedly low, I will first check the prompt and answer checker rather than immediately changing the dataset. I will keep the same frozen set of 200 questions for every model configuration.

## 7. Compute plan

I plan to use Google Colab with an NVIDIA T4 GPU.

- **Week 2:** Approximately 1 GPU hour for the four model configurations, allowing some extra time for setup and checking the Hindi evaluation code.
- **Week 4:** Initially budget around 4 GPU hours for repeated sampling and comparison. I will revise this estimate using the actual generation speeds measured in Week 2.

## 8. What the Week 1 lab taught me

The Week 1 warm-up showed me that reducing the precision of a model does not automatically make it faster. On my T4 GPU, the measured weight memory decreased from 3.09 GB at 16-bit to 1.12 GB at 4-bit, but generation speed also decreased from 26.6 to 20.0 tokens per second. The 4-bit model scored 4 out of 5 on the small warm-up test, compared with 2 out of 5 for the 16-bit and 8-bit models. Since this test had only five questions, I cannot draw a general conclusion from it, but it motivated me to investigate the accuracy and efficiency trade-off using a larger, fixed set of Hindi arithmetic problems.
