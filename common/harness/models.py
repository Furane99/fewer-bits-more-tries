"""Loading a model at a given precision, and generating replies.

    m = load("qwen2.5-1.5b", "gguf-q4_k_m")              # Hugging Face transformers, any GPU or CPU
    m = load("qwen2.5-1.5b", "awq", backend="vllm")      # vLLM: much faster for many samples
    replies = m.generate([messages, ...], n=1)    # replies[i][j] = {"text", "n_tokens", "n_prompt"}
    m.unload()

Precisions (the `quant` argument):

    fp16                          16-bit, the reference
    bnb-8bit, bnb-4bit            bitsandbytes LLM.int8 and NF4, quantized while loading
    gguf-q8_0 ... gguf-q2_k       the official llama.cpp k-quant files. With backend="hf" they are
                                  de-quantized while loading: the *answers* match the quantized
                                  model, but the GPU memory does not. Use weights_gb for memory.
    rtn-<bits>[-g<group>]         plain round-to-nearest with one scale per group of weights, the
                                  same idea as the Week 1 lab, e.g. rtn-3 or rtn-4-g64 (hf only)
    awq, gptq-int4, gptq-int8     the official pre-quantized checkpoints (vllm only)
"""
import gc
import os
import re
import time

MODELS = {
    "qwen2.5-0.5b": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen2.5-3b": "Qwen/Qwen2.5-3B-Instruct",
}
GGUF_TYPES = ["q8_0", "q6_k", "q5_k_m", "q5_0", "q4_k_m", "q4_0", "q3_k_m", "q2_k"]
NOMINAL_BITS = {"fp16": 16, "bnb-8bit": 8, "bnb-4bit": 4, "awq": 4, "gptq-int4": 4, "gptq-int8": 8,
                "gguf-q8_0": 8, "gguf-q6_k": 6, "gguf-q5_k_m": 5, "gguf-q5_0": 5, "gguf-q4_k_m": 4,
                "gguf-q4_0": 4, "gguf-q3_k_m": 3, "gguf-q2_k": 2}


def repo_of(model):
    return MODELS.get(model, model)


def short_name(model):
    return repo_of(model).split("/")[-1]


def parse_quant(quant):
    """'gguf-q4_k_m' -> ('gguf', 4). Returns (method, nominal bits) for the results table."""
    if quant.startswith("rtn-"):
        return "rtn", int(re.match(r"rtn-(\d+)", quant).group(1))
    if quant not in NOMINAL_BITS:
        raise ValueError(f"Unknown quant '{quant}'. Try one of {list(NOMINAL_BITS)} or rtn-<bits>")
    method = {"fp16": "none", "awq": "awq"}.get(quant, quant.split("-")[0])
    return method, NOMINAL_BITS[quant]


def gguf_file(model, quant):
    """('Qwen/Qwen2.5-1.5B-Instruct-GGUF', 'qwen2.5-1.5b-instruct-q4_k_m.gguf')"""
    repo = repo_of(model)
    return repo + "-GGUF", f"{repo.split('/')[-1].lower()}-{quant[len('gguf-'):]}.gguf"


def prequantized_repo(model, quant):
    suffix = {"awq": "AWQ", "gptq-int4": "GPTQ-Int4", "gptq-int8": "GPTQ-Int8"}[quant]
    return f"{repo_of(model)}-{suffix}"


def repo_weights_gb(repo, pattern=".safetensors"):
    """Size of the weight files in a Hugging Face repo, in GB (1e9 bytes)."""
    from huggingface_hub import HfApi
    info = HfApi().model_info(repo, files_metadata=True)
    return sum(s.size or 0 for s in info.siblings if s.rfilename.endswith(pattern)) / 1e9


def gpu_name():
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            return name.replace("NVIDIA ", "").replace("Tesla ", "").split()[0]
    except Exception:
        pass
    return "cpu"


# ---------------------------------------------------------------- round to nearest

def rtn_quantize_(model, bits, group=128):
    """Fake-quantize every Linear layer except the output head, in place: round each group of
    `group` weights to 2**bits levels with its own scale (symmetric, as in the Week 1 lab)."""
    import torch
    levels = 2 ** (bits - 1) - 1
    with torch.no_grad():
        for name, module in model.named_modules():
            if not isinstance(module, torch.nn.Linear) or name.endswith("lm_head"):
                continue
            w = module.weight
            out_f, in_f = w.shape
            g = group if in_f % group == 0 else in_f
            wg = w.float().reshape(out_f, in_f // g, g)
            scale = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / max(levels, 1)
            q = torch.clamp(torch.round(wg / scale), -levels - 1, levels)
            w.copy_((q * scale).reshape(out_f, in_f).to(w.dtype))
    return model


def rtn_weights_gb(model, bits, group=128):
    """Memory the weights would take if stored as rtn-<bits>: Linear layers at `bits` plus one
    16-bit scale per group, everything else (embeddings, norms) at 16 bits."""
    import torch
    linear = sum(m.weight.numel() for n, m in model.named_modules()
                 if isinstance(m, torch.nn.Linear) and not n.endswith("lm_head"))
    total = sum(p.numel() for p in model.parameters())
    return (linear * bits / 8 + linear / group * 2 + (total - linear) * 2) / 1e9


# ---------------------------------------------------------------- transformers backend

class HFModel:
    backend = "hf"

    def __init__(self, model, quant="fp16", device=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        self.model_name, self.quant = model, quant
        repo = repo_of(model)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(repo, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token

        t0 = time.time()
        kwargs = {"dtype": dtype}
        if quant.startswith("bnb-"):
            if self.device != "cuda":
                raise RuntimeError("bitsandbytes needs an NVIDIA GPU")
            cfg = (BitsAndBytesConfig(load_in_8bit=True) if quant == "bnb-8bit" else
                   BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                      bnb_4bit_compute_dtype=torch.float16))
            self.model = AutoModelForCausalLM.from_pretrained(repo, quantization_config=cfg,
                                                              device_map="auto", **kwargs)
            self.weights_gb = self.model.get_memory_footprint() / 1e9
        elif quant.startswith("gguf-"):
            from huggingface_hub import hf_hub_download
            grepo, fname = gguf_file(model, quant)
            path = hf_hub_download(grepo, fname)
            self.weights_gb = os.path.getsize(path) / 1e9
            self.model = AutoModelForCausalLM.from_pretrained(grepo, gguf_file=fname, **kwargs).to(self.device)
        elif quant == "fp16" or quant.startswith("rtn-"):
            self.model = AutoModelForCausalLM.from_pretrained(repo, **kwargs).to(self.device)
            self.weights_gb = sum(p.numel() for p in self.model.parameters()) * 2 / 1e9
            if quant.startswith("rtn-"):
                m = re.match(r"rtn-(\d+)(?:-g(\d+))?$", quant)
                bits, group = int(m.group(1)), int(m.group(2) or 128)
                rtn_quantize_(self.model, bits, group)
                self.weights_gb = rtn_weights_gb(self.model, bits, group)
        else:
            raise ValueError(f"'{quant}' needs backend='vllm'")
        self.model.eval()
        self.load_s = time.time() - t0
        self.n_params = sum(p.numel() for p in self.model.parameters())

    def generate(self, messages_list, n=1, temperature=0.0, top_p=0.95, max_new_tokens=512,
                 seed=0, batch_size=8, progress=True):
        import torch
        from transformers import GenerationConfig
        sample = temperature > 0
        gc_ = GenerationConfig(max_new_tokens=max_new_tokens, do_sample=sample, num_return_sequences=n,
                               temperature=temperature if sample else None, top_p=top_p if sample else None,
                               top_k=None, repetition_penalty=1.0,
                               eos_token_id=self.model.generation_config.eos_token_id,
                               pad_token_id=self.tok.pad_token_id)
        eos = gc_.eos_token_id if isinstance(gc_.eos_token_id, list) else [gc_.eos_token_id]
        prompts = [self.tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False)
                   for m in messages_list]
        out = []
        batches = range(0, len(prompts), batch_size)
        if progress:
            try:
                from tqdm.auto import tqdm
                batches = tqdm(batches, desc=f"{self.quant}")
            except ImportError:
                pass
        for b in batches:
            torch.manual_seed(seed + b)
            enc = self.tok(prompts[b:b + batch_size], return_tensors="pt", padding=True).to(self.device)
            with torch.no_grad():
                ids = self.model.generate(**enc, generation_config=gc_)
            new = ids[:, enc["input_ids"].shape[1]:].cpu()
            for i in range(new.shape[0]):
                row = new[i].tolist()
                stop = next((k for k, t in enumerate(row) if t in eos), None)
                kept = row if stop is None else row[:stop]
                text = self.tok.decode(kept, skip_special_tokens=True)
                rec = {"text": text, "n_tokens": len(kept) + (stop is not None),
                       "n_prompt": int(enc["attention_mask"][i // n].sum())}
                if i % n == 0:
                    out.append([])
                out[-1].append(rec)
        return out

    def unload(self):
        import torch
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------- vLLM backend

class VLLMModel:
    backend = "vllm"

    def __init__(self, model, quant="fp16", max_model_len=2048, gpu_memory_utilization=0.85, seed=0):
        from vllm import LLM
        self.model_name, self.quant = model, quant
        repo = repo_of(model)
        kw = dict(dtype="half", max_model_len=max_model_len, seed=seed,
                  gpu_memory_utilization=gpu_memory_utilization)
        t0 = time.time()
        if quant == "fp16":
            args = dict(model=repo)
            self.weights_gb = repo_weights_gb(repo)
        elif quant in ("awq", "gptq-int4", "gptq-int8"):
            prepo = prequantized_repo(model, quant)
            args = dict(model=prepo, quantization="awq" if quant == "awq" else "gptq")
            self.weights_gb = repo_weights_gb(prepo)
        elif quant.startswith("gguf-"):
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(*gguf_file(model, quant))
            args = dict(model=path, tokenizer=repo)
            self.weights_gb = os.path.getsize(path) / 1e9
        elif quant.startswith("bnb-"):
            if quant != "bnb-4bit":
                raise ValueError("vLLM supports bitsandbytes 4-bit only; use backend='hf' for bnb-8bit")
            args = dict(model=repo, quantization="bitsandbytes")
            self.weights_gb = None
        else:
            raise ValueError(f"'{quant}' is not supported with backend='vllm'")
        try:
            self.llm = LLM(**args, **kw, generation_config="vllm")
        except TypeError:
            self.llm = LLM(**args, **kw)
        self.load_s = time.time() - t0
        self.n_params = None

    def generate(self, messages_list, n=1, temperature=0.0, top_p=0.95, max_new_tokens=512,
                 seed=0, batch_size=None, progress=True):
        from vllm import SamplingParams
        params = SamplingParams(n=n, temperature=temperature, top_p=top_p if temperature > 0 else 1.0,
                                max_tokens=max_new_tokens, seed=seed, repetition_penalty=1.0)
        results = self.llm.chat(messages_list, params, use_tqdm=progress)
        return [[{"text": o.text, "n_tokens": len(o.token_ids), "n_prompt": len(r.prompt_token_ids or [])}
                 for o in r.outputs] for r in results]

    def unload(self):
        import torch
        try:
            from vllm.distributed.parallel_state import destroy_model_parallel
            destroy_model_parallel()
        except Exception:
            pass
        del self.llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def load(model="qwen2.5-1.5b", quant="fp16", backend="hf", **kwargs):
    if backend == "hf":
        return HFModel(model, quant, **kwargs)
    if backend == "vllm":
        return VLLMModel(model, quant, **kwargs)
    raise ValueError("backend must be 'hf' or 'vllm'")
