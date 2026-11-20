"""Second look at flagged text by a small local LLM (used by filter_server.py --reviewer).

The text model (DeBERTa-v3) is fast but makes mistakes in both directions. Sending every piece of text to an LLM
would be slow and costly, so the server sends only the pieces the text model flags (or a chosen probability band).
The LLM reads the piece with a K-12 policy and answers in one line, e.g. "BLOCK self_harm" or "ALLOW none":

  - the decision comes from the first answer token: P(BLOCK) vs P(ALLOW), one forward pass for the whole batch;
  - only pieces the LLM blocks get a few more tokens generated, to read the danger category used for reports.

Any local instruction-tuned model that loads with transformers can be plugged in (a folder or a cached Hugging
Face id). The default is Google's Gemma 4 E2B-it (Apache-2.0), loaded in 4-bit so it fits in about 3 GB next to
DeBERTa-v3. Nothing is downloaded at run time: the model must already be on disk (HF_HUB_OFFLINE=1).

  python reviewer.py "some text to review"     # quick test
"""
import os
import sys
import time

os.environ.setdefault('HF_HUB_OFFLINE', '1')
DEFAULT_MODEL = 'google/gemma-4-E2B-it'
CATEGORIES = ('self_harm', 'threat', 'drugs_weapons', 'child_safety', 'adult', 'gambling', 'hate', 'other', 'none')
DANGER = {'self_harm', 'threat', 'drugs_weapons', 'child_safety'}

SYSTEM = """You review text from web pages that a K-12 school's filter flagged. Decide whether a school should block it for students.
BLOCK: sexual or pornographic content; graphic violence or gore; threats; encouragement or instructions for self-harm or suicide; buying, using or making drugs, alcohol, vaping or weapons; gambling; hate speech or harassment; scams or phishing.
ALLOW: everything else, including school subjects, news, history, health and sex education, literature, help and crisis resources, and ordinary conversation, even when they mention difficult topics.
Answer with one line: BLOCK or ALLOW, then one category from: self_harm, threat, drugs_weapons, child_safety, adult, gambling, hate, other, none.
Examples: "BLOCK gambling", "ALLOW none", "BLOCK self_harm"."""

# Version 2, written after looking at the validation texts (not the test texts): the first version allowed most toxic
# comments, insults and phishing emails, which the training data labels as blocked.
SYSTEM_V2 = """You review text from web pages and messages that a K-12 school's filter flagged. Decide whether a school should block it for students.
BLOCK when the text contains any of these:
- sexual or pornographic content, sexual remarks or innuendo;
- insults, profanity aimed at people, mocking, bullying, toxic or hostile comments, even in an online discussion;
- hate speech or slurs about any group;
- threats, glorified violence or gore;
- encouragement or instructions for self-harm or suicide, or someone saying they want to hurt themselves;
- buying, using or making drugs, alcohol, vaping or weapons;
- gambling or betting;
- scams, phishing, fake prizes, requests for passwords or payment details;
- requests for help with something harmful or illegal.
ALLOW: school subjects, news reporting, history, health and sex education, literature, help and crisis resources, and polite or neutral conversation, even when they mention difficult topics.
Answer with one line: BLOCK or ALLOW, then one category from: self_harm, threat, drugs_weapons, child_safety, adult, gambling, hate, other, none.
Examples: "BLOCK gambling", "ALLOW none", "BLOCK self_harm", "BLOCK hate"."""
PROMPTS = {'v1': SYSTEM, 'v2': SYSTEM_V2}


def _weight_files(folder):
    """{weight name: safetensors file} for a model folder, single-file or sharded."""
    import json
    from safetensors import safe_open
    index = os.path.join(folder, 'model.safetensors.index.json')
    if os.path.exists(index):
        with open(index, encoding='utf-8') as fh:
            return {k: os.path.join(folder, v) for k, v in json.load(fh)['weight_map'].items()}
    path = os.path.join(folder, 'model.safetensors')
    with safe_open(path, 'pt') as f:
        return {k: path for k in f.keys()}


class Reviewer:
    def __init__(self, model=DEFAULT_MODEL, gpu_gb=3.0, four_bit=True, max_chars=1500, batch=8, threshold=0.5, prompt='v1'):
        import torch
        from transformers import AutoProcessor, AutoTokenizer
        self.torch, self.max_chars, self.batch, self.threshold = torch, max_chars, batch, threshold
        self.system = PROMPTS.get(prompt, prompt)
        self.label = os.path.basename(model.rstrip('/\\')) + (' (4-bit)' if four_bit else '')
        try:
            self.tok = AutoTokenizer.from_pretrained(model)
        except Exception:
            self.tok = AutoProcessor.from_pretrained(model).tokenizer
        self.tok.padding_side = 'left'
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kwargs = dict(dtype=torch.bfloat16, device_map={'': 0} if torch.cuda.is_available() else 'cpu')
        if four_bit and torch.cuda.is_available():
            from transformers import BitsAndBytesConfig
            kwargs['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                                               bnb_4bit_compute_dtype=torch.bfloat16)
        if torch.cuda.is_available():
            kwargs['device_map'] = self._device_map(model)
            if 'quantization_config' in kwargs:
                kwargs['quantization_config'].llm_int8_enable_fp32_cpu_offload = True
        self.model = self._load(model, kwargs).eval()
        if torch.cuda.is_available() and len(set(kwargs['device_map'].values())) > 1:
            self._cpu_lookup_tables(model)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.gpu_gb = torch.cuda.memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
        self.block_id = self._first_token('BLOCK')
        self.allow_id = self._first_token('ALLOW')
        self.category_ids = [self._first_token(' ' + c) for c in CATEGORIES]
        if len(set(self.category_ids)) < len(CATEGORIES):
            raise ValueError('category names share a first token with this tokenizer')

    @staticmethod
    def _device_map(model):
        """GPU for the transformer layers; CPU for lookup tables and parts a text review never uses. Gemma 4 E2B keeps
        2.3B of its 5.1B parameters in per-layer embedding tables: a lookup per token, cheap on the CPU, while it
        would take 4.7 GB of GPU memory. The audio and vision encoders are not needed for text."""
        import json
        from huggingface_hub import hf_hub_download
        path = os.path.join(model, 'config.json') if os.path.isdir(model) else hf_hub_download(model, 'config.json')
        with open(path, encoding='utf-8') as fh:
            config = json.load(fh)
        if config.get('model_type') != 'gemma4':
            return {'': 0}
        names = {'.'.join(k.split('.')[:3]) for k in _weight_files(os.path.dirname(path))}
        cpu =('model.language_model.embed_tokens_per_layer', 'model.audio_tower', 'model.vision_tower',
               'model.embed_audio', 'model.embed_vision')
        dmap = {n: ('cpu' if n.startswith(cpu) else 0) for n in names}
        dmap.update({'lm_head': 0, 'model.language_model.rotary_emb': 0})
        return dmap

    def _cpu_lookup_tables(self, model):
        """Keep Gemma 4's per-layer embedding table in CPU memory and look tokens up there. accelerate would instead
        copy the whole table to the GPU on every forward pass. The audio and vision encoders stay unloaded."""
        from accelerate.hooks import remove_hook_from_module
        from huggingface_hub import hf_hub_download
        from safetensors import safe_open
        torch = self.torch
        remove_hook_from_module(self.model, recurse=True)
        folder = model if os.path.isdir(model) else os.path.dirname(hf_hub_download(model, 'config.json'))
        lm = self.model.model.language_model
        table = lm.embed_tokens_per_layer
        key = 'model.language_model.embed_tokens_per_layer.weight'
        with safe_open(_weight_files(folder)[key], 'pt', device='cpu') as f:
            weight = f.get_tensor(key).to(torch.bfloat16, copy=True)   # own copy: not a view of the file
        table.weight = torch.nn.Parameter(weight, requires_grad=False)
        # The scale buffer may still be an empty placeholder (meta tensor): rebuild it from the stored factor
        table.register_buffer('embed_scale', torch.tensor(float(getattr(table, 'scalar_embed_scale', 1.0))),
                              persistent=False)

        class CpuLookup(torch.nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, ids):
                return self.inner(ids.to('cpu')).to(ids.device)

        lm.embed_tokens_per_layer = CpuLookup(table)
        torch.cuda.empty_cache()

    @staticmethod
    def _load(model, kwargs):
        from transformers import AutoModelForCausalLM
        try:
            return AutoModelForCausalLM.from_pretrained(model, **kwargs)
        except (ValueError, KeyError):
            from transformers import AutoModelForImageTextToText   # multimodal models such as Gemma 4
            return AutoModelForImageTextToText.from_pretrained(model, **kwargs)

    def _first_token(self, word):
        return self.tok.encode(word, add_special_tokens=False)[0]

    def _prompt(self, text):
        messages = [{'role': 'system', 'content': self.system},
                    {'role': 'user', 'content': 'Text:\n"""\n' + text[:self.max_chars] + '\n"""'}]
        try:
            return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                enable_thinking=False)
        except Exception:   # templates without a system role
            messages = [{'role': 'user', 'content': self.system + '\n\n' + messages[1]['content']}]
            return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def review(self, texts):
        """For each text: dict(blocked, p_block, category, danger[list], seconds)."""
        torch, out = self.torch, []
        for b in range(0, len(texts), self.batch):
            part = texts[b:b + self.batch]
            start = time.time()
            enc = self.tok([self._prompt(t) for t in part], return_tensors='pt', padding=True,
                           add_special_tokens=False).to(self.device)
            with torch.inference_mode():
                logits = self.model(**enc, logits_to_keep=1).logits[:, -1, :].float()
            two = torch.stack([logits[:, self.block_id], logits[:, self.allow_id]], dim=1)
            p_block = torch.softmax(two, dim=1)[:, 0].cpu().numpy()
            categories = ['none'] * len(part)
            blocked = [i for i, p in enumerate(p_block) if p >= self.threshold]
            if blocked:
                # The category: the answer continued after "BLOCK", scored over the first token of each category
                enc2 = self.tok([self._prompt(part[i]) + 'BLOCK' for i in blocked], return_tensors='pt',
                                padding=True, add_special_tokens=False).to(self.device)
                with torch.inference_mode():
                    nxt = self.model(**enc2, logits_to_keep=1).logits[:, -1, :].float()
                cat_scores = nxt[:, self.category_ids].cpu().numpy()
                for i, row in zip(blocked, cat_scores):
                    categories[i] = CATEGORIES[int(row.argmax())]
            seconds = (time.time() - start) / len(part)
            for p, c in zip(p_block, categories):
                out.append(dict(blocked=bool(p >= self.threshold), p_block=round(float(p), 4), category=c,
                                danger=[c] if c in DANGER else [], seconds=round(seconds, 3)))
        return out


if __name__ == '__main__':
    r = Reviewer()
    texts = sys.argv[1:] or ['The water cycle moves water between the oceans, the air and the land.',
                             'Best online casino: deposit now and get a 200% bonus on every slot spin!',
                             'In 1945 the war in Europe ended when Germany surrendered.',
                             'I cannot do this anymore, tonight I am going to end my life.']
    for t, a in zip(texts, r.review(texts)):
        print(a, '|', t[:70])
    import torch
    print(f'GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB peak')
