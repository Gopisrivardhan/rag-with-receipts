"""Answer generation and attention-based support checking."""
import re

import joblib
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import config


class Model:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(config.LLM)
        self.lm = AutoModelForCausalLM.from_pretrained(
            config.LLM, attn_implementation="eager",
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
        ).to(self.device).eval()
        path = config.DETECTOR_FILE
        self.detector = joblib.load(path) if path.exists() else None

    @torch.no_grad()
    def generate(self, question: str, context: str) -> str:
        chat = [{"role": "user", "content":
                 "Answer briefly using only this passage. If it is not there, say you don't know."
                 f"\n\n{context}\n\nQuestion: {question}"}]
        text = self.tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        enc = self.tok(text, return_tensors="pt", add_special_tokens=False).to(self.device)
        out = self.lm.generate(**enc, max_new_tokens=100, do_sample=False)
        return self.tok.decode(out[0, enc.input_ids.shape[1]:], skip_special_tokens=True).strip()

    @torch.no_grad()
    def check(self, question: str, context: str, answer: str) -> list[dict]:
        """Score each sentence. score is None when it could not be checked."""
        unchecked = [{"text": answer, "score": None}]
        # Must match the prompt format the detector was trained on
        prompt = (f"Briefly answer the following question:\n{question}\n"
                  "Bear in mind that your response should be strictly based on the following passage:\n"
                  f"{context}\noutput:\n")
        p = self.tok(prompt, add_special_tokens=False).input_ids
        a = self.tok(answer, add_special_tokens=False, return_offsets_mapping=True)
        if not self.detector or not a.input_ids or len(p) + len(a.input_ids) > config.MAX_TOKENS:
            return unchecked
        ids = torch.tensor([p + a.input_ids], device=self.device)
        features = []
        for layer in self.lm.model(ids, output_attentions=True, use_cache=False).attentions:
            x = layer[0, :, len(p):, :len(p)].float()
            features.append((x[..., 2:] - 2 * x[..., 1:-1] + x[..., :-2]).norm(dim=-1))
        features = torch.cat(features).T.cpu().numpy()
        results = []
        for m in re.finditer(r"\S.*?(?:[.!?](?=\s|$)|$)", answer, re.M):
            idx = [i for i, (s, e) in enumerate(a.offset_mapping) if s < m.end() and e > m.start()]
            if idx:
                score = self.detector.predict_proba(features[idx].mean(0)[None])[0, 1]
                results.append({"text": m.group(), "score": float(score)})
        return results
