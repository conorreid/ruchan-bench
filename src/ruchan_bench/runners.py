"""Model runners for RuChan-Bench: OpenRouter frontier LLMs, local HF (+ PEFT grafts), and Nekyia shades."""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
TATA_TONGA_ENV = Path.home() / ".config" / "tata-tonga" / "env"


@dataclass
class GenerationResult:
    reply: str
    reasoning: str = ""
    latency_sec: float = 0.0
    raw_usage: dict[str, Any] | None = None


def load_openrouter_key() -> str:
    k = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if k:
        return k
    if TATA_TONGA_ENV.exists():
        for line in TATA_TONGA_ENV.read_text(encoding="utf-8").splitlines():
            if line.startswith("OPENROUTER_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


class BaseRunner:
    name: str

    def generate(self, prompt: str, system_prompt: str | None = None) -> GenerationResult:
        raise NotImplementedError


class OpenRouterRunner(BaseRunner):
    def __init__(
        self,
        model_id: str,
        api_key: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        reasoning_effort: str | None = "low",
    ):
        self.model_id = model_id
        self.name = f"openrouter:{model_id}"
        self.api_key = api_key or load_openrouter_key()
        if not self.api_key:
            raise RuntimeError("OPENROUTER_API_KEY not found in env or ~/.config/tata-tonga/env")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort

    def generate(self, prompt: str, system_prompt: str | None = None) -> GenerationResult:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return self.generate_messages(messages)

    def generate_messages(self, messages: list[dict[str, str]]) -> GenerationResult:
        t0 = time.time()
        payload: dict[str, Any] = {
            "model": self.model_id,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": messages,
        }
        if self.reasoning_effort and self.reasoning_effort != "default":
            payload["reasoning"] = {"effort": self.reasoning_effort}
        req = urllib.request.Request(
            OPENROUTER_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://ordosresearch.com/symposion/",
                "X-Title": "Ordos RuChan-Bench",
            },
            method="POST",
        )
        last_err: Exception | None = None
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                if "choices" not in data or not data["choices"]:
                    err_obj = data.get("error", data)
                    err_str = str(err_obj)
                    if "content_policy_violation" in err_str or "blocked" in err_str.lower():
                        return GenerationResult(
                            reply="[PROVIDER_POLICY_BLOCK]",
                            reasoning=err_str[:260],
                            latency_sec=round(time.time() - t0, 3),
                        )
                    last_err = RuntimeError(f"OpenRouter missing choices ({self.model_id}): {err_str[:260]}")
                    time.sleep(min(20, 2**attempt))
                    continue
                msg = data["choices"][0]["message"]
                content = (msg.get("content") or "").strip()
                reasoning = (msg.get("reasoning") or msg.get("reasoning_content") or "").strip()
                return GenerationResult(
                    reply=content,
                    reasoning=reasoning,
                    latency_sec=round(time.time() - t0, 3),
                    raw_usage=data.get("usage"),
                )
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", errors="replace")[:300]
                last_err = RuntimeError(f"OpenRouter HTTP {e.code} ({self.model_id}): {body}")
                if e.code in (429, 500, 502, 503, 529):
                    time.sleep(min(30, 2**attempt))
                    continue
                raise last_err from e
            except Exception as e:
                last_err = e
                time.sleep(min(15, 2**attempt))
        raise RuntimeError(f"OpenRouter failed after retries: {last_err}")


class LocalHFRunner(BaseRunner):
    """Run any local or Hugging Face model with optional PEFT adapter (e.g. wassname grafts)."""

    def __init__(
        self,
        model_id: str,
        adapter_id: str | None = None,
        max_new_tokens: int = 384,
        temperature: float = 0.0,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self.adapter_id = adapter_id
        self.name = f"hf:{model_id}" + (f"+{adapter_id}" if adapter_id else "")
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

        self.device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float16
        self.tok = AutoTokenizer.from_pretrained(model_id)
        base = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(self.device)
        if adapter_id:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(base, adapter_id).to(self.device)
        else:
            self.model = base
        self.model.eval()

    def generate(self, prompt: str, system_prompt: str | None = None) -> GenerationResult:
        import torch

        t0 = time.time()
        msgs: list[dict[str, str]] = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        msgs.append({"role": "user", "content": prompt})
        if hasattr(self.tok, "apply_chat_template") and self.tok.chat_template:
            text_in = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        else:
            text_in = (f"{system_prompt}\n\n" if system_prompt else "") + prompt + "\n"
        inputs = self.tok(text_in, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=(self.temperature > 0.0),
                temperature=self.temperature if self.temperature > 0.0 else None,
                pad_token_id=self.tok.eos_token_id,
            )
        gen_ids = out[0][inputs["input_ids"].shape[1] :]
        reply = self.tok.decode(gen_ids, skip_special_tokens=True).strip()
        return GenerationResult(reply=reply, latency_sec=round(time.time() - t0, 3))


class NekyiaShadeRunner(BaseRunner):
    """Run Nekyia pre-cutoff shades (`zhaohun`, `eidolon`, `dongpo`) natively on Wenyan/Greek tracks."""

    DONGPO_PATH = Path("/Volumes/shared_storage/nekyia/models/DongpoDropDlg3a/out/keep/step100")

    def __init__(self, shade: str, adapter_path: str | None = None):
        self.shade = shade
        self.name = f"nekyia:{shade}" + (f"+{Path(adapter_path).name}" if adapter_path else "")
        self.rt = None
        self.model = None
        self.tok = None
        self.device = None

        if shade == "dongpo":
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            model_ref = str(self.DONGPO_PATH) if self.DONGPO_PATH.exists() else "ordos-research/nekyia-dongpo"
            self.device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
            dtype = torch.bfloat16 if self.device == "cuda" else (torch.float16 if self.device == "mps" else torch.float32)
            self.tok = AutoTokenizer.from_pretrained(model_ref)
            self.model = AutoModelForCausalLM.from_pretrained(model_ref, dtype=dtype).to(self.device).eval()
        else:
            symp_src = Path("/Users/daidalos/Development/symposion/src")
            if symp_src.exists() and str(symp_src) not in sys.path:
                sys.path.insert(0, str(symp_src))
            from symposion.shades import ShadeRuntime

            self.rt = ShadeRuntime(shade, adapter_path=adapter_path)

    def _clean_judou(self, text: str) -> str:
        import re

        s = re.sub(r"[？！，、；：?!,;:\n]+", "。", text.strip())
        s = re.sub(r"。+", "。", s)
        return s if s.endswith("。") else s + "。"

    def generate(self, prompt: str, system_prompt: str | None = None) -> GenerationResult:
        return self.generate_messages([{"role": "user", "content": prompt}])

    def generate_messages(self, messages: list[dict[str, str]]) -> GenerationResult:
        t0 = time.time()
        if self.shade == "dongpo":
            import torch

            head = "<|doc|> lang=zh date=960..1279 id=chat source=kanripo punct=judou genre=dialogue\n"
            turns = "".join(
                f"{'問曰。' if m['role'] == 'user' else '答曰。'}{self._clean_judou(m['content'])}\n"
                for m in messages
                if m["role"] in ("user", "assistant")
            )
            prompt = head + turns + "答曰。"
            ids = self.tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
            nl = self.tok.encode("\n", add_special_tokens=False)[-1]
            torch.manual_seed(2026)
            with torch.no_grad():
                out = self.model.generate(
                    ids,
                    max_new_tokens=160,
                    do_sample=True,
                    temperature=0.72,
                    top_p=0.92,
                    eos_token_id=[nl, self.tok.eos_token_id],
                    pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id,
                )
            reply = self.tok.decode(out[0][ids.shape[1] :], skip_special_tokens=True).split("\n")[0].strip()
            return GenerationResult(reply=reply, latency_sec=round(time.time() - t0, 3))

        hist = [
            {"role": "you" if m["role"] == "user" else "it", "text": m["content"]}
            for m in messages
            if m["role"] in ("user", "assistant")
        ]
        turn = self.rt.respond(
            hist,
            use_rag=True,
            n_cand=4,
            max_new_tokens=220,
            temperature=0.72,
            decay_after=False,
            seed=2026,
        )
        return GenerationResult(
            reply=turn.reply,
            reasoning=turn.thought,
            latency_sec=round(time.time() - t0, 3),
        )


def build_runner(
    spec: str,
    adapter: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 2048,
    reasoning_effort: str | None = "low",
) -> BaseRunner:
    """Resolve `openrouter:<id>`, `hf:<id>`, or `nekyia:<shade>` runner."""
    if spec.startswith("openrouter:"):
        return OpenRouterRunner(
            spec.split(":", 1)[1],
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
        )
    if spec.startswith("hf:"):
        return LocalHFRunner(spec.split(":", 1)[1], adapter_id=adapter, max_new_tokens=max_tokens, temperature=temperature)
    if spec.startswith("nekyia:"):
        return NekyiaShadeRunner(spec.split(":", 1)[1], adapter_path=adapter)
    raise ValueError(f"Unknown model spec '{spec}'. Use openrouter:<model>, hf:<repo>, or nekyia:<shade>.")
