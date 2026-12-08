"""Custom rollout for TRL's `rollout_func`: HF `generate` with CosyVoice's sampling constraints.

Mirrors cosyvoice/llm/llm.py Qwen2LM.inference for the non-streaming case:
  * min/max new tokens = n_text_tokens * GRPO_{MIN,MAX}_TOKEN_TEXT_RATIO (defaults 2 / 20)
  * nucleus (top_k / top_p) + RAS repetition-aware re-sampling, ported from cosyvoice/utils/common.py
  * generation stops on any CosyVoice stop token; the stop token is kept as the completion's EOS
Returns the dict TRL expects plus per-completion extras forwarded to the reward function.
"""
from __future__ import annotations

from typing import Any, Optional

import torch

from src.backbone.policy import PolicyBundle
from src.config import Settings


@torch.no_grad()
def sample_speech_tokens(model, input_ids, attention_mask, stop_ids: list[int], mins: list[int], maxs: list[int],
                         temperature: float, top_k: int, top_p: float, win_size: int = 10, tau_r: float = 0.1) -> list[list[int]]:
    """Batched port of CosyVoice's sampling loop (cosyvoice/utils/common.py ras_sampling / nucleus_sampling):
    nucleus = tokens taken in probability order while cum_prob < top_p and count < top_k;
    RAS = if the sampled token already occurs in the last `win_size` tokens (>= win_size*tau_r times), drop it and
    resample from the full distribution; stop tokens are masked until each row's min length."""
    device = input_ids.device
    B = input_ids.shape[0]
    stop_t = torch.tensor(stop_ids, device=device)
    pos = attention_mask.long().cumsum(-1) - 1
    pos.masked_fill_(attention_mask == 0, 1)
    out = model(input_ids=input_ids, attention_mask=attention_mask, position_ids=pos, use_cache=True)
    past, logits = out.past_key_values, out.logits[:, -1, :]
    next_pos = pos[:, -1:] + 1
    gen: list[list[int]] = [[] for _ in range(B)]
    done = [False] * B
    for step in range(max(maxs)):
        scores = logits.float() / temperature
        for i in range(B):
            if step < mins[i]:
                scores[i, stop_t] = float("-inf")
        probs = scores.softmax(-1)
        sp, si = probs.sort(dim=-1, descending=True, stable=True)
        cum_before = sp.cumsum(-1) - sp
        keep = (cum_before < top_p) & (torch.arange(sp.shape[1], device=device)[None, :] < top_k)
        nucleus = torch.where(keep, sp, torch.zeros_like(sp))
        picked = si.gather(1, nucleus.multinomial(1)).squeeze(1)
        for i in range(B):  # RAS
            if not done[i] and gen[i] and gen[i][-win_size:].count(int(picked[i])) >= win_size * tau_r:
                p = probs[i].clone()
                p[picked[i]] = 0.0
                picked[i] = p.multinomial(1).squeeze(0)
        for i in range(B):
            if done[i]:
                continue
            tok = int(picked[i])
            gen[i].append(tok)
            if tok in stop_ids or len(gen[i]) >= maxs[i]:
                done[i] = True
        if all(done):
            break
        attention_mask = torch.cat([attention_mask, torch.ones(B, 1, dtype=attention_mask.dtype, device=device)], dim=1)
        out = model(input_ids=picked[:, None], attention_mask=attention_mask, position_ids=next_pos,
                    past_key_values=past, use_cache=True)
        past, logits = out.past_key_values, out.logits[:, -1, :]
        next_pos = next_pos + 1
    return gen


def plan_lengths(settings: Settings, n_text_tokens: list[int]) -> tuple[list[int], list[int]]:
    mins = [max(1, int(n * settings.GRPO_MIN_TOKEN_TEXT_RATIO)) for n in n_text_tokens]
    maxs = [max(2, int(n * settings.GRPO_MAX_TOKEN_TEXT_RATIO)) for n in n_text_tokens]
    if settings.GRPO_MAX_NEW_TOKENS is not None:
        maxs = [min(m, settings.GRPO_MAX_NEW_TOKENS) for m in maxs]
    mins = [min(lo, hi - 1) for lo, hi in zip(mins, maxs)]
    return mins, maxs


@torch.no_grad()
def generate_completions(
    policy: PolicyBundle,
    prompts: list[str],
    n_text_tokens: list[int],
    settings: Settings,
    model: Optional[torch.nn.Module] = None,
    temperature: Optional[float] = None,
    batch_size: Optional[int] = None,
) -> dict[str, list]:
    model = model if model is not None else policy.model
    tok = policy.tokenizer
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    mins, maxs = plan_lengths(settings, n_text_tokens)
    bs = batch_size or len(prompts)
    out_prompt_ids, out_completion_ids, out_rows, out_term, out_invalid = [], [], [], [], []
    for start in range(0, len(prompts), bs):
        chunk = prompts[start: start + bs]
        c_min, c_max = mins[start: start + bs], maxs[start: start + bs]
        enc = tok(chunk, add_special_tokens=False, padding=True, return_tensors="pt").to(device)
        gens = sample_speech_tokens(
            model, enc["input_ids"], enc["attention_mask"], policy.stop_hf_ids, c_min, c_max,
            temperature=temperature if temperature is not None else settings.GRPO_TEMPERATURE,
            top_k=settings.GRPO_TOP_K if settings.GRPO_TOP_K > 0 else 10**9, top_p=settings.GRPO_TOP_P,
        )
        for i in range(len(chunk)):
            ids = gens[i]
            rows, terminated, n_invalid = policy.completion_to_rows(ids)
            if not ids:  # degenerate: keep one pad so TRL has a non-empty completion
                ids = [policy.pad_hf_id]
            mask = enc["attention_mask"][i].bool().cpu()
            out_prompt_ids.append(enc["input_ids"][i].cpu()[mask].tolist())
            out_completion_ids.append(ids)
            out_rows.append(rows)
            out_term.append(bool(terminated))
            out_invalid.append(int(n_invalid))
    model.train(was_training)
    return {
        "prompt_ids": out_prompt_ids,
        "completion_ids": out_completion_ids,
        "speech_rows": out_rows,
        "terminated": out_term,
        "n_invalid": out_invalid,
    }


def make_rollout_func(policy: PolicyBundle, prompt_index: dict[str, dict], settings: Settings):
    """TRL passes the generation batch (each prompt already repeated num_generations times)."""

    def rollout(prompts: list[str], trainer) -> dict[str, Any]:
        model = trainer.accelerator.unwrap_model(trainer.model)
        n_text = [prompt_index[p]["n_text_tokens"] for p in prompts]
        out = generate_completions(policy, prompts, n_text, settings, model=model,
                                   batch_size=settings.GRPO_GROUP_SIZE * settings.GRPO_BATCH_PROMPTS)
        out["logprobs"] = None  # not needed: no vLLM importance-sampling correction
        return out

    return rollout
