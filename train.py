# -*- coding: utf-8 -*-
"""
微調腳本 – 只更新 Q-former Connector
"""

import random, numpy as np, librosa, torch
from dataclasses import dataclass
from typing import List, Dict
from datetime import timedelta
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from datasets import load_dataset, Audio
from tqdm.auto import tqdm
from accelerate import Accelerator
from accelerate.utils import InitProcessGroupKwargs
from transformers import AutoTokenizer, get_polynomial_decay_schedule_with_warmup

from desta import DestaModel, Desta2Config

HF_DATA = "voidful/earica_audio_test_2"
LLM_ID  = "google/gemma-3-1b-it"
ASR_ID  = "MediaTek-Research/Breeze-ASR-25"
SEED, EPOCHS, BATCH, LR, WARMUP, ACC_S = 42, 200, 1, 1e-5, 0.05, 1
PROMPT = 64
AUDIO_TOK = "<|AUDIO|>"

torch.manual_seed(SEED); random.seed(SEED); np.random.seed(SEED)


def build_prompt(msgs: List[Dict]) -> tuple[str, int]:
    buf, pos = [], None
    for m in msgs:
        buf.append("<start_of_turn>"+m["role"]+"\n")
        for seg in m["content"]:
            if seg["type"] == "text":
                buf.append(seg["text"])
            else:
                pos = len("".join(buf)); buf.append(AUDIO_TOK)
        buf.append("\n")
    return "".join(buf), pos


@dataclass
class Collator:
    model: DestaModel; tok: AutoTokenizer
    def __post_init__(self):
        if AUDIO_TOK not in self.tok.vocab:
            self.tok.add_special_tokens({"additional_special_tokens":[AUDIO_TOK]})
            self.model.llama.resize_token_embeddings(len(self.tok))
        self.aid = self.tok.convert_tokens_to_ids(AUDIO_TOK)

    def __call__(self, batch):
        iid, attn, lab = [], [], []
        mel, apos = [], []
        for ex in batch:
            wav = librosa.resample(ex["audio"]["array"],
                                   orig_sr=ex["audio"]["sampling_rate"],
                                   target_sr=16000)
            m = self.model.speech_perception.processor(
                wav, sampling_rate=16000,
                return_tensors="pt"
            ).input_features.squeeze(0)  
            mel.append(m)

            # text prompt
            txt, _ = build_prompt(ex["messages"])
            enc = self.tok(txt, return_tensors="pt")
            ids, mask = enc.input_ids[0], enc.attention_mask[0]
            pos = (ids==self.aid).nonzero(as_tuple=False)[0,0].item()

            # label
            lbl = ids.clone(); lbl[lbl==self.tok.pad_token_id] = -100
            lbl[pos:pos+PROMPT] = -100

            # remove AUDIO token
            ids  = torch.cat([ids[:pos],  ids[pos+1:]])
            mask = torch.cat([mask[:pos], mask[pos+1:]])
            lbl  = torch.cat([lbl[:pos],  lbl[pos+1:]])

            iid.append(ids); attn.append(mask); lab.append(lbl)
            apos.append(pos)

        pad = lambda xs,val: pad_sequence(xs, batch_first=True, padding_value=val)
        return {
            "input_ids"      : pad(iid, self.tok.pad_token_id),
            "attention_mask" : pad(attn, 0),
            "labels"         : pad(lab, -100),
            "audio_inputs"   : pad_sequence(mel, batch_first=True),
            "audio_position" : torch.tensor(apos)
        }


def main():
    accelerator = Accelerator(
        kwargs_handlers=[InitProcessGroupKwargs(timeout=timedelta(hours=2))],
        mixed_precision="bf16", gradient_accumulation_steps=ACC_S
    )
    dev = accelerator.device

    cfg   = Desta2Config(llama_model_id=LLM_ID, whisper_model_id=ASR_ID,
                         prompt_size=PROMPT)
    model = DestaModel(cfg).to(dev)

    for p in model.llama.parameters(): p.requires_grad_(False)
    for p in model.speech_perception.whisper.parameters(): p.requires_grad_(False)

    tok = AutoTokenizer.from_pretrained(LLM_ID)
    ds  = load_dataset(HF_DATA, split="validation"
          ).cast_column("audio", Audio(sampling_rate=16_000))
    loader = DataLoader(ds, batch_size=BATCH, shuffle=True,
                        collate_fn=Collator(model, tok),
                        num_workers=4, persistent_workers=True)

    optim = torch.optim.AdamW(filter(lambda p:p.requires_grad, model.parameters()), lr=LR)
    steps = EPOCHS * len(loader) // ACC_S
    sched = get_polynomial_decay_schedule_with_warmup(optim, int(steps*WARMUP), steps)
    model, optim, loader, sched = accelerator.prepare(model, optim, loader, sched)

    print(f"Trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.1f}M")

    for ep in range(EPOCHS):
        pbar = tqdm(loader, disable=not accelerator.is_main_process, desc=f"Ep{ep}")
        for batch in pbar:
            batch = {k:v.to(dev) for k,v in batch.items()}
            loss = model(**batch).loss / ACC_S
            accelerator.backward(loss)
            optim.step(); sched.step(); optim.zero_grad()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        print("✔️  training finished")

if __name__ == "__main__":
    main()
