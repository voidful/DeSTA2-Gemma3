from typing import List, Tuple
import os, torch, librosa
from torch import nn
from transformers import (
    AutoConfig, AutoModelForCausalLM, AutoTokenizer,
    WhisperForConditionalGeneration, PretrainedConfig, PreTrainedModel,
    BertConfig, AutoProcessor
)
from transformers.models.bert.modeling_bert import BertEncoder


class Desta2Config(PretrainedConfig):
    model_type = "DestaModel"

    def __init__(
        self,
        llama_model_id="google/gemma-3-1b-it",
        whisper_model_id="MediaTek-Research/Breeze-ASR-25",
        prompt_size=64,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.llama_model_id   = llama_model_id
        self.whisper_model_id = whisper_model_id
        self.prompt_size      = prompt_size
        self.whisper_config   = AutoConfig.from_pretrained(self.whisper_model_id)
        self.llama_config     = AutoConfig.from_pretrained(self.llama_model_id)


class QformerConnector(PreTrainedModel):
    def __init__(self, cfg: Desta2Config):
        super().__init__(cfg)
        self.cfg = cfg

        self.target_layer_ids = [2, 5, 8, 11]            # Breeze-ASR-25 encoder 層
        self.layer_prompts = nn.ParameterList([
            nn.Parameter(torch.randn(1, cfg.prompt_size, cfg.whisper_config.d_model))
            for _ in range(len(self.target_layer_ids))
        ])
        self.layer_weights = nn.Parameter(torch.zeros(cfg.prompt_size,
                                                      len(self.target_layer_ids)))

        q_cfg = BertConfig(
            num_hidden_layers   = 10,
            num_attention_heads = cfg.whisper_config.encoder_attention_heads,
            hidden_size         = cfg.whisper_config.d_model,
            add_cross_attention = True,
            is_decoder          = True,
        )
        self.qformer = BertEncoder(q_cfg)
        self.proj    = nn.Sequential(
            nn.LayerNorm(cfg.whisper_config.d_model),
            nn.Linear(cfg.whisper_config.d_model, cfg.llama_config.hidden_size)
        )

    def forward(self, encoder_hidden_states: Tuple[torch.Tensor, ...]):
        outs = []
        for idx, h in enumerate(encoder_hidden_states):
            if idx in self.target_layer_ids:
                prompt = self.layer_prompts[self.target_layer_ids.index(idx)]
                prompt = prompt.expand(h.size(0), -1, -1)                # (B,P,D)
                outs.append(self.qformer(
                    hidden_states=prompt,
                    encoder_hidden_states=h
                ).last_hidden_state)                                     # (B,P,D)

        outs = torch.stack(outs, dim=0).permute(1, 2, 0, 3)               # (B,P,T,D)
        w = torch.softmax(self.layer_weights, dim=-1).unsqueeze(0).unsqueeze(-1)
        fused = (outs * w).sum(dim=2)                                     # (B,P,D)
        return self.proj(fused)                                           # (B,P,H_llama)


class SpeechPerception(PreTrainedModel):
    def __init__(self, cfg: Desta2Config):
        super().__init__(cfg)
        self.whisper   = WhisperForConditionalGeneration.from_pretrained(cfg.whisper_model_id)
        self.processor = AutoProcessor.from_pretrained(cfg.whisper_model_id)
        self.connector = QformerConnector(cfg)

    @torch.no_grad()
    def wav_to_hidden(self, wav: torch.Tensor):
        feats = self.processor(wav, sampling_rate=16000,
                               return_tensors="pt").input_features.to(self.whisper.device)
        outs  = self.whisper.generate(
            input_features=feats, return_dict_in_generate=True,
            output_hidden_states=True
        )
        text = self.processor.batch_decode(outs.sequences, skip_special_tokens=True)[0]
        return text, outs.encoder_hidden_states


class DestaModel(PreTrainedModel):
    config_class = Desta2Config

    def __init__(self, config: Desta2Config, **kwargs):
        super().__init__(config)
        self.speech_perception = SpeechPerception(config)
        self.llama = AutoModelForCausalLM.from_pretrained(
            config.llama_model_id,
            torch_dtype=torch.bfloat16,
            attn_implementation="eager",
            **kwargs
        )
        self.tokenizer = AutoTokenizer.from_pretrained(config.llama_model_id, **kwargs)

    def forward(
        self,
        input_ids      : torch.Tensor,
        attention_mask : torch.Tensor,
        audio_inputs   : torch.Tensor,      # (B,80,T*)
        audio_position : torch.Tensor,      # (B,)
        labels         : torch.Tensor|None = None
    ):
        B = input_ids.size(0); device = self.llama.device

        # Whisper encoder（凍結）
        with torch.no_grad():
            enc = self.speech_perception.whisper.model.encoder(
                audio_inputs.to(device),
                output_hidden_states=True,
                return_dict=True
            )
        # Connector（可訓練）
        audio_feats = self.speech_perception.connector(enc.hidden_states)  # (B,P,H)

        embeds, attn = self._merge_audio(
            input_ids.to(device), attention_mask.to(device),
            audio_feats, audio_position.to(device)
        )

        if labels is not None and labels.size(1) < embeds.size(1):
            pad = labels.new_full((B, embeds.size(1)-labels.size(1)), -100)
            labels = torch.cat([labels, pad], dim=1)

        return self.llama(inputs_embeds=embeds,
                          attention_mask=attn,
                          labels=labels)

    def _merge_audio(self, ids, mask, a_feats, a_pos):
        B, P, H = a_feats.shape
        e_out, m_out = [], []
        for b in range(B):
            valid = mask[b].bool().sum()
            tok_emb = self.llama.model.embed_tokens(ids[b, :valid])  # (L,H)
            pos = a_pos[b].item()
            new_emb = torch.cat([tok_emb[:pos], a_feats[b], tok_emb[pos+1:]], dim=0)
            new_attn= torch.cat([mask[b, :pos],
                                 mask[b, :1].new_ones(P),
                                 mask[b, pos+1:valid]], dim=0)
            e_out.append(new_emb); m_out.append(new_attn)

        max_len = max(e.size(0) for e in e_out)
        def pad(t, L): return torch.cat([t,
            t.new_zeros(L - t.size(0), H)], dim=0) if t.size(0) < L else t
        embeds = torch.stack([pad(e, max_len) for e in e_out]).to(self.llama.dtype)
        attn   = torch.stack([torch.cat([m,
            m.new_zeros(max_len - m.size(0))]) for m in m_out])
        return embeds, attn

    @torch.no_grad()
    def chat(self, messages, **gen_kwargs):
        path, wav = None, None
        for m in messages:
            if m["role"] == "audio":
                path = m["content"]; break
        if path is None: raise ValueError("需提供 audio 片段")
        wav, sr = librosa.load(path, sr=None)
        wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
        txt, hid = self.speech_perception.wav_to_hidden(torch.from_numpy(wav))
        ctx = self.tokenizer.apply_chat_template(messages, tokenize=False,
                                                 add_generation_prompt=True)
        lft, rgt = ctx.split(path); rgt = txt + rgt
        pos = len(self.tokenizer.tokenize(lft))
        ids = self.tokenizer(lft + rgt, return_tensors="pt").input_ids.to(self.llama.device)
        a_feats = self.speech_perception.connector(hid)
        emb, att = self._merge_audio(ids, ids.ne(self.tokenizer.pad_token_id),
                                     a_feats, torch.tensor([pos]))
        return self.llama.generate(inputs_embeds=emb, attention_mask=att, **gen_kwargs)
