"""BSARec (Shin et al., AAAI 2024) for ReChorus sequential Top-K ranking."""

import torch
from torch import nn
from torch.nn import functional as F

from models.BaseModel import SequentialModel


class BSABlock(nn.Module):
    def __init__(self, args):
        super().__init__()
        width = args.emb_size
        self.heads = args.num_heads
        self.alpha = args.alpha
        self.attention_dropout = args.attention_dropout
        self.dropout = nn.Dropout(args.dropout)
        self.qkv = nn.Linear(width, 3 * width)
        self.attention_output = nn.Linear(width, width)
        self.attention_norm = nn.LayerNorm(width, eps=1e-12)
        self.frequency_norm = nn.LayerNorm(width, eps=1e-12)
        self.sqrt_beta = nn.Parameter(torch.randn(width))
        self.ffn = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))
        self.output_norm = nn.LayerNorm(width, eps=1e-12)
        frequency_bins = torch.arange(args.history_max // 2 + 1)
        self.register_buffer("low_bins", frequency_bins <= args.cutoff // 2, persistent=False)

    def forward(self, sequence, attention_bias):
        batch, length, width = sequence.shape
        projected = self.qkv(sequence).reshape(batch, length, 3, self.heads, width // self.heads)
        queries, keys, values = projected.permute(2, 0, 3, 1, 4).unbind()
        context = F.scaled_dot_product_attention(
            queries, keys, values, attn_mask=attention_bias,
            dropout_p=self.attention_dropout if self.training else 0.0,
        )
        context = context.transpose(1, 2).reshape(batch, length, width)
        attention = self.attention_norm(sequence + self.dropout(self.attention_output(context)))

        spectrum = torch.fft.rfft(sequence, dim=1, norm="ortho")
        low_pass = torch.fft.irfft(spectrum * self.low_bins[:, None], n=length, dim=1, norm="ortho")
        rescaled = low_pass + self.sqrt_beta.square() * (sequence - low_pass)
        frequency = self.frequency_norm(sequence + self.dropout(rescaled))

        mixed = self.alpha * frequency + (1 - self.alpha) * attention
        return self.output_norm(mixed + self.dropout(self.ffn(mixed)))


class BSARec(SequentialModel):
    uses_full_catalog_loss = True
    extra_log_args = ["emb_size", "num_layers", "num_heads", "alpha", "cutoff", "history_max"]

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument("--emb_size", type=int, default=64)
        parser.add_argument("--num_layers", type=int, default=2)
        parser.add_argument("--num_heads", type=int, default=4)
        parser.add_argument("--alpha", type=float, default=0.3)
        parser.add_argument("--cutoff", type=int, default=9)
        parser.add_argument("--attention_dropout", type=float, default=0.5)
        parser = SequentialModel.parse_model_args(parser)
        parser.set_defaults(history_max=50, dropout=0.5, num_neg=0)
        return parser

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        if args.num_heads < 1 or args.emb_size < 1 or args.emb_size % args.num_heads:
            raise ValueError("Embedding size must be a positive multiple of the number of heads")
        if args.num_layers < 1 or args.history_max < 1 or not 0 <= args.cutoff <= args.history_max:
            raise ValueError("BSARec requires layers, a positive history length, and a valid cutoff")
        if not 0 <= args.alpha <= 1:
            raise ValueError("BSARec alpha must be between 0 and 1")

        self.item_embeddings = nn.Embedding(self.item_num, args.emb_size, padding_idx=0)
        self.position_embeddings = nn.Embedding(args.history_max, args.emb_size)
        self.input_norm = nn.LayerNorm(args.emb_size, eps=1e-12)
        self.input_dropout = nn.Dropout(args.dropout)
        self.blocks = nn.ModuleList(BSABlock(args) for _ in range(args.num_layers))
        steps = torch.arange(args.history_max)
        self.register_buffer("steps", steps, persistent=False)
        self.register_buffer("causal_mask", steps[:, None] >= steps, persistent=False)
        self.apply(self.init_weights)

    @staticmethod
    def init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
        if isinstance(module, nn.Linear):
            nn.init.zeros_(module.bias)

    def forward(self, feed_dict):
        history = feed_dict["history_items"]
        lengths = feed_dict["lengths"]
        # ReChorus pads on the right within each batch. The FFT uses a fixed, left-padded window.
        offsets = self.steps[None, :] - (self.history_max - lengths[:, None])
        history = history.gather(1, offsets.clamp_min(0)).masked_fill(offsets < 0, 0)
        sequence = self.item_embeddings(history) + self.position_embeddings(self.steps)
        sequence = self.input_dropout(self.input_norm(sequence))
        allowed = self.causal_mask & (history[:, None, :] > 0)
        attention_bias = (~allowed[:, None, :, :]).to(sequence.dtype) * -10000.0
        for block in self.blocks:
            sequence = block(sequence, attention_bias)
        user_state = sequence[:, -1, :]

        candidates = feed_dict["item_id"]
        if self.training:
            # Item IDs start at one. Padding is not a catalog item.
            logits = F.linear(user_state, self.item_embeddings.weight[1:])
            return {"prediction": logits, "target": candidates[:, 0] - 1}
        candidate_embeddings = self.item_embeddings(candidates)
        scores = torch.bmm(candidate_embeddings, user_state.unsqueeze(-1)).squeeze(-1)
        return {"prediction": scores}

    def loss(self, out_dict):
        return F.cross_entropy(out_dict["prediction"], out_dict["target"])
