"""Physically smaller untied output head; full input vocabulary is preserved.

Use only a checkpoint exported with the reduced weight shape. The original
full output head is never loaded by this class. Expanding output logits is a
parameter-free scatter, solely to retain original token IDs in generation.
"""
import torch
from torch import nn
from torch.nn import functional as F
from transformers import Qwen3_5ForConditionalGeneration


class CompactOutputHead(nn.Module):
    def __init__(self, hidden_size, full_vocab, token_ids):
        super().__init__()
        assert token_ids == sorted(set(token_ids))
        assert len(token_ids) and 0 <= token_ids[0] <= token_ids[-1] < full_vocab
        self.full_vocab = full_vocab
        self.original_token_ids = tuple(token_ids)
        self.weight = nn.Parameter(torch.empty(len(token_ids), hidden_size))
        # This mapping is not learned. Count it separately in the audit anyway.
        self.register_buffer('token_ids', torch.tensor(token_ids, dtype=torch.long), persistent=False)

    def restore_mapping(self):
        self.token_ids = torch.tensor(self.original_token_ids, dtype=torch.long, device=self.weight.device)

    def forward(self, hidden_states):
        reduced = F.linear(hidden_states, self.weight)
        logits = reduced.new_full((*reduced.shape[:-1], self.full_vocab), -torch.inf)
        return logits.index_copy_(-1, self.token_ids, reduced)


class CompactQwen3_5ForConditionalGeneration(Qwen3_5ForConditionalGeneration):
    _tied_weights_keys = {}

    def __init__(self, config):
        assert not config.tie_word_embeddings and not config.text_config.tie_word_embeddings
        assert config.compact_output_rows == len(config.compact_output_token_ids)
        super().__init__(config)
        self.lm_head = CompactOutputHead(config.text_config.hidden_size,
                                         config.text_config.vocab_size,
                                         config.compact_output_token_ids)


def load_compact(path, device='cuda:0'):
    model = CompactQwen3_5ForConditionalGeneration.from_pretrained(
        path, dtype=torch.bfloat16, device_map={'': device},
        attn_implementation='sdpa', local_files_only=True)
    model.lm_head.restore_mapping()
    assert model.lm_head.weight.shape == (147456, 4096)
    actual = sum(p.numel() for p in model.parameters())
    assert actual == 8996674800 and actual <= 9000000000
    assert all(p.dtype == torch.bfloat16 for p in model.parameters())
    assert not any(p.is_meta for p in model.parameters())
    return model.eval()
