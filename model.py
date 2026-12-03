"""
model.py
MuRIL + CRF POS tagger — identical architecture to Dhundhari tagger.
MuRIL encoder → Dropout → Linear emission → Linear-chain CRF
"""

import torch
import torch.nn as nn
from transformers import AutoModel

from config import MODEL_NAME, HF_TOKEN, NUM_TAGS, DROPOUT


class CRF(nn.Module):
    """Linear-chain CRF with Viterbi decoding."""

    def __init__(self, num_tags: int):
        super().__init__()
        self.num_tags = num_tags
        self.transitions       = nn.Parameter(torch.empty(num_tags, num_tags))
        self.start_transitions = nn.Parameter(torch.empty(num_tags))
        self.end_transitions   = nn.Parameter(torch.empty(num_tags))
        nn.init.uniform_(self.transitions,       -0.1, 0.1)
        nn.init.uniform_(self.start_transitions, -0.1, 0.1)
        nn.init.uniform_(self.end_transitions,   -0.1, 0.1)

    def _forward_alg(self, emissions, mask):
        batch_size, seq_len, _ = emissions.shape
        score = self.start_transitions + emissions[:, 0, :]
        for i in range(1, seq_len):
            broadcast_score = score.unsqueeze(2)
            broadcast_emit  = emissions[:, i, :].unsqueeze(1)
            next_score = torch.logsumexp(broadcast_score + self.transitions + broadcast_emit, dim=1)
            score = torch.where(mask[:, i].unsqueeze(1), next_score, score)
        return torch.logsumexp(score + self.end_transitions, dim=1)

    def _score_sentence(self, emissions, tags, mask):
        batch_size, seq_len, _ = emissions.shape
        score = self.start_transitions[tags[:, 0]]
        score += emissions[:, 0, :].gather(1, tags[:, 0].unsqueeze(1)).squeeze(1)
        for i in range(1, seq_len):
            trans = self.transitions[tags[:, i - 1], tags[:, i]]
            emit  = emissions[:, i, :].gather(1, tags[:, i].unsqueeze(1)).squeeze(1)
            score += (trans + emit) * mask[:, i].float()
        seq_lengths = mask.long().sum(dim=1) - 1
        last_tags   = tags[torch.arange(batch_size), seq_lengths]
        score += self.end_transitions[last_tags]
        return score

    def forward(self, emissions, tags, mask=None):
        if mask is None:
            mask = emissions.new_ones(emissions.shape[:2], dtype=torch.bool)
        log_likelihood = (
            self._score_sentence(emissions, tags, mask)
            - self._forward_alg(emissions, mask)
        )
        return -log_likelihood.mean()

    def decode(self, emissions, mask=None):
        if mask is None:
            mask = emissions.new_ones(emissions.shape[:2], dtype=torch.bool)
        batch_size, seq_len, _ = emissions.shape
        score       = self.start_transitions + emissions[:, 0, :]
        backpointer = []
        for i in range(1, seq_len):
            broadcast_score = score.unsqueeze(2)
            broadcast_emit  = emissions[:, i, :].unsqueeze(1)
            next_score      = broadcast_score + self.transitions + broadcast_emit
            best_score, best_tags = next_score.max(dim=1)
            backpointer.append(best_tags)
            score = torch.where(mask[:, i].unsqueeze(1), best_score, score)
        score += self.end_transitions
        _, best_last_tag = score.max(dim=1)
        best_paths = []
        for b in range(batch_size):
            seq_len_b = int(mask[b].long().sum().item())
            path = [best_last_tag[b].item()]
            for step_tags in reversed(backpointer[:seq_len_b - 1]):
                path.append(step_tags[b, path[-1]].item())
            path.reverse()
            best_paths.append(path)
        return best_paths


class MuRILCRFTagger(nn.Module):
    """MuRIL encoder → Dropout → Linear emission → CRF."""

    def __init__(self, num_tags: int = NUM_TAGS, dropout: float = DROPOUT):
        super().__init__()
        self.encoder  = AutoModel.from_pretrained(MODEL_NAME, token=HF_TOKEN)
        hidden        = self.encoder.config.hidden_size
        self.dropout  = nn.Dropout(dropout)
        self.emission = nn.Linear(hidden, num_tags)
        self.crf      = CRF(num_tags)
        nn.init.xavier_uniform_(self.emission.weight)
        nn.init.zeros_(self.emission.bias)

    def freeze_bottom_layers(self, n: int = 8):
        for i, layer in enumerate(self.encoder.encoder.layer):
            if i < n:
                for param in layer.parameters():
                    param.requires_grad = False
        import logging
        logging.getLogger(__name__).info(f"Froze bottom {n} transformer layers")

    def unfreeze_all(self):
        for p in self.parameters():
            p.requires_grad = True

    def forward(self, input_ids, attention_mask, token_type_ids, labels=None):
        outputs       = self.encoder(input_ids=input_ids,
                                     attention_mask=attention_mask,
                                     token_type_ids=token_type_ids)
        hidden_states = self.dropout(outputs.last_hidden_state)
        emissions     = self.emission(hidden_states)
        crf_mask      = attention_mask.bool()
        if labels is not None:
            safe_labels = labels.clone()
            safe_labels[safe_labels == -100] = 0
            crf_mask = crf_mask & (labels != -100)
            return self.crf(emissions, safe_labels, mask=crf_mask)
        else:
            return self.crf.decode(emissions, mask=crf_mask)
