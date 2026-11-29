"""Append-only inference for the vendored SMT decoder's full causal window."""
import torch


class IncrementalSMT:
    def __init__(self, model, memory, limit):
        self.decoder = model.decoder
        assert self.decoder.dec_attn_win >= limit
        raw = memory.flatten(2).permute(2, 0, 1)
        positioned = model.positional_2D(memory).flatten(2).permute(2, 0, 1)
        batch = memory.shape[0]
        self.layers = []
        for layer in self.decoder.decoder.layers:
            attn = layer.cross_attention
            keys = self.heads(attn, attn.lk(positioned))
            values = self.heads(attn, attn.lv(raw))
            shape = (batch * attn.num_heads, limit, attn.head_dim)
            self.layers.append((layer, keys, values, keys.new_empty(shape), keys.new_empty(shape)))

    @staticmethod
    def heads(attention, value):
        return value.reshape(value.shape[0], -1, attention.head_dim).transpose(0, 1)

    def attend(self, attention, query, keys, values):
        q = self.heads(attention, attention.lq(query))
        weights = torch.bmm(q, keys.transpose(1, 2)).softmax(-1)
        result = torch.bmm(weights, values).transpose(0, 1).reshape_as(query)
        return attention.out_proj(result)

    def logits(self, token, position):
        current = self.decoder.positional_1D(self.decoder.embedding(token[:, None]).transpose(1, 2), start=position)
        current = current.permute(2, 0, 1).contiguous()
        past = slice(0, position + 1)
        for layer, keys, values, self_keys, self_values in self.layers:
            attn = layer.input_attention
            self_keys[:, position:position+1] = self.heads(attn, attn.lk(current))
            self_values[:, position:position+1] = self.heads(attn, attn.lv(current))
            current = layer.norm1(current + self.attend(attn, current, self_keys[:, past], self_values[:, past]))
            current = layer.norm2(current + self.attend(layer.cross_attention, current, keys, values))
            current = layer.norm3(current + layer.ffNet(current))
        return self.decoder.out_layer(self.decoder.end_relu(current).permute(1, 2, 0))[:, :, 0]
