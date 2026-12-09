"""Per-layer key and value caches for block-autoregressive decoding."""

from __future__ import annotations
import torch
from contextlib import contextmanager


class BCFMKVCache:
    """
    KV-cache manager for BCFM
    """
    def __init__(self):
        self.initialize_cache()
        
    def initialize_cache(self):
        self.k_cache = {} # layer to cache
        self.v_cache = {}
        self.update = False
    
    @contextmanager
    def activate_cache(self, layer, update=False):
        self.cur_layer = layer
        self.update = update
        try:
            yield self
        finally:
            self.cur_layer = None
            self.update = False
        
    def apply_and_update_key(self, key):
        # [B, H, T, F]
        if self.cur_layer not in self.k_cache:
            out = key
        else:
            cache = self.k_cache[self.cur_layer]
            out = torch.cat([cache, key], dim=2)
        if self.update:
            self.k_cache[self.cur_layer] = out
        return out

    def apply_and_update_value(self, value):
        # [B, H, T, F]
        if self.cur_layer not in self.v_cache:
            out = value
        else:
            cache = self.v_cache[self.cur_layer]
            out = torch.cat([cache, value], dim=2)
        if self.update:
            self.v_cache[self.cur_layer] = out
        return out
