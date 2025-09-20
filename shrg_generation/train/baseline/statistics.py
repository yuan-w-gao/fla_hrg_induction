# -*- coding: utf-8 -*-

import torch
from overrides import overrides

from ..statistics import SHRGStatistics as SHRGStatisticsBase


def init_cfgs(manager):
    cfgs = {}
    cfg_mappings = cfg_mappings = [None] * manager.shrg_size
    for hrg in manager.iter_hrgs():
        if hrg.is_empty:
            continue
        for cfg in hrg.iter_cfgs():
            index = cfgs.setdefault(tuple(cfg.to_list()), len(cfgs))
            cfg_mappings[cfg.shrg_index] = index
    return cfgs, cfg_mappings


class SHRGStatistics(SHRGStatisticsBase):
    @property
    def num_cfgs(self):
        assert self._manager is not None
        return len(self.cfgs)

    @overrides
    def _load(self, rules_path):
        super()._load(rules_path)

        manager = self._manager
        nonterminal_vocab = self.new('nonterminal')

        self.cfgs, self.cfg_mappings = init_cfgs(manager)

        grammar_nonterminals = torch.zeros(manager.hrg_size, 3, dtype=torch.long)
        for index, shrg_rule in enumerate(manager.iter_hrgs()):
            if shrg_rule.is_empty:
                continue
            labels = grammar_nonterminals[index]
            labels[0] = nonterminal_vocab.add(shrg_rule.label)
            edges = shrg_rule.nonterminal_edges
            assert len(edges) <= 2
            if len(edges) >= 1:
                labels[1] = nonterminal_vocab.add(edges[0].label)
            if len(edges) == 2:
                labels[2] = nonterminal_vocab.add(edges[1].label)

        self.grammar_nonterminals = grammar_nonterminals
