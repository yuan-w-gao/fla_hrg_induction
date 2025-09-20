# -*- coding: utf-8 -*-

import torch
from overrides import overrides

from framework.torch_extra.utils import pad_and_stack_1d

from .. import baseline, rule_gnn_v1

BOOL = getattr(torch, 'bool', 'uint8')


def _translate(i, lst):
    return torch.tensor([(i, _) for _ in lst], dtype=torch.long).view(len(lst), 2)


class Batcher(rule_gnn_v1.Batcher):
    @overrides
    def _pack_partitions(self, batch, derivations, graph_indices):
        super()._pack_partitions(batch, derivations, graph_indices)

        # indices of nodes
        mappings = [
            _translate(graph_index, item)
            for graph_index, derivation in zip(graph_indices, derivations)
            for item in derivation['node_mappings']
        ]

        assert mappings
        batch['node_mappings'] = torch.unbind(pad_and_stack_1d(mappings), dim=-1)
        batch['node_mappings_mask'] = pad_and_stack_1d([
            torch.ones(len(_), dtype=BOOL) for _ in mappings
        ])

    @classmethod
    @overrides
    def collect_derivation(cls, context, graph, chart_items):
        ret = super().collect_derivation(context, graph, chart_items)

        ret['node_mappings'] = [
            context.full_mapping_of_item(chart_item, graph) for chart_item in chart_items
        ]

        return ret


class GraphDataset(baseline.GraphDataset):
    BATCHER = Batcher


class PlainTextGraphDataset(baseline.PlainTextGraphDataset):
    BATCHER = Batcher
