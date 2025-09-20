# -*- coding: utf-8 -*-

import torch
from overrides import overrides

import pyshrg
from framework.data.graph import Graphs
from framework.torch_extra.utils import pad_and_stack_1d

from ..graph_utils import graph_to_dict
from .derivation_utils import EMPTY_FRAGMENT

BOOL = getattr(torch, 'bool', 'uint8')


def _translate(i, lst):
    return torch.tensor([(i, _) for _ in lst], dtype=torch.long).view(len(lst), 2)


class Batcher(object):
    def __init__(self, statistics, training):
        self.statistics = statistics
        self.training = training

    def _pack_hrgs(self, batch, derivations):
        hrgs = [index for derivation in derivations for index in derivation['hrg']]
        batch['hrgs'] = torch.tensor(hrgs)
        return len(hrgs)

    def _pack_partitions(self, batch, derivations, graph_indices):

        def _pad_subgraph(tag, include_border=True):
            # indices of nodes
            nodes = [torch.tensor([[0, 0]])]  # placeholder
            nodes.extend(
                # for center_parts, item = center_nodes
                # for left/right_parts, (*_nodes, *_borders, *_border_types, *_border_orders)
                _translate(graph_index, (item if not include_border else item[0]))
                for graph_index, derivation in zip(graph_indices, derivations)
                for item in derivation[tag]
            )

            batch[f'{tag}_nodes'] = torch.unbind(pad_and_stack_1d(nodes)[1:], dim=-1)
            batch[f'{tag}_nodes_mask'] = \
                pad_and_stack_1d([torch.ones(len(_), dtype=BOOL) for _ in nodes])[1:]

            if not include_border:
                return

            borders = [torch.tensor([[0, 0]])]  # placeholder
            borders.extend(
                _translate(graph_index, item[1])
                for graph_index, derivation in zip(graph_indices, derivations)
                for item in derivation[tag]
            )

            batch[f'{tag}_borders'] = torch.unbind(pad_and_stack_1d(borders)[1:], dim=-1)
            batch[f'{tag}_borders_mask'] = \
                pad_and_stack_1d([torch.ones(len(_), dtype=BOOL) for _ in borders])[1:]

            for i, suffix in enumerate(['_types', '_orders'], 2):
                tmp = [torch.tensor([0])]  # placeholder
                tmp.extend(
                    torch.tensor(item[i], dtype=torch.long)
                    for derivation in derivations for item in derivation[tag]
                )
                batch[f'{tag}_borders{suffix}'] = pad_and_stack_1d(tmp)[1:]

        _pad_subgraph('center', False)
        _pad_subgraph('left', True)
        _pad_subgraph('right', True)

    def _pack_steps(self, batch, derivations, num_partitions):
        # 一个 deivation 有多个 step, 每个 step 对应多个 partitions, 现在我们把所有
        # 的 partition 收集到一个列表, 所以需要计算新的索引
        steps = torch.arange(0, num_partitions).split([
            step_size for derivation in derivations for _, step_size in derivation['steps']
        ])

        batch['steps_mask'] = pad_and_stack_1d([torch.ones(len(_), dtype=BOOL) for _ in steps])
        batch['steps'] = pad_and_stack_1d(steps)

    def hrgs(self, derivations, graph_indices=None):
        """
        derivations = {
          'steps',  # [num_steps]
          'hrg',  # [num_partitions] index of the hrg rule of each partition
          'center', 'left', 'right'  # [num_partitions]
        }
        """
        batch = {}

        if graph_indices is None:
            graph_indices = range(len(derivations))

        # (num_partitions, )
        num_partitions = self._pack_hrgs(batch, derivations)
        self._pack_partitions(batch, derivations, graph_indices)
        self._pack_steps(batch, derivations, num_partitions)

        return batch

    def cfgs(self, derivations):
        """
        derivations = {
          'shrg',  # [num_steps] index of the shrg rule of each step
        }
        """
        statistics = self.statistics
        return {
            'shrgs': pad_and_stack_1d([
                torch.tensor([statistics.cfg_mappings[_] for _ in shrgs])
                for derivation in derivations for shrgs in derivation['shrg']
            ]),
            'shrgs_mask': pad_and_stack_1d([
                torch.ones(len(shrgs), dtype=BOOL)
                for derivation in derivations for shrgs in derivation['shrg']
            ])
        }

    @classmethod
    def collect_derivation(cls, context, graph, chart_items):
        hrgs = []
        center_parts = []
        left_parts = []
        right_parts = []
        for chart_item in chart_items:
            center, left_ptr, right_ptr = context.split_item(chart_item, graph)
            hrgs.append(chart_item.grammar_index)
            center_parts.append(center)
            left_parts.append(
                left_ptr.to_list(graph) if left_ptr is not None else EMPTY_FRAGMENT
            )
            right_parts.append(
                right_ptr.to_list(graph) if right_ptr is not None else EMPTY_FRAGMENT
            )

        return {
            'steps': [(0, len(hrgs))],
            'hrg': hrgs,
            'center': center_parts, 'left': left_parts, 'right': right_parts
        }


class GraphDataset(Graphs):
    NODE_KEY = 'lemma'
    NODES_KEY = 'lemmas'
    BATCHER = Batcher

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self._batcher = self.BATCHER(self.statistics, self.training)

    @overrides
    def do_batchify(self, batch_features):
        inputs = super().do_batchify(batch_features)

        if 'derivation' in batch_features[0].original_object:
            derivations = [features.original_object['derivation'] for features in batch_features]

            inputs.update(self._batcher.hrgs(derivations))
            inputs.update(self._batcher.cfgs(derivations))

        return inputs


class PlainTextGraphDataset(Graphs):
    NODE_KEY = 'lemma'
    NODES_KEY = 'lemmas'
    BATCHER = Batcher

    def __init__(self, options, paths, **kwargs):
        assert isinstance(paths, str) or len(paths) == 1

        self.manager = pyshrg.get_manager()

        super().__init__(options, paths, **kwargs)

        self._batcher = self.BATCHER(self.statistics, self.training)

    @overrides
    def from_file(self, file_name):

        assert isinstance(file_name, str)

        assert self.manager.load_graphs(file_name)

        graphs = []
        # take ownership of loaded graphs
        for graph in self.manager.take_graphs_ownership():
            new_graph = graph_to_dict(graph)
            new_graph['graph'] = graph
            graphs.append(new_graph)

        return graphs

    @overrides
    def do_batchify(self, batch_features):
        inputs = super().do_batchify(batch_features)
        inputs.batcher = self._batcher
        return inputs
