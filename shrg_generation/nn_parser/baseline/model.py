# -*- coding: utf-8 -*-

from nn_parser.baseline.single_thread_for_debug import MultiThreadsForDebug
import torch
import torch.nn as nn

from framework.common.dataclass_options import argfield
from framework.generation.modules.global_attention import GlobalAttention
from framework.torch_extra.graph import GraphEncoderOptions
from framework.torch_extra.model import Model
from framework.torch_extra.sequence import SentenceEmbeddings

from .full_search import FullSearch
from .multi_threads import MultiThreads
from .single_thread import SingleThread


def _mean(tensors, mask):
    mask = mask.float()
    sizes = mask.sum(-1, keepdim=True)
    sizes = torch.max(torch.ones_like(sizes), sizes)
    return (tensors * mask.unsqueeze(-1)).sum(-2) / sizes


class SHRGParser(Model):
    class Options(Model.Options):
        encoder: GraphEncoderOptions
        encoder_embeddings: SentenceEmbeddings.Options

        hrg_size: int = 100
        cfg_size: int = 40
        nonterminal_size: int = 50

        dropout: float = 0.33

        # training samples with more than 1 choice are valid
        min_hrg_choices: int = 1
        min_cfg_choices: int = 2

        border_type_size: int = 5
        border_order_size: int = 10
        border_size: int = 50

        parse_only: bool = False

        decode_mode: str = argfield('multi', choices=['single', 'multi', 'full'],
                                    active_time='both')

        dump_steps: bool = argfield(False, active_time='predict')

    def __init__(self, options, statistics):
        super().__init__(options, statistics)

        self.options = options
        self.min_hrg_choices = options.min_hrg_choices
        self.min_cfg_choices = options.min_cfg_choices

        self.use_rnn_encoder = ('rnn' in options.encoder.type)

        self.encoder_embeddings = options.encoder_embeddings.create(statistics, word_key='lemma')
        self.encoder = options.encoder.create(self.encoder_embeddings.output_size,
                                              len(statistics.get('edge')))

        self.dropout = nn.Dropout(options.dropout)

        self._init_strategy(options, statistics)

        self._init_hrg_encoder(options, statistics)
        self._init_hrg_scorer(options, statistics)
        self._init_cfg_parts(options, statistics)

    def _init_strategy(self, options, statistics):
        mode = options.decode_mode
        if options.dump_steps:
            self.strategy = MultiThreadsForDebug(self, statistics)
        elif mode == 'single':
            self.strategy = SingleThread(self, statistics)
        elif mode == 'multi':
            self.strategy = MultiThreads(self, statistics)
        else:
            self.strategy = FullSearch(self, statistics)

    def _init_hrg_encoder(self, options, statistics):
        vocab = statistics.get('nonterminal')
        self.nonterminal_embeddings = \
            nn.Embedding(len(vocab), options.nonterminal_size, padding_idx=vocab.pad_id)

        self.hrg_embeddings = nn.Embedding(statistics.num_hrgs, options.hrg_size)

        self.type_embeddings = nn.Embedding(3, options.border_type_size)
        self.order_embeddings = nn.Embedding(16, options.border_order_size)

        input_size = self.encoder.output_size

        self.grammar_nonterminals = statistics.grammar_nonterminals

        self.border_size = input_size + options.border_type_size + options.border_order_size
        self.hrg_size = options.hrg_size + options.nonterminal_size * 3
        self.partition_size = self.hrg_size

    def _init_hrg_scorer(self, options, statistics):
        input_size = self.encoder.output_size

        self.project_graph = nn.Linear(self.hrg_size, input_size)
        self.project_border = nn.Linear(self.hrg_size, self.border_size)

        self.graph_attention = GlobalAttention(input_size, 'general')
        self.border_attention = GlobalAttention(self.border_size, 'general')

        self.project_partition = nn.Linear(input_size * 3 + 2 * self.border_size, self.hrg_size)

        self.hrg_scorer = nn.Bilinear(self.hrg_size, self.hrg_size, 1)

    def _init_cfg_parts(self, options, statistics):
        self.cfg_embeddings = nn.Embedding(statistics.num_cfgs, options.cfg_size)
        self.cfg_scorer = nn.Bilinear(options.cfg_size, self.hrg_size, 1)

    def run_encoder(self, inputs):
        node_embeddings = self.encoder_embeddings(inputs)

        if self.use_rnn_encoder:
            state_h, state_c = self.encoder(inputs, node_embeddings)[-1]
            nodes = state_h
        else:
            nodes = self.encoder(inputs, node_embeddings)[-1]
        # shape: [batch_size, num_nodes, *]
        return nodes

    def _compute_hrg_embeddings(self, inputs, eds_nodes):
        hrgs = inputs.hrgs
        num_partitions = hrgs.size(0)

        # shape: [num_partitions, 3]
        hrg_nonterminals = self.grammar_nonterminals[hrgs].to(hrgs.device)
        # shape: [num_partitions, 3 * nonterminal_size + hrg_size]
        hrgs = torch.cat([
            self.nonterminal_embeddings(hrg_nonterminals).view(num_partitions, -1),
            self.hrg_embeddings(hrgs)
        ], dim=-1)

        return hrgs

    def _compute_parts(self, nodes, hrgs, parts, parts_mask):
        return self.graph_attention(self.project_graph(hrgs),
                                    memory_bank=nodes[parts], memory_mask=parts_mask)[0]

    def _compute_borders(self, nodes, hrgs, borders, borders_mask, border_types, border_orders):
        # shape: [num_partitions, num_border_nodes, input_size]
        borders = nodes[borders]

        # shape: [num_partitions, num_border_nodes, type_size]
        border_types = self.type_embeddings(border_types)
        # shape: [num_partitions, num_border_nodes, order_size]
        border_orders = self.order_embeddings(border_orders)

        # shape: [num_partitions, num_border_nodes, border_size]
        borders = torch.cat([borders, border_types, border_orders], dim=-1)

        return self.border_attention(self.project_border(hrgs),
                                     memory_bank=borders, memory_mask=borders_mask)[0]

    def _compute_partitions_internal(self, inputs, nodes, hrgs):
        partitions = []
        # shape: [num_partitions, node_size]
        for tag, use_border in [('center', False), ('left', True), ('right', True)]:
            parts = inputs[f'{tag}_nodes']
            # shape: [num_partitions, num_nodes, input_size]
            parts = self._compute_parts(nodes, hrgs, parts, inputs[f'{tag}_nodes_mask'])

            partitions.append(parts)
            if not use_border:
                continue

            borders = inputs.get(f'{tag}_borders')
            borders = self._compute_borders(
                nodes, hrgs, borders,
                inputs[f'{tag}_borders_mask'],
                inputs[f'{tag}_borders_types'],
                inputs[f'{tag}_borders_orders'],
            )

            partitions.append(borders)

        return partitions

    def compute_partitions(self, inputs, nodes):
        # shape: [num_partitions, hrg_size]
        hrgs = self._compute_hrg_embeddings(inputs, nodes)

        partitions = self._compute_partitions_internal(inputs, nodes, hrgs)

        # shape: [num_partitions, partition_size]
        partitions = self.dropout(torch.cat(partitions, dim=-1))

        return self.project_partition(partitions), hrgs

    def compute_hrg_logits(self, inputs, partitions, hrgs, min_hrg_choices=None):
        if min_hrg_choices is None:
            min_hrg_choices = self.min_hrg_choices

        # shape: [num_partitions]
        partition_scores = self.hrg_scorer(partitions, hrgs).squeeze(-1)

        steps = inputs.steps
        steps_mask = inputs.steps_mask

        # shape: [num_steps, num_partitions_per_step]
        hrg_logits = partition_scores[steps] + (~steps_mask * (-1e20))

        if min_hrg_choices > 1:
            hrg_logits = hrg_logits[steps_mask.sum(-1) >= min_hrg_choices]

        return hrg_logits

    def _compute_cfg_logits_internal(self, partitions, cfgs):
        # shape: [num_hrgs, num_choices, partition_size]
        tmp = torch.matmul(cfgs, self.cfg_scorer.weight.squeeze(0))
        # shape: [num_hrgs, num_choices]
        tmp = tmp.bmm(partitions.unsqueeze(-1)).squeeze(-1)
        tmp = tmp + self.cfg_scorer.bias
        return tmp

    def compute_cfg_logits(self, inputs, partitions, min_cfg_choices=None):
        if min_cfg_choices is None:
            min_cfg_choices = self.min_cfg_choices

        # shape: [num_hrgs, num_choices, cfg_size]
        cfgs = self.cfg_embeddings(inputs.shrgs)

        shrgs_mask = inputs.shrgs_mask
        if min_cfg_choices > 1:
            mask = (shrgs_mask.sum(-1) >= min_cfg_choices)
            shrgs_mask = shrgs_mask[mask]
            cfgs = cfgs[mask]
            partitions = partitions[mask]

        # shape: [num_hrgs, num_choices]
        cfg_logits = self._compute_cfg_logits_internal(partitions, cfgs)
        cfg_logits = cfg_logits + (~shrgs_mask * (-1e20))

        return cfg_logits

    def predict(self, batch_features, inputs, evaluate=False):
        assert not self.training
        return self.strategy.decode(batch_features, inputs, parse_only=self.options.parse_only)

    def forward(self, inputs):
        nodes = self.run_encoder(inputs)
        partitions, hrgs = self.compute_partitions(inputs, nodes)

        hrg_logits = self.compute_hrg_logits(inputs, partitions, hrgs)

        if self.options.parse_only:
            return hrg_logits, None

        # NOTE: the first rule of each step is the gold standard rule
        cfg_logits = self.compute_cfg_logits(inputs, partitions[inputs.steps[..., 0]])

        return hrg_logits, cfg_logits
