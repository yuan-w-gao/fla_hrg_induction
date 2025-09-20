# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.nn.functional as F
from overrides import overrides

from framework.generation.modules.global_attention import GlobalAttention
from framework.torch_extra.modules.concat_embeddings import ConcatEmebddings

from ..rule_gnn_v1 import SHRGParser as SHRGParserBase


class SHRGParser(SHRGParserBase):

    @overrides
    def _hrg_encoder_input_size(self):
        return self.hrg_node_embeddings.output_size + self.encoder.output_size

    @overrides
    def _init_hrg_encoder(self, options, statistics):
        self.hrg_node_embeddings = ConcatEmebddings([
            ('lemmas',
             ('encoder_embeddings.words', self.encoder_embeddings.word_embeddings)),
            ('labels',
             ('encoder_embeddings.labels', self.encoder_embeddings.extra_embeddings['label'])),
            ('types',
             (16, 20, 0))
        ])

        self.use_rnn_hrg_encoder = ('rnn' in options.hrg_encoder.type)

        self.hrg_encoder = options.hrg_encoder.create(
            self._hrg_encoder_input_size(), len(statistics.get('edge'))
        )

        self.hrg_size = self.hrg_encoder.output_size * 3
        self.partition_size = self.hrg_size

    @overrides
    def _init_hrg_scorer(self, options, statistics):
        input_size = self.encoder.output_size

        self.project_graph = nn.Linear(
            self.hrg_node_embeddings.labels.embedding_dim * 3,
            input_size
        )

        self.graph_attention = GlobalAttention(input_size, 'general')
        self.project_partition = nn.Linear(input_size * 3, self.hrg_size)
        self.layer_norm = nn.LayerNorm(self.hrg_size)

        size = self.hrg_encoder.output_size
        self.hrg_scorer = nn.Sequential(
            nn.Linear(self.hrg_size, size),
            nn.ReLU(),
            nn.Dropout(options.dropout),
            nn.Linear(size, 1)
        )

    @overrides
    def compute_partitions(self, inputs, eds_nodes):
        hrgs = inputs.hrgs

        nonterminals = hrgs.nonterminals
        nonterminals_mask = hrgs.nonterminals_mask.unsqueeze(-1)

        hrg_nodes = hrgs.labels.gather(1, nonterminals)
        hrg_nodes = self.hrg_node_embeddings.labels(hrg_nodes)
        hrg_nodes = hrg_nodes * nonterminals_mask
        # shape: [num_partitions, 3 * label_size]
        hrg_nodes = hrg_nodes.view(hrg_nodes.size(0), -1)

        residual = torch.stack(
            [
                self._compute_parts(eds_nodes, hrg_nodes,
                                    inputs.center_nodes, inputs.center_nodes_mask),
                self._compute_parts(eds_nodes, hrg_nodes,
                                    inputs.left_nodes, inputs.left_nodes_mask),
                self._compute_parts(eds_nodes, hrg_nodes,
                                    inputs.right_nodes, inputs.right_nodes_mask),
            ],
            dim=1
        )

        # shape: [num_partitions, 3, hrg_size]
        partitions = residual * nonterminals_mask

        hrg_nodes = self.hrg_node_embeddings([hrgs.lemmas, hrgs.labels, hrgs.types])
        # NOTE: get aligned eds nodes
        eds_nodes = eds_nodes[inputs.node_mappings]
        # shape: (num_partitions, num_nodes_per_partition, *)
        eds_nodes = eds_nodes * inputs.node_mappings_mask.unsqueeze(-1)
        eds_nodes = F.pad(
            eds_nodes,
            [
                0, 0,  # feature_dim
                1, hrg_nodes.size(1) - eds_nodes.size(1) - 1,  # node_dim
                0, 0
            ])

        indices = nonterminals.unsqueeze(-1).expand(-1, -1, eds_nodes.size(-1))
        # eds_nodes[b][indices[b][n][*]][*] += partitions[b][n][*]
        eds_nodes = eds_nodes.scatter_add(1, indices, partitions)

        partitions = self.hrg_encoder(inputs.hrgs, torch.cat([hrg_nodes, eds_nodes], dim=-1))[-1]

        if self.use_rnn_hrg_encoder:
            partitions = partitions[0]  # graph lstm

        indices = nonterminals.unsqueeze(-1).expand(-1, -1, partitions.size(-1))
        # shape: (num_partitions, 3, hrg_size)
        partitions = partitions.gather(1, indices) * nonterminals_mask
        partitions = partitions.view(partitions.size(0), -1)

        residual = self.project_partition(residual.view(residual.size(0), -1))
        partitions = self.dropout(self.layer_norm(partitions + residual))

        return partitions, None

    @overrides
    def compute_hrg_logits(self, inputs, partitions, _hrgs, min_hrg_choices=None):
        if min_hrg_choices is None:
            min_hrg_choices = self.min_hrg_choices

        # shape: [num_partitions]
        partition_scores = self.hrg_scorer(partitions).squeeze(-1)

        steps = inputs.steps
        steps_mask = inputs.steps_mask

        # shape: [num_steps, num_partitions_per_step]
        hrg_logits = partition_scores[steps] + (~steps_mask * (-1e20))

        if min_hrg_choices > 1:
            hrg_logits = hrg_logits[steps_mask.sum(-1) >= min_hrg_choices]

        return hrg_logits
