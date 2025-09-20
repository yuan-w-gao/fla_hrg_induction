# -*- coding: utf-8 -*-

import torch
import torch.nn.functional as F
from overrides import overrides

from ..rule_gnn_v1 import SHRGParser as SHRGParserBase


class SHRGParser(SHRGParserBase):

    @overrides
    def _hrg_encoder_input_size(self):
        return self.hrg_node_embeddings.output_size + self.encoder.output_size

    @overrides
    def _compute_hrg_embeddings(self, inputs, eds_nodes):
        hrgs = inputs.hrgs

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

        hrg_nodes = self.hrg_encoder(inputs.hrgs, torch.cat([hrg_nodes, eds_nodes], dim=-1))[-1]

        if self.use_rnn_hrg_encoder:
            hrg_nodes = hrg_nodes[0]  # graph lstm

        indices = hrgs.nonterminals.unsqueeze(-1).expand(-1, -1, hrg_nodes.size(-1))
        # shape: (num_partitions, 3, hrg_size)
        hrg_nodes = hrg_nodes.gather(1, indices)
        hrg_nodes = hrg_nodes * hrgs.nonterminals_mask.unsqueeze(-1)

        return hrg_nodes.view(hrg_nodes.size(0), -1)
