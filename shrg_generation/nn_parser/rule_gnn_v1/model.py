# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
from overrides import overrides

from framework.common.dataclass_options import argfield
from framework.torch_extra.graph import GraphEncoderOptions
from framework.torch_extra.model import Model
from framework.torch_extra.modules.concat_embeddings import ConcatEmebddings
from framework.torch_extra.sequence import ContextualOptions, SentenceEmbeddings

from ..baseline import SHRGParser as SHRGParserBase


class SHRGParser(SHRGParserBase):
    class Options(Model.Options):
        encoder: GraphEncoderOptions
        encoder_embeddings: SentenceEmbeddings.Options

        hrg_encoder: GraphEncoderOptions
        cfg_encoder: ContextualOptions

        dropout: float = 0.2

        border_type_size: int = 5
        border_order_size: int = 10
        border_size: int = 50

        # training samples with more than 1 choice are valid
        min_hrg_choices: int = 1
        min_cfg_choices: int = 2

        parse_only: bool = False

        decode_mode: str = argfield('multi', choices=['single', 'multi', 'full'],
                                    active_time='both')

        dump_steps: bool = argfield(False, active_time='predict')

    def _hrg_encoder_input_size(self):
        return self.hrg_node_embeddings.output_size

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

        input_size = self.encoder.output_size

        self.type_embeddings = nn.Embedding(3, options.border_type_size)
        self.order_embeddings = nn.Embedding(16, options.border_order_size)

        self.hrg_size = self.hrg_encoder.output_size * 3
        self.border_size = input_size + options.border_type_size + options.border_order_size
        self.partition_size = self.hrg_size

    @overrides
    def _init_cfg_parts(self, options, statistics):
        self.cfg_encoder = options.cfg_encoder.create(self.hrg_node_embeddings.labels.embedding_dim)
        self.cfg_scorer = nn.Bilinear(self.cfg_encoder.output_size, self.partition_size, 1)

    @overrides
    def _compute_hrg_embeddings(self, inputs, eds_nodes):
        hrgs = inputs.hrgs

        nodes = self.hrg_node_embeddings([hrgs.lemmas, hrgs.labels, hrgs.types])
        hrg_nodes = self.hrg_encoder(inputs.hrgs, nodes)[-1]

        if self.use_rnn_hrg_encoder:
            hrg_nodes = hrg_nodes[0]  # graph lstm

        indices = hrgs.nonterminals.unsqueeze(-1).expand(-1, -1, hrg_nodes.size(-1))
        # shape: (num_partitions, 3, hrg_size)
        hrg_nodes = hrg_nodes.gather(1, indices)
        hrg_nodes = hrg_nodes * hrgs.nonterminals_mask.unsqueeze(-1)

        # the first node in hrg fragment is the virtual ROOT node
        hrg_nodes = hrg_nodes[hrgs.mappings]
        hrg_nodes = hrg_nodes.view(hrg_nodes.size(0), -1)

        return hrg_nodes

    @overrides
    def compute_cfg_logits(self, inputs, partitions, min_cfg_choices=None):
        if min_cfg_choices is None:
            min_cfg_choices = self.min_cfg_choices

        shrgs = inputs.shrgs
        tokens, lengths, mappings = shrgs.tokens, shrgs.lengths, shrgs.mappings
        outputs, state = self.cfg_encoder(self.hrg_node_embeddings.labels(tokens), lengths)

        if state is not None:
            cfgs = (state[0] if isinstance(state, tuple) else state)[0]
        else:
            cfgs = outputs.sum(dim=1)
        # shape: [num_hrgs, num_choices, cfg_size]
        cfgs = cfgs[torch.max(mappings, torch.zeros_like(mappings))]

        shrgs_mask = (mappings != -1)
        if min_cfg_choices > 1:
            mask = (shrgs_mask.sum(-1) >= min_cfg_choices)
            shrgs_mask = shrgs_mask[mask]
            cfgs = cfgs[mask]
            partitions = partitions[mask]

        # shape: [num_hrgs, num_choices]
        cfg_logits = self._compute_cfg_logits_internal(partitions, cfgs)
        # cfg_logits = self.cfg_scorer(partitions, cfgs).squeeze(-1)
        cfg_logits = cfg_logits + (~shrgs_mask * (-1e20))

        return cfg_logits
