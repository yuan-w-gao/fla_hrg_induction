# -*- coding: utf-8 -*-

import torch
from overrides import overrides

from .. import baseline

BOOL = getattr(torch, 'bool', 'uint8')


class Batcher(baseline.Batcher):
    @overrides
    def _pack_hrgs(self, batch, derivations):
        hrgs = [index for derivation in derivations for index in derivation['hrg']]
        batch['hrgs'] = self.statistics.batchify_hrgs(hrgs, self.training)
        return len(hrgs)

    @overrides
    def cfgs(self, derivations):
        """
        derivations = {
          'shrg',  # [num_steps, num_choices, num_tokens] index of the shrg rule of each step
        }
        """
        return {
            'shrgs': self.statistics.batchify_cfgs(
                (shrgs for derivation in derivations for shrgs in derivation['shrg']),
                self.training
            )
        }


class GraphDataset(baseline.GraphDataset):
    BATCHER = Batcher


class PlainTextGraphDataset(baseline.PlainTextGraphDataset):
    BATCHER = Batcher
