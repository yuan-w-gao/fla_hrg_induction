# -*- coding: utf-8 -*-

import torch
import torch.nn.functional as F
from overrides import overrides
from typing import List

from framework.common.dataclass_options import argfield
from framework.common.utils import DotDict
from framework.torch_extra.model import Criterion


class Loss(Criterion):
    class Options(Criterion.Options):
        lambdas: List[float] = argfield(default_factory=lambda: [1.0, 1.0])

    @overrides
    def __call__(self, batch_features, inputs, outputs):
        hrg_logits, cfg_logits = outputs

        device = hrg_logits.device

        hrg_targets = torch.zeros(hrg_logits.size(0), dtype=torch.long, device=device)
        hrg_loss = F.cross_entropy(hrg_logits, hrg_targets)
        losses = [hrg_loss.item()]

        loss = hrg_loss * self.lambdas[0]

        stats = DotDict(losses=losses)

        hrg_preds = hrg_logits.argmax(-1)
        stats.hrg_non_padding = len(hrg_preds)
        stats.hrg_correct = (hrg_preds == 0).sum().item()

        if cfg_logits is not None:
            cfg_targets = torch.zeros(cfg_logits.size(0), dtype=torch.long, device=device)
            cfg_loss = F.cross_entropy(cfg_logits, cfg_targets)
            losses.append(cfg_loss.item())

            loss += cfg_loss * self.lambdas[1]

            cfg_preds = cfg_logits.argmax(-1)
            stats.cfg_non_padding = len(cfg_preds)
            stats.cfg_correct = (cfg_preds == 0).sum().item()

        return loss, stats

    @overrides
    def update_stats(self, meter, batch_features, inputs, outputs):
        meter.add('HRG_Acc', outputs.hrg_correct, outputs.hrg_non_padding)

        if 'cfg_correct' in outputs:
            meter.add('CFG_Acc', outputs.cfg_correct, outputs.cfg_non_padding)

        meter.add('losses', outputs.losses)
