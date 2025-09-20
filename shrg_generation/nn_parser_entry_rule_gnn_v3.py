# -*- coding: utf-8 -*-

from framework.train.trainer import Trainer
from nn_parser.rule_gnn_v3 import Loss, SHRGParser
from train.rule_gnn_v3 import GraphDataset, GraphInputter, PlainTextGraphDataset, SHRGStatistics

ABBREVS = {
    'test_paths': '-i',
    'output_prefix': '-p'
}


class Options(Trainer.Options,
              SHRGParser.Options,
              Loss.Options,
              GraphDataset.Options,
              SHRGStatistics.Options,
              GraphInputter.Options):

    MODEL = SHRGParser
    STATISTICS = SHRGStatistics
    INPUTTER = GraphInputter
    DATASET = {
        'train': GraphDataset,
        'dev': PlainTextGraphDataset,
        'test': PlainTextGraphDataset
    }

    TRAIN_CRITERION = Loss


if __name__ == '__main__':
    Trainer.main(Options, abbrevs=ABBREVS)
