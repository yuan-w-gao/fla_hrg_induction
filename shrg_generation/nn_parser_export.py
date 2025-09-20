# -*- coding: utf-8 -*-

import importlib
import os
import pickle

from framework.common.logger import LOGGER, open_file
from framework.common.progress import ProgressBar
from pyshrg_utils import PySHRGParserOptions, pyshrg_parse_args
from train.graph_utils import graph_to_dict


class MainOptions(PySHRGParserOptions):
    model: str

    derivation_dir: str
    output_dir: str


def parse_args(argv=None):
    abbrevs = {
        'grammar_dir': 'grammar_dir',
        'derivation_dir': '-d',
        'output_dir': '-o'
    }

    default_instance = MainOptions()
    default_instance.derivation_dir = 'derivation'
    default_instance.output_dir = 'derivation_pkl'
    default_instance.graphs_tag = 'train'
    default_instance.pyshrg.num_contexts = 1

    manager, options = pyshrg_parse_args(argv, default_instance=default_instance, abbrevs=abbrevs)

    grammar_dir = options.grammar_dir
    output_dir = os.path.join(grammar_dir, options.output_dir)

    options.output_dir = output_dir
    os.makedirs(output_dir, exist_ok=True)

    return manager, options


def main(argv=None, parse_args_fn=None):
    parse_args_fn = parse_args_fn or parse_args

    manager, options = parse_args_fn(argv)

    model_name = options.model
    export_fn = importlib.import_module(f'train.{model_name}').export_derivation

    derivation_dir = os.path.join(options.grammar_dir, options.derivation_dir)

    derivations = []
    for filepath in os.listdir(derivation_dir):
        data = pickle.load(open_file(os.path.join(derivation_dir, filepath), 'rb'))

        for graph_index, derivation in ProgressBar(len(derivations), step=1000)(data):
            graph = graph_to_dict(manager.get_graph(graph_index))
            graph['derivation'] = export_fn(manager, derivation)
            derivations.append(graph)

    with open_file(os.path.join(options.output_dir,
                                f'train-graphs.{model_name}.p'), 'wb') as fp:
        pickle.dump(derivations, fp)

    with open_file(os.path.join(options.output_dir,
                                f'train-graphs.{model_name}.p.samples'), 'wb') as fp:
        pickle.dump(derivations[:100], fp)

    LOGGER.info('Done')


if __name__ == '__main__':
    main()
