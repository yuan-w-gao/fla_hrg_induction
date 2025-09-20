# -*- coding: utf-8 -*-

import os
import pickle
import sys

import pyshrg
from extract_shrg_rules import STANDARD_SPLITS
from standard_extract_shrg_rules import make_wrapper

from framework.common.logger import open_file
from SHRG.shrg_extract import MainOptions, extract_shrg_from_dataset


def recover_subgraph_derivation(derivation, shrg_rules, hrg_to_index):
    subgraphs = [set(_[1]) for _ in derivation]

    def _loop(root):
        rule_index, matched_edges, _, *child_indices = derivation[root]
        for step in child_indices:
            _loop(step)
            subgraphs[root].update(subgraphs[step])  # update edges of children

        if len(child_indices) == 2:
            left_index, right_index = child_indices
            left_edges = subgraphs[left_index]
            right_edges = subgraphs[right_index]
            if not left_edges and right_edges:  # left subtree has no semantics part
                child_indices = derivation[right_index][1:]
                derivation[right_index] = derivation[left_index] = None
            elif not right_edges and left_edges:  # right subtree has no semantics part
                child_indices = derivation[left_index][1:]
                derivation[right_index] = derivation[left_index] = None

        if not child_indices:
            child_indices = -1, -1
        elif len(child_indices) == 1:
            child_indices = child_indices[0], -1
        derivation[root] = rule_index, *child_indices

    _loop(-1)

    new_derivation = []
    stack = [(None, -1)]
    while stack:
        parent_index, step = stack.pop()
        parent = new_derivation[parent_index] if parent_index is not None else [None, None]

        rule_index, *child_indices = derivation[step]
        shrg, _ = shrg_rules[rule_index]
        rule_index = hrg_to_index[shrg.hrg]

        current_index = len(new_derivation)
        new_derivation.append([(shrg.cfg.lhs, tuple(sorted(subgraphs[step]))),
                               rule_index, step, None, None])
        if parent[-2] is None:
            parent[-2] = current_index
        else:
            assert parent[-1] is None
            parent[-1] = current_index

        for child_index in child_indices:
            if child_index != -1:
                stack.append((current_index, child_index))

    return new_derivation


def collect_rules(rules):
    hrg2cfg_mapping = {}
    for index, (rule, _) in enumerate(rules):
        hrg = rule.hrg
        hrg2cfg_mapping.setdefault(hrg, []).append((index, rule.cfg))
    return hrg2cfg_mapping


def main(grammar_dir, tags=['dev', 'test']):
    options = MainOptions()

    options.prefix = os.path.join(grammar_dir, 'extra/')

    options.grammar_name = os.path.basename(grammar_dir).split('.')[0]
    options.tree_path = 'data/deepbank1.1/java_out'
    options.data_path = 'data/deepbank1.1/export'

    options.extraction = options.extraction.from_file(os.path.join(grammar_dir, 'config'))

    make_wrapper(keep_all_sentence=True)(
        extract_shrg_from_dataset,
        options.clone(),
        split_patterns=[(tag, STANDARD_SPLITS[tag]) for tag in tags],
        train_splits=tags
    )

    pyshrg.initialize()
    manager = pyshrg.get_manager()
    assert manager.load_grammars(os.path.join(grammar_dir, 'train.mapping.txt'))

    train_rules, params1 = pickle.load(
        open_file(os.path.join(grammar_dir, 'train.counter.p'), 'rb')
    )
    train_shrgs = collect_rules(train_rules)

    for tag in tags:
        current_rules, params2 = pickle.load(
            open_file(os.path.join(options.prefix, f'{tag}.counter.p'), 'rb')
        )

        assert params1 == params2

        current_shrgs = collect_rules(current_rules)

        missing_hrgs = []
        current_hrg_to_index = {}
        for hrg in current_shrgs:
            cfgs = train_shrgs.get(hrg)
            if cfgs is None:
                missing_hrgs.append(hrg)
                continue
            index = manager.index_of_hrg(manager.get_shrg(cfgs[0][0]))
            train_hrg = manager.get_hrg(index)

            assert hrg is None or train_hrg.label == hrg.lhs.label

            current_hrg_to_index[hrg] = index

        for index, hrg in enumerate(missing_hrgs):
            current_hrg_to_index[hrg] = index + 100000

        derivations = pickle.load(
            open_file(os.path.join(options.prefix, f'{tag}.derivations.p'), 'rb')
        )
        derivations = {
            key: recover_subgraph_derivation(derivation, current_rules, current_hrg_to_index)
            for key, derivation in derivations.items()
        }

        pickle.dump(
            derivations,
            open_file(os.path.join(options.prefix, f'{tag}.derivations.p.recovered'), 'wb')
        )


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Usage:', sys.argv[0], '<grammar_dir>')
        sys.exit(1)

    main(sys.argv[1])
