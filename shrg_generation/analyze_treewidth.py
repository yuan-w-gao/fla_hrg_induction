# -*- coding: utf-8 -*-

import os
import pickle
from collections import Counter, OrderedDict

from framework.common.logger import open_file
from pyshrg_utils import pyshrg_parse_args
from SHRG.tree_decomposition import tree_decomposition


def print_treewidth(treewidth):
    print(treewidth)
    avg = sum(x * y for x, y in treewidth.items()) / sum(x for x in treewidth.values())
    print(f'avg: {avg:0.2f}')


def compute_tree(grammar_dir):
    rules, params = pickle.load(open_file(os.path.join(grammar_dir, 'train.counter.p'), 'rb'))

    treewidth = Counter()
    hrg2cfg_mapping = OrderedDict()
    for index, (shrg_rule, counter_item) in enumerate(rules):
        hrg = shrg_rule.hrg
        if hrg is None:
            continue
        hrg2cfg_mapping.setdefault(hrg, index)

    for index, hrg in enumerate(hrg2cfg_mapping.keys()):
        tree = tree_decomposition(hrg.rhs, hrg.lhs.nodes)
        width = tree.treewidth
        treewidth[width] += 1

    return treewidth


def make_connect(nodes_list):
    all_nodes = set()
    for nodes in nodes_list:
        all_nodes.update(nodes)

    for node in all_nodes:
        for i, ns in enumerate(nodes_list):
            if node in ns:
                break
        for j, ns in enumerate(reversed(nodes_list)):
            if node in ns:
                break
        for nodes in nodes_list[i:len(nodes_list) - j]:
            nodes.add(node)
    return nodes_list


def compute_sequence(manager, grammar_dir):
    treewidth = Counter()

    for rule in manager.iter_hrgs():
        edges = rule.edges
        if not edges:
            continue
        nodes_list = [set(x.index for x in edge.linked_nodes) for edge in edges]
        nodes_list.append({x.index for x in rule.external_nodes})
        nodes_list = make_connect(nodes_list)
        treewidth[max(len(x) - 1 for x in nodes_list)] += 1

    return treewidth


def main(argv=None):
    manager, options = pyshrg_parse_args(argv)
    print_treewidth(compute_sequence(manager, options.grammar_dir))
    print_treewidth(compute_tree(options.grammar_dir))


if __name__ == '__main__':
    main()
