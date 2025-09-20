# -*- coding: utf-8 -*-

import pickle
import time

import pyshrg
from framework.common.logger import open_file
from framework.common.meter import AverageMeter
from framework.common.printer import pretty_format_table
from framework.common.progress import ProgressBar
from pyshrg_utils import PySHRGParserOptions, pyshrg_parse_args

NAMES = ('Active', 'Passive', 'SuccessOps', 'TotalOps', 'Time')


class MainOptions(PySHRGParserOptions):
    output_path: str = '-'

    max_num_nodes: int = 20
    min_num_nodes: int = 11
    num_iterations: int = 5
    max_num_graphs: int = 100


def get_nc(hrg):
    nc = 0
    visited_nodes = set()
    for edge in hrg.terminal_edges:
        if all(node.index not in visited_nodes for node in edge.linked_nodes):
            nc += 1
        visited_nodes.update(node.index for node in edge.linked_nodes)
    return nc


def get_nf(hrg):
    nonfree_nodes = set()
    for edge in hrg.terminal_edges:
        nonfree_nodes.update(edge.linked_nodes)
    nodes = []
    for edge in hrg.nonterminal_edges:
        nodes.extend(edge.linked_nodes)
    nf = 0
    for node in nodes:
        if node not in nonfree_nodes:
            nf += 1
    return nf


def _collect_stats(name, items, key):
    values = list(map(key, items))
    return [name, f'{sum(values)/len(values):.3g}', min(values), max(values)]


def summary_grammar(manager):
    def iter_nt_hrgs():
        for hrg in manager.iter_hrgs():
            if hrg.nonterminal_edges:
                yield hrg

    def iter_t_hrgs():
        for hrg in manager.iter_hrgs():
            if hrg.terminal_edges:
                yield hrg

    nt_hrg_count = sum(1 for _ in iter_nt_hrgs())
    t_hrg_count = sum(1 for _ in iter_t_hrgs())
    shrg_count = sum(hrg.size for hrg in manager.iter_hrgs() if not hrg.is_empty)
    table = [['SHRG/HRG(T+NT)',
              str(shrg_count),
              f'{str(t_hrg_count + nt_hrg_count)}({t_hrg_count}+{nt_hrg_count})']]
    table.append(_collect_stats('NT_HRG edges', iter_nt_hrgs(), key=lambda g: len(g.edges)))
    table.append(_collect_stats('NT_HRG nodes', iter_nt_hrgs(), key=lambda g: len(g.nodes)))
    table.append(_collect_stats('NT_HRG eps', iter_nt_hrgs(), key=lambda g: len(g.external_nodes)))
    table.append(_collect_stats('NT_HRG m_t', iter_nt_hrgs(), key=lambda g: len(g.terminal_edges)))
    table.append(_collect_stats('NT_HRG m_n',
                                iter_nt_hrgs(),
                                key=lambda g: len(g.edges) - len(g.terminal_edges)))
    table.append(_collect_stats('NT_HRG n_c', iter_nt_hrgs(), key=get_nc))
    table.append(_collect_stats('NT_HRG n_f', iter_nt_hrgs(), key=get_nf))

    table.append(_collect_stats('T_HRG edges', iter_t_hrgs(), key=lambda g: len(g.edges)))
    table.append(_collect_stats('T_HRG nodes', iter_t_hrgs(), key=lambda g: len(g.nodes)))
    table.append(_collect_stats('T_HRG eps', iter_t_hrgs(), key=lambda g: len(g.external_nodes)))
    table.append(_collect_stats('T_HRG $m_t$', iter_t_hrgs(), key=lambda g: len(g.terminal_edges)))
    table.append(_collect_stats('T_HRG $n_c$', iter_t_hrgs(), key=get_nc))

    table = [[str(cell) for cell in row] for row in table]
    print(pretty_format_table(table, sep=' | ', line_end=' |', line_start='| '))


def run_parser(manager, options: MainOptions, sentence_ids=None):
    c = manager.get_context(0)

    max_num_graphs = options.max_num_graphs
    max_num_nodes = options.max_num_nodes
    num_iterations = options.num_iterations
    min_num_nodes = options.min_num_nodes

    stats = AverageMeter(save_data=True)

    oom_count = 0
    err_count = 0

    if sentence_ids is not None:
        selected_graphs = [graph for graph in manager.iter_graphs()
                           if graph.sentence_id in sentence_ids or
                           graph.sentence_id.split('/')[1] in sentence_ids]
    else:
        selected_graphs = [graph for graph in manager.iter_graphs()
                           if graph.num_nodes <= max_num_nodes and graph.num_nodes >= min_num_nodes]

    selected_graphs = selected_graphs[:max_num_graphs]

    sentence_ids = []
    progress = ProgressBar(len(selected_graphs), step=10)
    for graph in progress(selected_graphs):
        current_time = 0
        code = None

        for i in range(num_iterations):
            start = time.time()
            tmp = c.parse(graph)
            duration = time.time() - start
            current_time += duration

            if code is not None:
                assert tmp == code
            code = tmp

        if code == pyshrg.ParserError.kOutOfMemory:
            oom_count += 1
        elif code == pyshrg.ParserError.kNone:
            sentence_ids.append(graph.sentence_id)
            stats.add(NAMES[0], c.num_active_items)
            stats.add(NAMES[1], c.num_passive_items)
            stats.add(NAMES[2], c.num_succ_merge_ops)
            stats.add(NAMES[3], c.num_total_merge_ops)
            stats.add('AvgTime', current_time / num_iterations)
        else:
            err_count += 1

    table = []
    table.append(_collect_stats('EDS edges', selected_graphs, key=lambda g: g.num_edges))
    table.append(_collect_stats('EDS nodes', selected_graphs, key=lambda g: g.num_nodes))
    table.append(['ERR/OOM/ALL', err_count, oom_count, stats.cell('AvgTime').count])
    for name, cell in stats.items():
        table.append([name, cell.avg(), cell.min, cell.max])

    print(pretty_format_table(table, sep=' | ', line_end=' |', line_start='| '))
    return stats, sentence_ids


def initialize(argv=None):
    options = MainOptions()
    options.pyshrg.num_contexts = 1
    options.graphs_tag = 'train'

    return pyshrg_parse_args(argv, default_instance=options)


def main(argv=None):
    manager, options = initialize(argv)

    print(options.pretty_format())

    summary_grammar(manager)
    stats = run_parser(manager, options)

    if options.output_path != '-':
        pickle.dump(stats, open_file(options.output_path, 'wb'))


if __name__ == '__main__':
    main()
