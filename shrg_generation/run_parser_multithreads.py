# -*- coding: utf-8 -*-

import pickle
import time

import pyshrg
from framework.common.logger import open_file
from framework.common.meter import AverageMeter
from framework.common.printer import pretty_format_table
from framework.common.progress import ProgressBar
from pyshrg_utils import PySHRGParserOptions, PySHRGPool, pyshrg_parse_args

NAMES = ('Active', 'Passive', 'SuccessOps', 'TotalOps', 'Time')


class MainOptions(PySHRGParserOptions):
    output_path: str = '-'


def _parsing_worker(context: pyshrg.Context, graph_index):
    start = time.time()
    code = context.parse(graph_index)
    duration = time.time() - start

    stats = None
    if code == pyshrg.ParserError.kNone:
        stats = (context.num_active_items,
                 context.num_passive_items,
                 context.num_succ_merge_ops,
                 context.num_total_merge_ops,
                 duration)
    return graph_index, code, stats


def main(argv=None):
    manager, options = pyshrg_parse_args(argv, MainOptions, abbrevs={'output_path': '-o'})

    sentence_ids = []
    stats = AverageMeter(save_data=True)

    error_count = 0

    all_arguments = []
    for i in range(manager.graph_size):
        all_arguments.append((i,))

    progress = ProgressBar(stop=len(all_arguments), print_time=True)
    pool = PySHRGPool()
    try:
        for graph_index, code, data in \
                progress(pool.imap_unordered(_parsing_worker, all_arguments)):
            graph = manager.get_graph(graph_index)

            if code != pyshrg.ParserError.kNone:
                error_count += 1
            else:
                sentence_ids.append(graph.sentence_id)
                stats.add('AvgTime', data[-1])
                for i in range(4):
                    stats.add(NAMES[i], data[i])

            progress.set_postfix({'error_count': error_count})

        table = []
        table.append(['ERR/ALL', error_count, stats.cell('AvgTime').count])
        for name, cell in stats.items():
            table.append([name, cell.avg(), cell.min, cell.max])

        print(pretty_format_table(table, sep=' | ', line_end=' |', line_start='| '))

        if options.output_path != '-':
            pickle.dump((stats, sentence_ids), open_file(options.output_path, 'wb'))
    finally:
        pool.terminate()


if __name__ == '__main__':
    main()
