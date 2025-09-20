# -*- coding: utf-8 -*-

import pyshrg
from framework.common.progress import ProgressBar
from pyshrg_utils import PySHRGPool, pyshrg_parse_args


def _parsing_worker(context: pyshrg.Context, graph_index):
    code = context.parse(graph_index)
    if code == pyshrg.ParserError.kNone:
        return graph_index, code, context.count_items(context.result_item)
    return graph_index, code, -1


def main(argv=None):
    manager, options = pyshrg_parse_args(argv)

    max_count = 0
    item_count = 0
    total_count = 0
    error_count = 0

    all_arguments = []
    for i in range(manager.graph_size):
        all_arguments.append((i,))

    progress = ProgressBar(stop=len(all_arguments), step=1, print_time=True)

    pool = PySHRGPool()
    try:
        for graph_index, code, count in \
                progress(pool.imap_unordered(_parsing_worker, all_arguments)):
            total_count += 1
            if code != pyshrg.ParserError.kNone:
                error_count += 1
            else:
                max_count = max(max_count, count)
                item_count += count

            success_count = total_count - error_count
            progress.set_postfix({
                'avg': int(item_count / max(1, success_count) + 0.5),
                'max': max_count,
                'err': f'{error_count}({success_count/total_count:.2f}%)'
            })
    finally:
        pool.terminate()


if __name__ == '__main__':
    main()
