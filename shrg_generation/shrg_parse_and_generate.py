# -*- coding: utf-8 -*-

from sacrebleu import corpus_bleu

import pyshrg
from framework.common.logger import open_file
from framework.common.progress import ProgressBar
from pyshrg_utils import PySHRGParserOptions, PySHRGPool, pyshrg_parse_args


class MainOptions(PySHRGParserOptions):
    output_path: str = '-'


def _parsing_worker(context: pyshrg.Context, graph_index):
    code = context.parse(graph_index)
    if code == pyshrg.ParserError.kNone:
        context.generate()
    return graph_index, code, str(context.sentence)


def main(argv=None):
    manager, options = pyshrg_parse_args(argv, MainOptions, abbrevs={'output_path': '-o'})

    error_count = 0

    all_arguments = []
    for i in range(manager.graph_size):
        all_arguments.append((i,))

    progress = ProgressBar(stop=len(all_arguments), print_time=True)
    pool = PySHRGPool()
    with open_file(options.output_path, 'w') as fp:
        try:
            hypotheses = []
            references = []
            sentence_ids = []
            for graph_index, code, sentence in \
                    progress(pool.imap_unordered(_parsing_worker, all_arguments)):
                graph = manager.get_graph(graph_index)

                if code != pyshrg.ParserError.kNone:
                    error_count += 1
                    # logger.error('%s %s', graph.sentence_id, code)
                else:
                    hypotheses.append(sentence.lower())
                    references.append(graph.lemma_sequence.lower())
                    sentence_ids.append(graph.sentence_id)

                    fp.write('### ' + graph.sentence_id + '\n')
                    fp.write('>>> ' + references[-1] + '\n')
                    fp.write('<<< ' + hypotheses[-1] + '\n')

                progress.set_postfix({'error_count': error_count})

            print(corpus_bleu(hypotheses, [references], tokenize='none').format())
        finally:
            pool.terminate()


if __name__ == '__main__':
    main()
