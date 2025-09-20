# -*- coding: utf-8 -*-

from typing import Optional
import os
from multiprocessing import cpu_count

from framework.common.dataclass_options import OptionsBase, SingleOptionsParser, argfield
from framework.common.logger import LOGGER
from SHRG.shrg_extract import DeepBankExtractor
from SHRG.shrg_extract_with_modified_tree import DeepBankExtractorWithModifiedTrees, GENERATE_FLAG

MESSAGE = ('When extracting CxG, it should be None.'
           'When extracting LxG, it should be None or a file generated during extracting CxG')

STANDARD_SPLITS = {
    'train': ['esl_data'],
}


class MainOptions(OptionsBase):
    grammar_name: str

    prefix: str
    tree_path: str
    data_path: str

    extraction: DeepBankExtractorWithModifiedTrees.Options

    modified_trees: Optional[str] = argfield(None, help=MESSAGE, nargs='?', const=GENERATE_FLAG)

    num_workers: int = -1


def extract_shrg_from_dataset(options, split_patterns, train_splits, extractor_builder):
    extractor = extractor_builder(options, split_patterns)
    extractor.set_prefix(options)

    os.makedirs(os.path.dirname(options.prefix), exist_ok=True)

    options.extraction.to_file(options.prefix + 'config')

    num_workers = options.num_workers
    if num_workers == -1:
        num_workers = min(cpu_count(), 8)

    for split, _ in split_patterns:
        output_prefix = options.prefix + split
        LOGGER.info('use %d processes', num_workers)
        LOGGER.info('output_prefix: %s', output_prefix)
        LOGGER.info('begin to extract rules ...')

        training = (split in train_splits)
        results = extractor.get_split(split, num_workers=num_workers, training=training)

        LOGGER.info('begin to write results ...')

        extractor.save(sorted(results.values(), key=lambda _: _[1]),
                       options.prefix + split,
                       training=training)


def create_parser(options_class):
    parser = SingleOptionsParser()
    parser.add_argument('--force', '-F', default=False, action='store_true')
    parser.add_argument('--tags', '-T', default=['train'], nargs='+')
    parser.add_argument('--filename', '-FN')

    options = options_class()
    options.prefix = 'outputs/shrg/grammars/{grammar}.{graph_type}.{suffix}/'
    # options.tree_path = 'data/deepbank1.1/java_out'
    # options.data_path = 'data/deepbank1.1/export'
    # options.data_path = '/Users/yuangao/graph_parser/fla/experiments/child_corrected_by_age/for_extraction/export'
    # options.tree_path = '/Users/yuangao/graph_parser/fla/experiments/child_corrected_by_age/for_extraction/java_out'

    parser.setup(
        options_class,
        default_instance=options,
        abbrevs={
            'grammar_name': 'grammar_name',
            'prefix': '-p',
            'tree_path': '-J',
            'data_path': '-D',
            'extraction': {
                'graph_type': '-g',
                'detect_function': '-d',
                'modify_tree': '-s',
                'modify_label': '-S',
                'remove_null_semantic': '-l',
                'remove_disconnected': '-r',
                'fully_lexicalized': '--fully_lexicalized',
                'fix_hyphen': '-f',
                'ep_permutation': '-e',
                'label_type': '-L',
                'delexicalize': '--delex'
            }
        }
    )

    return parser


def main(argv=None):
    parser = create_parser(MainOptions)

    options = parser.parse_args(argv)
    print(options.pretty_format())
    try:
        tags = parser.extra_options.tags
        filename = parser.extra_options.filename
        STANDARD_SPLITS = {'train': [filename],}
        train_splits = ({'train'} if not parser.extra_options.force else tags)
        split_patterns = [(tag, STANDARD_SPLITS[tag]) for tag in tags]

        if options.modified_trees is None:
            builder = DeepBankExtractor
        else:
            builder = DeepBankExtractorWithModifiedTrees

        extract_shrg_from_dataset(options, split_patterns, train_splits, builder)
    except KeyboardInterrupt:
        LOGGER.warn('Stop.')


if __name__ == '__main__':
    main()
