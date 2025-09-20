# -*- coding: utf-8 -*-

import glob
import os
import re
from collections import defaultdict

from framework.common.logger import LOGGER
from SHRG.const_tree import ConstTree

EMPTY = '__EMPTY__'


def set_parent_and_head_for_tree(root):
    children = root.children
    for child in children:
        child.parent = root
        if isinstance(child, ConstTree):
            set_parent_and_head_for_tree(child)

    if len(children) == 1 and not isinstance(children[0], ConstTree):
        root.index = children[0]
    else:
        root.index = None
        for child in children:
            if child.tag.endswith('#HEAD'):
                assert root.index is None
                root.index = child.index


def is_empty_category(token):
    return token.startswith('*')


def split_sections(part):
    lines = [line for line in part.split('\n') if line.strip()]
    section_head, section = None, []
    index = 0
    while index < len(lines):
        line = lines[index].rstrip()
        index += 1
        if line[0].isspace():
            assert section_head is not None
            section.append(line)
        else:
            if section_head is not None:
                yield section_head, section
                section = []
            assert lines[index].startswith('---'), lines[index]
            section_head = line.strip(':')
            index += 1

    if section:
        yield section_head, section


def preprocess_string(string):
    return string.replace('``', '"') \
                 .replace("''", '"') \
                 .replace('-LCB-', '{') \
                 .replace('-RCB-', '}') \
                 .replace('-LRB-', '(').replace('-RRB-', ')')


def read_onf_file(onf_file, read_trees=False, ignore_regexp=None):
    data = open(onf_file).read()
    parts = [part.strip() for part in re.split('[-=]{100,}', data) if part]
    for part in parts:
        part = dict(split_sections(part))
        lines = part.get('Plain sentence')
        if lines is None:
            assert len(part) == 1
            continue
        corefs = defaultdict(set)
        leaves = []

        indent = None
        for line in part['Leaves']:
            if not re.search(r'^\s+coref:', line):
                if indent is None:
                    indent = line.index('0')
                if line[indent].isdigit():  # token line
                    index, token = line.strip().split()
                    assert int(index) == len(leaves)
                    if is_empty_category(token):
                        token = EMPTY
                    else:
                        token = preprocess_string(token)
                    leaves.append(token)
                continue
            m = re.search(r':[A-Z ]+(\S+)\s+([0-9]+)-([0-9]+)', line)
            coref_id, start, end = m.group(1), int(m.group(2)), int(m.group(3))
            label = line[m.start(0) + 1:m.start(1)].strip().replace(' ', '_')
            if ignore_regexp and re.match(ignore_regexp, label):
                continue
            corefs[coref_id].add((label, (start, end)))

        data = {'corefs': corefs, 'leaves': leaves}
        if read_trees:
            data['tree'] = re.sub(r'\s+', ' ', ' '.join(part['Tree']))

        yield data


def iter_ontonotes(directory, read_trees=False, ignore_regexp=None):
    files = glob.glob(os.path.join(directory, 'data/files/data/english/annotations/nw/wsj/*/*.onf'))
    for onf_file in files:
        doc_index = onf_file[-8:-4]
        for sentence_index, data in \
                enumerate(read_onf_file(onf_file, read_trees, ignore_regexp), 1):
            data['doc_index'] = doc_index
            data['sentence_id'] = f'2{doc_index}{sentence_index:03d}'
            yield data


def load_ontonotes(directory, filter_fn=None,
                   read_trees=True, read_tree_heads=True, ignore_regexp=None):
    LOGGER.info('Loading ontonotes ...')
    ontonotes = {}
    for data in iter_ontonotes(directory, read_trees=read_trees, ignore_regexp=ignore_regexp):
        if not filter_fn or filter_fn(data):
            ontonotes[data['sentence_id']] = data
    LOGGER.info('Loaded %d sentences with coreferences', len(ontonotes))

    if read_tree_heads:
        trees = open(os.path.join(directory, 'ontonotes-tree.headed')).read().strip().split('\n')
        ids = open(os.path.join(directory, 'ontonotes-ids')).read().strip().split('\n')

        trees = dict(zip(ids, trees))
        for sentence_id, data in ontonotes.items():
            tree, lexicons = ConstTree.from_string(trees[sentence_id])
            tree = tree.children[0]
            tree.parent = None

            set_parent_and_head_for_tree(tree)
            data['tree'] = lexicons

    return ontonotes


def load_ontonotes_docs(directory, filter_fn=None,
                        read_trees=True, read_tree_heads=True, ignore_regexp=None):
    ontonotes = load_ontonotes(directory, filter_fn, read_trees, read_tree_heads, ignore_regexp)

    ontonotes_by_doc = {}
    for data in ontonotes.values():
        ontonotes_by_doc.setdefault(data['doc_index'], []).append(data)

    for doc in ontonotes_by_doc.values():
        doc.sort(key=lambda data: data['sentence_id'])

    LOGGER.info('Loaded %d docs', len(ontonotes_by_doc))

    return ontonotes_by_doc
