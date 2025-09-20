# -*- coding: utf-8 -*-

import tempfile
from typing import Optional

from overrides import overrides

from framework.common.dataclass_options import argfield
from framework.common.logger import open_file
from framework.data.statistics import Statistics
from pyshrg_utils import PySHRGOptions, pyshrg_init


class SHRGStatistics(Statistics):
    class Options(Statistics.Options):
        pyshrg: PySHRGOptions

        rules_path: Optional[str] = argfield(None, predict_default=None)

    def __init__(self, options):
        super().__init__(options)

        self._manager = None

        if options.training and options.rules_path is not None:
            # load rules from file when training is True
            self._load(options.rules_path)
            options.rules_path = None

    @property
    def num_hrgs(self):
        assert self._manager is not None
        return self._manager.hrg_size

    @overrides
    def __extra_repr__(self):
        if self._manager is not None:
            return [f'rules=(HRG/{self._manager.hrg_size}, SHRG/{self._manager.shrg_size})']
        return ['rules=(not loaded)']

    @overrides
    def state_dict(self):
        saved_state = super().state_dict()
        saved_state['__rules'] = self.rules_content
        return saved_state

    @overrides
    def load_state_dict(self, state):
        with tempfile.NamedTemporaryFile() as tmp:
            with open(tmp.name, 'wb') as fp:
                fp.write(state.pop('__rules'))

            self._load(tmp.name)

        super().load_state_dict(state)

    def _load(self, rules_path):
        self.rules_content = open_file(rules_path, 'rb').read()
        self._manager = pyshrg_init(rules_path, options=self.pyshrg)
