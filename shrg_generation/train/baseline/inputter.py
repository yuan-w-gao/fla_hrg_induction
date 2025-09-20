# -*- coding: utf-8 -*-

import torch
from overrides import overrides
from sacrebleu import corpus_bleu

from framework.common.dataclass_options import argfield
from framework.common.logger import open_file
from framework.train.inputter import Inputter


class GraphInputter(Inputter):

    class Options(Inputter.Options):
        parse_only: bool = False
        dump_steps: bool = argfield(False, active_time='predict')

    def compute_bleu(self, samples, outputs, output_files):
        references = []
        hypotheses = []

        if self.options.dump_steps:
            outputs = [(_[1] if _ is not None else _) for _ in outputs]

        for sample, pred_lemmas in zip(samples, outputs):
            if pred_lemmas is not None:
                references.append(sample['sentence'])
                hypotheses.append(pred_lemmas)

        bleu = corpus_bleu(hypotheses, [references], tokenize='none')

        num_samples = max(len(samples), 1)
        num_success = len(hypotheses)
        coverage = num_success / num_samples

        report_str = f'Coverage: {num_success}/{num_samples} {coverage * 100:.2f}%\n'
        report_str += bleu.format()
        self.logger.info('%s', report_str)

        with open_file(output_files[-1], 'w', logger=self.logger) as fp:
            fp.write(report_str)

        return bleu.score

    def compute_evalb(self, samples, outputs, output_files):
        # TODO
        pass

    @overrides
    def compute_metrics(self, dataloader, outputs, output_files):
        samples = dataloader.dataset.samples
        if self.options.parse_only:
            return self.compute_bleu(samples, outputs, output_files)
        return self.compute_bleu(samples, outputs, output_files)

    @overrides
    def write_outputs(self, output_path, dataloader, outputs):
        dataset = dataloader.dataset

        options = self.options
        extra_files = None
        if options.dump_steps:
            extra_files = [output_path + '.steps']

            torch.save((options.state_dict(),
                        self.statistics.rules_content,
                        [open_file(path, 'rb').read() for path in dataset.paths],
                        outputs),
                       open_file(extra_files[0], 'wb'))

            outputs = [(_[1] if _ is not None else _) for _ in outputs]

        with open_file(output_path, 'w', logger=self.logger) as fp:
            for sample, pred_lemmas in zip(dataset.samples, outputs):
                fp.write(sample['sample_id'] + '\n')

                fp.write('>>> ' + sample['sentence'] + '\n')
                if pred_lemmas is None:
                    fp.write('<<< FAILED !!!\n')
                else:
                    fp.write('<<< ' + pred_lemmas + '\n')

                fp.write('\n')

        return extra_files

    @overrides
    def split_outputs(self, batch_features, outputs):
        yield from outputs
