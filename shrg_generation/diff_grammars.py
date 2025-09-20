# -*- coding: utf-8 -*-

import os
import pickle
import sys

path1 = sys.argv[1]
path2 = sys.argv[2]

shrg_rules1 = pickle.load(open(os.path.join(path1, 'train.counter.p'), 'rb'))[0]
shrg_rules1 = set(shrg_rules1.keys())
shrg_rules2 = pickle.load(open(os.path.join(path2, 'train.counter.p'), 'rb'))[0]
shrg_rules2 = set(shrg_rules2.keys())

print('Diff SHRG rules:')
print('R1 =', len(shrg_rules1))
print('R2 =', len(shrg_rules2))
print('R1 - R2 =', len(shrg_rules1 - shrg_rules2))
print('R2 - R1 =', len(shrg_rules2 - shrg_rules1))
print('R1 ∩ R2 =', len(shrg_rules1 & shrg_rules2))

hrg_rules1 = set(rule.hrg for rule in shrg_rules1 if rule.hrg is not None)
hrg_rules2 = set(rule.hrg for rule in shrg_rules2 if rule.hrg is not None)
del shrg_rules1, shrg_rules2

print('Diff HRG rules:')
print('R1 =', len(hrg_rules1))
print('R2 =', len(hrg_rules2))
print('R1 - R2 =', len(hrg_rules1 - hrg_rules2))
print('R2 - R1 =', len(hrg_rules2 - hrg_rules1))
print('R1 ∩ R2 =', len(hrg_rules1 & hrg_rules2))


nonlexical_hrg_rules1 = set(hrg for hrg in hrg_rules1
                            if any(not edge.is_terminal for edge in hrg.rhs.edges))
nonlexical_hrg_rules2 = set(hrg for hrg in hrg_rules2
                            if any(not edge.is_terminal for edge in hrg.rhs.edges))
del hrg_rules1, hrg_rules2

print('Diff Nonlexical-HRG rules:')
print('R1 =', len(nonlexical_hrg_rules1))
print('R2 =', len(nonlexical_hrg_rules2))
print('R1 - R2 =', len(nonlexical_hrg_rules1 - nonlexical_hrg_rules2))
print('R2 - R1 =', len(nonlexical_hrg_rules2 - nonlexical_hrg_rules1))
print('R1 ∩ R2 =', len(nonlexical_hrg_rules1 & nonlexical_hrg_rules2))
