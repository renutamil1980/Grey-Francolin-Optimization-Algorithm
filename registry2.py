"""Registry for papers P1-P4 (final designs)."""
from . import proposed2 as PR, comparators as CM

SET1 = ['OOA', 'RIME', 'COA', 'CoatiOA', 'BKA', 'CPO', 'SBOA', 'HO']          # BHIOA papers (P1, P3)
SET2 = ['SHO', 'WaOA', 'PumaO', 'ParrotO', 'HO', 'NRBO', 'CPO', 'SBOA']     # GFOA papers (P2, P4)
RIVALS = sorted(set(SET1 + SET2), key=lambda a: (SET1 + SET2).index(a))
PROPOSED = ['BHIOA', 'LO_BHIOA', 'GFOA', 'LO_GFOA']
LOABL = ['BHIOA_L', 'BHIOA_O', 'GFOA_L', 'GFOA_O']
OPABL = ['BHIOA_noMem', 'BHIOA_noProbe', 'BHIOA_noCons', 'GFOA_noCov', 'GFOA_noPath', 'GFOA_noRestart']

ALGS = {n: getattr(PR, n) for n in PROPOSED + LOABL + OPABL}
ALGS.update({n: getattr(CM, n) for n in RIVALS})

PAPERS = {
    'P1': dict(main='BHIOA', rivals=SET1, abl=['BHIOA', 'BHIOA_noMem', 'BHIOA_noProbe', 'BHIOA_noCons']),
    'P2': dict(main='GFOA', rivals=SET2, abl=['GFOA', 'GFOA_noCov', 'GFOA_noPath', 'GFOA_noRestart']),
    'P3': dict(main='LO_BHIOA', rivals=SET1, abl=['LO_BHIOA', 'BHIOA_L', 'BHIOA_O', 'BHIOA']),
    'P4': dict(main='LO_GFOA', rivals=SET2, abl=['LO_GFOA', 'GFOA_L', 'GFOA_O', 'GFOA']),
}

LABEL = {'BHIOA': 'BHIOA', 'LO_BHIOA': 'LO-BHIOA', 'GFOA': 'GFOA', 'LO_GFOA': 'LO-GFOA',
         'BHIOA_L': 'BHIOA-L', 'BHIOA_O': 'BHIOA-O', 'GFOA_L': 'GFOA-L', 'GFOA_O': 'GFOA-O',
         'BHIOA_noMem': 'BHIOA-noMem', 'BHIOA_noProbe': 'BHIOA-noProbe', 'BHIOA_noCons': 'BHIOA-noCons',
         'GFOA_noCov': 'GFOA-noCov', 'GFOA_noPath': 'GFOA-noPath', 'GFOA_noRestart': 'GFOA-noRestart',
         'OOA': 'OOA', 'RIME': 'RIME', 'COA': 'COA', 'CoatiOA': 'CoatiOA', 'BKA': 'BKA', 'CPO': 'CPO',
         'SBOA': 'SBOA', 'SHO': 'SHO', 'WaOA': 'WaOA', 'PumaO': 'PO', 'ParrotO': 'ParrotO',
         'HO': 'HO', 'NRBO': 'NRBO'}
