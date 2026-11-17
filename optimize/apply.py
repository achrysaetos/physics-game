"""Writes gains into the defaults of core/deadweight.cc's tune table.

usage: python3 optimize/apply.py "kKneelTime=0.2,kKneelCom=0.7"
   or: python3 optimize/apply.py optimize/runs/<run>/state.json   (that run's best)
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
arg = sys.argv[1]
spec = json.load(open(arg))['best']['spec'] if arg.endswith('.json') else arg
path = f'{ROOT}/core/deadweight.cc'
src = open(path).read()
table = src[src.index('double tune[kTuneCount] = {'):]
table = table[:table.index('};') + 2]
new = table
for kv in spec.split(','):
    name, value = kv.split('=')
    line = re.compile(rf'^(\s*)-?[\d.e+-]+(,\s*// {name}\b.*)$', re.M)
    if not line.search(new):
        sys.exit(f'no default for {name}')
    new = line.sub(lambda m: f'{m.group(1)}{float(value):.4g}{m.group(2)}', new)
open(path, 'w').write(src.replace(table, new))
print(f'applied {len(spec.split(","))} gains')
