import json,sys
from pathlib import Path
from plan import SCHEDULE
scope=json.loads(Path(__file__).with_name('scope.json').read_text())['scope']
assert scope in ('full','targeted')
groups=['sst2','regime','gain','lm'] if scope=='full' else ['sst2','regime']
matrix={'include':[{'dataset':group,'seed':seed,'prepared':('agnews' if group in ('regime','gain') else group)} for group in groups for seed in SCHEDULE[group]]}
data=['agnews','sst2','lm'] if scope=='full' else ['agnews','sst2']
print('matrix='+json.dumps(matrix,separators=(',',':')))
print('data='+json.dumps(data,separators=(',',':')))
