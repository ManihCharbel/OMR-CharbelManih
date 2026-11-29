import json
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
from xml.etree import ElementTree as E
base=Path('zeus/runs/visual_targets_004/pilot')
quality=json.loads(Path('zeus/runs/visual_semantic_disagreements.json').read_text())
ambiguous={(r['id'],e['index']):e for r in quality['records'] for e in r['events']}
report={}
for split in ('validation','test','source_synthetic_test'):
 counts=Counter();micro=[];ordinary_false=[]
 for p in (base/split).glob('*.json'):
  if p.name=='summary.json':continue
  d=json.loads(p.read_text());xml=base/(split+'_xml')/(p.stem+'.musicxml')
  notes=[n for n in E.parse(xml).getroot().findall('.//note') if n.find('pitch') is not None]
  for a in d['alignment']:
   r,q=a['reference'],a['prediction'];sign=None
   if q is not None:sign=notes[a['prediction_index']].findtext('accidental')
   if r is not None and F(r[2]).denominator!=1:
    micro.append(dict(id=p.stem,**a,explicit_predicted_accidental=sign))
   if r is not None and q is not None and F(r[2]).denominator==1 and F(q[2]).denominator!=1:
    origin='explicit_fractional_glyph' if sign in ('slash-flat','quarter-sharp') else 'carried_fractional_state'
    counts[origin]+=1
    uncertain=ambiguous.get((p.stem,a['reference_index']))
    consistent=bool(uncertain and list(uncertain['visual_decode'][:3])==q[:3])
    counts['consistent_with_recorded_visual_ambiguity']+=consistent
    ordinary_false.append(dict(id=p.stem,**a,origin=origin,consistent_with_visual_ambiguity=consistent))
 report[split]=dict(false_fractional_breakdown=dict(counts),microtonal_events=micro,false_fractional_ordinary_events=ordinary_false,
 recovered_note_drops=sum(json.loads(p.read_text()).get('decoder_warnings','').count('Dropped ambiguous note') for p in (base/split).glob('*.json') if p.name!='summary.json'))
Path('zeus/runs/arabic_error_analysis.json').write_text(json.dumps(report,indent=2)+'\n')
for k,v in report.items():
 print(k,v['false_fractional_breakdown'],'dropped',v['recovered_note_drops'])
 print('microerrors',[(e['id'],e['reference'],e['prediction']) for e in v['microtonal_events'] if e['reference']!=e['prediction']][:10])
