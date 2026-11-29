"""Export predicted monophonic semantic events without rounding fractional pitch.

Pitch/duration roundtrip is checked. Rhythm consistency and layout are unverified.
"""
from fractions import Fraction as F
from math import lcm
from xml.etree import ElementTree as ET
from events import decode,DUR,KEYS,duration_name,reference_events

XML_TYPES={'quadruple_whole':'long','double_whole':'breve','whole':'whole','half':'half','quarter':'quarter','eighth':'eighth','sixteenth':'16th','thirty_second':'32nd','sixty_fourth':'64th','hundred_twenty_eighth':'128th'}


def export(tokens,path):
 events=decode(tokens);div=lcm(1,*(e[3].denominator for e in events));div=lcm(div,96);omitted=[]
 root=ET.Element('score-partwise',version='4.0');ident=ET.SubElement(root,'identification');misc=ET.SubElement(ident,'miscellaneous')
 ET.SubElement(misc,'miscellaneous-field',name='status').text='Unverified CRNN prediction; exact event export, not corrected reference.'
 parts=ET.SubElement(root,'part-list');sp=ET.SubElement(parts,'score-part',id='P1');ET.SubElement(sp,'part-name').text='CRNN prediction'
 part=ET.SubElement(root,'part',id='P1');measure=None;number=0;attrs=None
 def new_measure():
  nonlocal number,measure,attrs
  number+=1;measure=ET.SubElement(part,'measure',number=str(number));attrs=None
  if number==1:attrs=ET.SubElement(measure,'attributes');ET.SubElement(attrs,'divisions').text=str(div)
 def attributes():
  nonlocal attrs
  if attrs is None:attrs=ET.SubElement(measure,'attributes')
  return attrs
 def add(event=None,q=F(1)):
  n=ET.SubElement(measure,'note')
  if event is None:ET.SubElement(n,'rest')
  else:
   s,o,a,q=event
   if q==0:ET.SubElement(n,'grace')
   p=ET.SubElement(n,'pitch');ET.SubElement(p,'step').text=s
   if a:ET.SubElement(p,'alter').text=str(float(a))
   ET.SubElement(p,'octave').text=str(o)
  if q:ET.SubElement(n,'duration').text=str(int(q*div))
  name=duration_name(q) if q else 'eighth'
  ratio=None
  if name is None:
   # Conventional tuplet type with exact played duration preserved separately.
   choices=[(abs(float(F(2,3)-q/d)),name,q/d) for name,d in DUR.items() if F(1,2)<=q/d<=1]
   if choices:_,name,ratio=min(choices)
  if name:
   bare=name.rstrip('.');dots=len(name)-len(bare);ET.SubElement(n,'type').text=XML_TYPES[bare]
   for _ in range(dots):ET.SubElement(n,'dot')
   if ratio is not None:
    tm=ET.SubElement(n,'time-modification');ET.SubElement(tm,'actual-notes').text=str(ratio.denominator);ET.SubElement(tm,'normal-notes').text=str(ratio.numerator)
  if event is not None:
   signs={F(0):'natural',F(-1):'flat',F(1):'sharp',F(-2):'flat-flat',F(2):'double-sharp',F(-11,25):'slash-flat',F(1,2):'quarter-sharp'}
   if a in signs:ET.SubElement(n,'accidental').text=signs[a]
 new_measure()
 for t in tokens:
  if t=='barline':
   if list(measure.findall('note')):new_measure()
  elif t.startswith('clef-'):
   clef=t.removeprefix('clef-');c=ET.SubElement(attributes(),'clef');ET.SubElement(c,'sign').text=clef[0];ET.SubElement(c,'line').text=clef[1:]
  elif t.startswith('keySignature-'):
   k=ET.SubElement(attributes(),'key');name=t.removeprefix('keySignature-');inverse={v:k for k,v in KEYS.items()}
   if name not in inverse:raise ValueError('Unsupported key '+name)
   ET.SubElement(k,'fifths').text=str(inverse[name])
  elif t.startswith('timeSignature-'):
   meter=t.removeprefix('timeSignature-');meter={'C':'4/4','C/':'2/2'}.get(meter,meter);a,b=meter.split('/');time=ET.SubElement(attributes(),'time');ET.SubElement(time,'beats').text=a;ET.SubElement(time,'beat-type').text=b
  elif t.startswith(('note-','gracenote-','exact-')):add(decode([t])[0])
  elif t.startswith('rest-'):
   name=t.removeprefix('rest-')
   if name.endswith('_fermata'):omitted.append('fermata:'+t);name=name.removesuffix('_fermata')
   bare=name.rstrip('.');dots=len(name)-len(bare);add(q=DUR[bare]*sum((F(1,2**i) for i in range(dots+1)),F(0)))
  elif t.startswith('exactrest-'):
   a,b=t.removeprefix('exactrest-').split('of');add(q=F(int(a),int(b)))
  elif t=='tie' or t.startswith('fermata'):
   # Retain the raw stream and disclose omitted non-graded notation. A predicted
   # tie can even connect different pitches; do not invent a corrected score.
   omitted.append(t)
  elif t.startswith('multirest-'):raise ValueError('Multirest export requires explicit multi-measure reconstruction')
  else:raise ValueError('Unsupported notation export '+t)
 if number>1 and not measure.findall('note'):part.remove(measure)
 ET.indent(root);ET.ElementTree(root).write(path,encoding='utf-8',xml_declaration=True)
 if reference_events(path)!=events:raise ValueError('Predicted event export failed exact roundtrip')
 return dict(pitched_events=len(events),divisions=div,omitted_nonpitched_tokens=omitted,scope='exact pitched-event export; bar timing, voices, ties and layout not certified')
