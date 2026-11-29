"""PrIMuS semantic labels plus explicit exact rational events for adaptation."""
import sys,re
from pathlib import Path
from fractions import Fraction as F
from xml.etree import ElementTree as ET
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'common'))
from evaluate_notes import reference_events,compare

DUR={'quadruple_whole':F(16),'double_whole':F(8),'whole':F(4),'half':F(2),'quarter':F(1),'eighth':F(1,2),'sixteenth':F(1,4),'thirty_second':F(1,8),'sixty_fourth':F(1,16),'hundred_twenty_eighth':F(1,32)}
KEYS={-7:'CbM',-6:'GbM',-5:'DbM',-4:'AbM',-3:'EbM',-2:'BbM',-1:'FM',0:'CM',1:'GM',2:'DM',3:'AM',4:'EM',5:'BM',6:'F#M',7:'C#M'}
EXACT=re.compile(r'exact-([A-G])(-?\d+)_a(-?\d+)of(\d+)_q(\d+)of(\d+)')
NATIVE=re.compile(r'(note|gracenote)-([A-G])([#b]*)(-?\d+)_(\w+)(\.*)')


def exact(e):
 s,o,a,q=e
 return f'exact-{s}{o}_a{a.numerator}of{a.denominator}_q{q.numerator}of{q.denominator}'


def duration_name(q):
 for name,d in DUR.items():
  for dots in range(4):
   if q==d*sum((F(1,2**i) for i in range(dots+1)),F(0)):return name+'.'*dots
 return None


def note_token(e):
 s,o,a,q=e;duration=duration_name(q)
 if a.denominator!=1 or duration is None:return exact(e)
 return f'{"gracenote" if q==0 else "note"}-{s}{"#"*int(a) if a>0 else "b"*int(-a)}{o}_{duration}'


def decode(tokens):
 events=[]
 for t in tokens:
  if t.startswith('exactrest-'):
   m=re.fullmatch(r'exactrest-(\d+)of(\d+)',t)
   if not m or F(int(m[1]),int(m[2]))<=0:raise ValueError(f'Invalid rest {t}')
   continue
  m=EXACT.fullmatch(t)
  if m:
   s,o,a,ad,q,qd=m.groups();events.append((s,int(o),F(int(a),int(ad)),F(int(q),int(qd))));continue
  m=NATIVE.fullmatch(t)
  if m:
   kind,s,a,o,d,dots=m.groups()
   if d not in DUR:raise ValueError(f'Unsupported duration {t}')
   q=F(0) if kind=='gracenote' else DUR[d]*sum((F(1,2**i) for i in range(len(dots)+1)),F(0))
   events.append((s,int(o),F(a.count('#')-a.count('b')),q));continue
  if t.startswith(('note-','gracenote-','exact-')):raise ValueError(f'Malformed pitched event {t}')
  if not (t=='barline' or t.startswith(('clef-','keySignature-','timeSignature-','rest-','multirest-','tie','fermata'))):raise ValueError(f'Unknown semantic token {t}')
 return events


def targets(path):
 root=ET.parse(path).getroot()
 for e in root.iter():e.tag=e.tag.split('}')[-1]
 if root.tag!='score-partwise' or len(root.findall('part'))!=1:raise ValueError('Single part required')
 tokens=[];div=None
 for measure in root.findall('part/measure'):
  if measure.find('backup') is not None or measure.find('forward') is not None:raise ValueError('Polyphonic timing unsupported')
  attrs=measure.find('attributes')
  if attrs is not None:
   if attrs.findtext('divisions'):div=F(attrs.findtext('divisions'))
   clef=attrs.find('clef')
   if clef is not None:tokens.append('clef-'+clef.findtext('sign')+clef.findtext('line'))
   key=attrs.find('key')
   if key is not None:
    if key.find('key-alter') is not None:raise ValueError('Microtonal key signature unsupported')
    tokens.append('keySignature-'+KEYS[int(key.findtext('fifths','0'))])
   time=attrs.find('time')
   if time is not None:tokens.append('timeSignature-'+time.findtext('beats')+'/'+time.findtext('beat-type'))
  for n in measure.findall('note'):
   if n.find('chord') is not None:raise ValueError('Chord target unsupported')
   q=F(0) if n.find('grace') is not None else F(n.findtext('duration'))/div
   p=n.find('pitch')
   if p is not None:tokens.append(note_token((p.findtext('step'),int(p.findtext('octave')),F(p.findtext('alter','0')),q)))
   elif n.find('rest') is not None:
    name=duration_name(q);tokens.append('rest-'+name if name else f'exactrest-{q.numerator}of{q.denominator}')
   else:raise ValueError('Unpitched note unsupported')
  tokens.append('barline')
 if decode([t for t in tokens if not t.startswith('exactrest-')])!=reference_events(path):raise ValueError('Target roundtrip failed')
 return tokens
