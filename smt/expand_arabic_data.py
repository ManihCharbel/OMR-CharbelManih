"""Raw training scans -> SMT drafts -> authored microtonal XML -> MuseScore pairs.

The authored XML defines new synthetic music, not a certified book transcription.
All planted notes and rhythm edits are recorded. Admission requires visual review.
"""
import argparse
import copy
import hashlib
import json
import os
import subprocess
import textwrap
from fractions import Fraction as F
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import torch
from PIL import Image, ImageChops, ImageDraw, ImageFont
from arabic_encoding import BASE, decode_tokens, reference_events, target_tokens
from train_arabic import load_model, normalize_staff, save_json

ROOT = Path(__file__).resolve().parents[1]
PAGES = ['006_right', '008_left', '011_left', '014_left']
ANGLES = {'006_right': -.5, '008_left': 2.5, '011_left': 3.2, '014_left': 2.4}
RAW = Path('/home/charbelmanih/Documents/Dataset')
PAGE_XML = ('<defaults><scaling><millimeters>7</millimeters><tenths>40</tenths></scaling>'
            '<page-layout><page-height>900</page-height><page-width>4200</page-width>'
            '<page-margins type="both"><left-margin>60</left-margin><right-margin>60</right-margin>'
            '<top-margin>60</top-margin><bottom-margin>60</bottom-margin></page-margins></page-layout></defaults>')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def staff_lines(image, threshold=.4, min_space=3, tolerance=1.35):
    projection = (np.array(image) < 150).mean(1)
    groups = []
    for y in np.where(projection > threshold)[0]:
        if not groups or y > groups[-1][-1]+2:
            groups.append([int(y)])
        else:
            groups[-1].append(int(y))
    centers = [float(np.mean(g)) for g in groups]
    result = []
    for i in range(len(centers)-4):
        lines = centers[i:i+5]; diffs = np.diff(lines)
        if min(diffs) > min_space and max(diffs)/min(diffs) < tolerance:
            if not result or lines[0] > result[-1][-1]:
                result.append(lines)
    return result


def raw_crops(output, staff_start=0, staff_count=2):
    inventory = {r['page_id']:r for r in json.loads((ROOT/'data/curation/manifest.json').read_text())}
    records = []
    for page in PAGES:
        row = inventory[page]; raw = RAW/Path(row['source_image']).name
        if sha(raw) != row['source_sha256']:
            raise ValueError('Raw scan hash mismatch')
        page_image = Image.open(raw).convert('L').crop(row['crop_box'])
        page_image = page_image.rotate(ANGLES[page], resample=Image.Resampling.BILINEAR, fillcolor=255)
        preview = page_image.copy(); preview.thumbnail((1000, 1400))
        lines = staff_lines(preview)
        if len(lines) < staff_start+staff_count:
            raise ValueError(f'Insufficient detected staffs: {page}')
        factor = page_image.width/preview.width
        for index in range(staff_start,staff_start+staff_count):
            g=lines[index]
            g = np.array(g)*factor; spacing = float(np.median(np.diff(g)))
            y0 = max(0, int(g[0]-3.5*spacing)); y1 = min(page_image.height, int(g[-1]+3.5*spacing))
            strip = np.array(page_image)[int(g[0]):int(g[-1])+1] < 150
            cols = np.where(strip.mean(0) > .12)[0]
            x0 = max(0, int(cols[0]-spacing)); x1 = min(page_image.width, int(cols[-1]+spacing))
            crop = page_image.crop((x0,y0,x1,y1))
            # Raw scans use known detected geometry, rather than the clean-render detector.
            scale = 9/spacing
            resized = crop.resize((round(crop.width*scale), round(crop.height*scale)), Image.Resampling.BILINEAR)
            top = 57-round((g[0]-y0)*scale)
            if top < 0 or top+resized.height > 256:
                raise ValueError('Raw staff would be clipped')
            canvas = Image.new('L',(resized.width,256),255); canvas.paste(resized,(0,top))
            ident = f'{page}_staff{index+1:02d}'
            directory = output/'drafts'/ident; directory.mkdir(parents=True)
            crop.save(directory/'source_crop.png'); canvas.save(directory/'model_input.png')
            record = dict(id=ident, source_page=page, source_group=raw.stem,
                          raw_path=str(raw), raw_sha256=sha(raw), split='train',
                          page_crop=row['crop_box'], deskew_degrees=ANGLES[page],
                          staff_box_in_deskewed_page=[x0,y0,x1,y1], staff_lines=g.tolist(),
                          scaling=scale, top_padding=top, directory=str(directory))
            save_json(directory/'provenance.json',record); records.append(record)
    return records


def recognize(records, checkpoint):
    model, loading = load_model(checkpoint,'cuda'); model.eval(); model.maxlen=385
    result=[]; failures=[]
    for record in records:
        d=Path(record['directory']); image=Image.open(d/'model_input.png').convert('L')
        tensor=torch.from_numpy(np.array(image,dtype=np.float32)/255)[None,None].to('cuda')
        with torch.inference_mode(): tokens,_=model.predict(tensor,convert_to_str=True)
        save_json(d/'tokens.json',tokens)
        (d/'prediction.arkrn').write_text(''.join(tokens).replace('<b>','\n').replace('<s>',' ').replace('<t>','\t'))
        try:
            if len(tokens)>=384: raise ValueError('Truncated draft')
            events=decode_tokens(tokens,require_header=True)
            usable=[e for e in events if e[3]>0 and 3<=e[1]<=6]
            if len(usable)<8: raise ValueError('Too few usable source notes')
            save_json(d/'draft_events.json',events)
            record.update(checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint/'model.safetensors'),
                          loading=loading, draft_event_count=len(events), status='unverified_model_draft')
            save_json(d/'provenance.json',record); result.append((record,usable))
        except Exception as exc: failures.append(dict(id=record['id'],error=str(exc)))
    return result,failures


def add_note(measure, event=None, duration=F(1)):
    note=ET.SubElement(measure,'note')
    if event is None: ET.SubElement(note,'rest')
    else:
        step,octave,alter,_=event
        pitch=ET.SubElement(note,'pitch'); ET.SubElement(pitch,'step').text=step
        if alter: ET.SubElement(pitch,'alter').text=str(float(alter))
        ET.SubElement(pitch,'octave').text=str(octave)
    ET.SubElement(note,'duration').text=str(int(duration*16))
    types={F(4):'whole',F(2):'half',F(1):'quarter',F(1,2):'eighth',F(1,4):'16th'}
    ET.SubElement(note,'type').text=types[duration]
    if event is not None:
        signs={F(0):'natural',F(-1):'flat',F(1):'sharp',F(-2):'flat-flat',F(2):'double-sharp',F(-11,25):'slash-flat',F(1,2):'quarter-sharp'}
        ET.SubElement(note,'accidental').text=signs[alter]
        ET.SubElement(note,'stem').text='up'


def authored_xml(record, events, variant, directory):
    root=ET.fromstring(f'<score-partwise version="4.0">{PAGE_XML}<part-list><score-part id="P1"><part-name print-object="no"/></score-part></part-list><part id="P1"/></score-partwise>')
    part=root.find('part'); number=0; current=None; remaining=F(0)
    meter=(15,16) if variant%4==3 else (8,8)
    fifths=(0,0,0,0,-2,-4,1,0)[variant%8]
    capacity=F(meter[0]*4,meter[1]); changes=[]; authored=[]; insertion_count=0
    def measure():
        nonlocal number
        number+=1; m=ET.SubElement(part,'measure',number=str(number))
        if number==1:
            a=ET.SubElement(m,'attributes'); ET.SubElement(a,'divisions').text='16'
            k=ET.SubElement(a,'key'); ET.SubElement(k,'fifths').text=str(fifths)
            t=ET.SubElement(a,'time');ET.SubElement(t,'beats').text=str(meter[0]);ET.SubElement(t,'beat-type').text=str(meter[1])
            c=ET.SubElement(a,'clef');ET.SubElement(c,'sign').text='G';ET.SubElement(c,'line').text='2'
        return m
    def fill():
        nonlocal remaining
        for q in (F(4),F(2),F(1),F(1,2),F(1,4)):
            while remaining>=q: add_note(current,duration=q);remaining-=q
        if remaining: raise ValueError('Non-dyadic measure remainder')
    for i in range(16):
        source=events[(i+variant*4)%len(events)]
        s,o,a,q=source
        if a not in (F(0),F(-1),F(1),F(-2),F(2),F(-11,25),F(1,2)): a=F(0)
        # Explicitly authored rhythm, not a purported correction of the book.
        q=(F(1,4),F(1,2),F(1))[(i+variant)%3]
        planted_here=(i%2==variant%2) if variant<4 else (i%(4 if variant%2==0 else 3)==variant%2)
        if planted_here:
            planted=(i//2+variant+PAGES.index(record['source_page'])*2)
            s='BCDEFGAB'[planted%8];o=4+(planted//7)%2
            a=F(-11,25) if insertion_count%2==0 else F(1,2)
            insertion_count+=1
        event=(s,o,a,q); authored.append(event)
        changes.append(dict(note_index=i,source_event=source,authored_event=event,
                            synthetic_microtonal_insertion=planted_here,
                            source_index=(i+variant*4)%len(events)))
        if current is None or q>remaining:
            if current is not None: fill()
            current=measure();remaining=capacity
        add_note(current,event,q);remaining-=q
    fill()
    bar=ET.SubElement(current,'barline',location='right');ET.SubElement(bar,'bar-style').text='light-heavy'
    ET.indent(root); ET.ElementTree(root).write(directory/'authored_input.musicxml',encoding='utf-8',xml_declaration=True)
    save_json(directory/'synthetic_changes.json',dict(scope='authored exercise derived from unverified scan draft; no source transcription accuracy claim',
                source=record, meter=meter, changes=changes, explicit_accidentals='all notes; no implicit ambiguous scope',
                rhythm='authored dyadic durations; complete measures padded with rests'))
    return authored


def render_and_check(directory, executable, expected):
    job=[{'in':str((directory/'authored_input.musicxml').resolve()),
          'out':[str((directory/'reference.musicxml').resolve()),str((directory/'render.png').resolve()),str((directory/'render.svg').resolve())]}]
    save_json(directory/'job.json',job)
    env=dict(os.environ,QT_QPA_PLATFORM='offscreen',XDG_CONFIG_HOME=str((directory/'qt_config').resolve()))
    completed=subprocess.run([str(executable.resolve()),'-platform','offscreen','-r','150','-j',str((directory/'job.json').resolve())],
                              env=env,capture_output=True,text=True,timeout=120)
    (directory/'renderer.log').write_text(completed.stdout+'\n'+completed.stderr)
    if completed.returncode: raise ValueError('MuseScore rendering failed')
    ref=directory/'reference.musicxml'; actual=reference_events(ref)
    if actual!=expected: raise ValueError('MuseScore import changed pitched events; quarantined')
    pages=list(directory.glob('render*.png'))
    if len(pages)!=1: raise ValueError('Expected one rendered page')
    im=Image.open(pages[0]).convert('L'); bbox=ImageChops.difference(im,Image.new('L',im.size,255)).getbbox()
    im=im.crop((max(0,bbox[0]-20),max(0,bbox[1]-30),min(im.width,bbox[2]+20),min(im.height,bbox[3]+30)))
    # A page with more than one staff must never be paired with a single cropped staff.
    detected=staff_lines(im,threshold=.70,min_space=3,tolerance=1.3)
    if len(detected)!=1: raise ValueError(f'Expected one staff, found {len(detected)}')
    # Retain the entire ink bounding box: high notes can have stems extending
    # beyond a fixed four-space crop. Only outer white paper is removed.
    bbox=ImageChops.difference(im,Image.new('L',im.size,255)).getbbox()
    cropped=im.crop((max(0,bbox[0]-6),max(0,bbox[1]-6),min(im.width,bbox[2]+6),min(im.height,bbox[3]+6)))
    cropped.save(directory/'image.png'); normalize_staff(cropped,256)
    tree=ET.parse(ref).getroot();durations=[];division=None
    for m in tree.findall('part/measure'):
        if m.findtext('attributes/divisions'):division=F(m.findtext('attributes/divisions'))
        durations.append(sum((F(n.findtext('duration'))/division for n in m.findall('note')),F(0)))
    t=tree.find('.//time');capacity=F(int(t.findtext('beats'))*4,int(t.findtext('beat-type')))
    if any(q!=capacity for q in durations): raise ValueError('Incomplete measure after import')
    fractional=[n for n in tree.findall('.//note') if F(n.findtext('pitch/alter','0')).denominator!=1]
    for n in fractional:
        a=F(n.findtext('pitch/alter'));expected_sign='slash-flat' if a==F(-11,25) else 'quarter-sharp'
        if n.findtext('accidental')!=expected_sign:raise ValueError('Microtonal glyph label mismatch')
    target_tokens(ref)
    return dict(status='numerical_checks_passed_visual_review_pending',image_sha256=sha(directory/'image.png'),
                reference_sha256=sha(ref),input_sha256=sha(directory/'authored_input.musicxml'),
                pitched_events=len(actual),fractional_events=len(fractional),measure_durations=durations,
                renderer='MuseScore 4.7.7',dpi=150,import_events_unchanged=True,staff_count=1,
                image_crop='complete ink bounding box plus six pixels; no staff-relative clipping',
                scan_transcription_status='unverified; synthetic score is the label definition')


def contact(output, records):
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',11)
    for start in range(0,len(records),4):
        subset=records[start:start+4];canvas=Image.new('RGB',(1100,1000),'#eeeeee');draw=ImageDraw.Draw(canvas)
        for i,r in enumerate(subset):
            directory=output/'examples'/r['id']
            im=Image.open(directory/'image.png').convert('RGB');im.thumbnail((1080,175))
            draw.text((10,i*250+4),r['id']+' | '+str(r['checks']['fractional_events'])+' fractional events',fill='black',font=font)
            labels=' '.join(f'{s}{o}[{float(a):g}]:{q}' for s,o,a,q in reference_events(directory/'reference.musicxml'))
            for k,line in enumerate(textwrap.wrap(labels,155)):
                draw.text((10,i*250+20+k*13),line,fill='black',font=font)
            canvas.paste(im,(10,i*250+65))
        canvas.save(output/f'review_{start//4+1:02d}.png')


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--musescore',type=Path,required=True)
    p.add_argument('--render-existing-drafts',action='store_true')
    p.add_argument('--staff-start',type=int,default=0);p.add_argument('--staff-count',type=int,default=2)
    p.add_argument('--variant-start',type=int,default=0);p.add_argument('--variants',type=int,default=4)
    a=p.parse_args()
    if (a.output/'manifest.json').exists():
        if not a.render_existing_drafts:raise FileExistsError('Dataset already built')
        old=json.loads((a.output/'manifest.json').read_text())
        if old['records']:raise ValueError('Refusing to overwrite successfully checked pairs')
        (a.output/'manifest.json').rename(a.output/'failed_build_manifest.json')
    a.output.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4);torch.manual_seed(23)
    if a.render_existing_drafts:
        drafts=[]
        for path in sorted((a.output/'drafts').glob('*/draft_events.json')):
            record=json.loads((path.parent/'provenance.json').read_text())
            events=[(s,int(o),F(al),F(q)) for s,o,al,q in json.loads(path.read_text())]
            drafts.append((record,[e for e in events if e[3]>0 and 3<=e[1]<=6]))
        records=[r for r,_ in drafts];failures=[]
    else:
        records=raw_crops(a.output,a.staff_start,a.staff_count);drafts,failures=recognize(records,a.checkpoint)
    built=[]
    for source,events in drafts:
        for variant in range(a.variant_start,a.variant_start+a.variants):
            ident=f'{source["id"]}_v{variant}';d=a.output/'examples'/ident;d.mkdir(parents=True,exist_ok=a.render_existing_drafts)
            try:
                expected=authored_xml(source,events,variant,d);checks=render_and_check(d,a.musescore,expected)
                record=dict(id=ident,source_group=source['source_group'],source_page=source['source_page'],
                            split='train',kind='synthetic_microtonal_from_scan_model_draft',checks=checks,
                            visual_review='pending',accepted=False)
                save_json(d/'record.json',record);built.append(record);print(ident,'checked',checks['fractional_events'],flush=True)
            except Exception as exc:
                failures.append(dict(id=ident,error=str(exc)));print(ident,'QUARANTINED',str(exc),flush=True)
    contact(a.output,built)
    save_json(a.output/'manifest.json',dict(records=built,failures=failures,raw_staff_drafts=len(records),
             usable_drafts=len(drafts),all_related_variants='train only',visual_review_required=True,
             source_piece_identity='unresolved legacy page groups; no piece-disjoint benchmark claim'))


if __name__=='__main__':main()
