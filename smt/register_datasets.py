"""Record local dataset lineage without counting repeated legacy pairs as new."""
import hashlib
import json
from pathlib import Path
from train_arabic import save_json


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    base=Path(__file__).parent;root=(base/'datasets').resolve();entries=[]
    for name,parent,new,active in [('arabic_expansion_v1','legacy_44',32,False),('arabic_expansion_v2_new','legacy_44',32,False),('arabic_expansion_v2','arabic_expansion_v1 + arabic_expansion_v2_new',32,True)]:
        d=root/name;manifest=d/'paired_dataset/manifest.json';m=json.loads(manifest.read_text())
        entry=dict(id=name,path=str(d),parent=parent,new_pairs_in_cohort_or_revision=new,active_training_dataset=active,
                   counts=m['counts'],manifest_sha256=sha(manifest),synthetic_pairs=sum(r['kind']!='legacy_unchanged' for r in m['records']),
                   review='all synthetic images visually reviewed by AI; not independently human-certified',
                   provenance='cohorts/*/drafts and cohorts/*/examples' if active else 'drafts and examples')
        archive=d.with_suffix('.zip')
        if archive.exists():entry['archive']=dict(path=str(archive),bytes=archive.stat().st_size,sha256=sha(archive))
        entries.append(entry)
    v3=(root/'arabic_expansion_v3/paired_dataset/manifest.json').exists()
    if v3:
        for e in entries:e['active_training_dataset']=False
        for name,parent,new,is_train in [('arabic_expansion_v3','arabic_expansion_v2 + arabic_scan_expansion_v3/train',64,True),('arabic_scan_holdout_v1','arabic_scan_expansion_v3/test',16,False)]:
            d=root/name;manifest=d/'paired_dataset/manifest.json';m=json.loads(manifest.read_text())
            entries.append(dict(id=name,path=str(d),parent=parent,new_pairs_in_cohort_or_revision=new,active_training_dataset=is_train,
                counts=m['counts'],manifest_sha256=sha(manifest),synthetic_pairs=sum(r['kind']!='legacy_unchanged' for r in m['records']),
                role='CRNN training expansion' if is_train else 'reserved source-disjoint synthetic test; never training or validation',
                review='all synthetic scores AI-visually reviewed, not independently human-certified',provenance=str(root/'arabic_scan_expansion_v3')))
    views=[]
    for name in ('crnn_native_preprocessing_v1','crnn_v3_preprocessing','crnn_holdout_v1_preprocessing'):
        p=root/name/'manifest.json'
        if p.exists():
            view=json.loads(p.read_text())
            source={'crnn_native_preprocessing_v1':'arabic_expansion_v2/paired_dataset','crnn_v3_preprocessing':'arabic_expansion_v3/paired_dataset','crnn_holdout_v1_preprocessing':'arabic_scan_holdout_v1/paired_dataset'}[name]
            views.append(dict(id=name,path=str(p.parent),manifest_sha256=sha(p),source=source,
                labelled_image_views=sum(r['split'] in ('train','validation','test') for r in view['records']),
                upstream_sanity_images=sum(r['split']=='upstream_sanity' for r in view['records']),
                counting_note='preprocessed views of the same images; zero new labelled pairs'))
    for name,kind in [('zeus_native_preprocessing_v1','Zeus official resized image views'),('zeus_lmx_v1','Zeus exact decomposed LMX target views'),('zeus_visual_lmx_v1','Zeus visual LMX training target view; training-only quarantine')]:
        p=root/name/'manifest.json'
        if p.exists():
            view=json.loads(p.read_text())
            views.append(dict(id=name,path=str(p.parent),manifest_sha256=sha(p),
                source=['arabic_expansion_v3/paired_dataset','arabic_scan_holdout_v1/paired_dataset'],
                records=len(view['records']),kind=kind,counting_note='derived representation; zero new labelled image pairs'))
    save_json(root/'dataset_registry.json',dict(schema='local-arabic-dataset-registry-v1',date='2026-11-17',publication='local only; GitHub upload cancelled by user',
        active_dataset='arabic_expansion_v3/paired_dataset' if v3 else 'arabic_expansion_v2/paired_dataset',unique_synthetic_pairs=144 if v3 else 64,
        unique_synthetic_training_pairs=128 if v3 else 64,unique_synthetic_reserved_test_pairs=16 if v3 else 0,
        counting_note='v3 contains the SAME original 44 and old 64 synthetic pairs plus 64 new training pairs; 16 new source-test pairs are separate. Do not count release copies or preprocessing views as new pairs.' if v3 else 'v2 is the union of 32 v1 and 32 v2_new exercises plus the SAME original 44 pairs; do not add the three dataset sizes.',
        source_pages=['006_right','008_left','011_left','014_left'],raw_staffs='v1: staff01-02; v2_new: staff03-04 on each page',
        additional_training_sources=['036_right','038_right','041_left','043_left','053_left','054_left','056_right','068_left'] if v3 else [],
        reserved_new_test_sources=['059_left','062_right'] if v3 else [],
        split_policy='all relatives inherit their source split: training variants remain training; reserved test variants remain separate; original 8 validation/10 test files unchanged',
        piece_identity='unresolved; not a certified piece-disjoint benchmark',entries=entries,derived_views=views,
        quality_followup='zeus/runs/visual_semantic_disagreements.json: 21 cases disagree under glyph-based fractional accidental carry. References unchanged; exact semantic roundtrip is not proof of visually unambiguous notation.',
        release_packages=[json.loads(p.read_text()) for p in sorted(root.glob('*.package.json'))]))
    # V4 is a new ready corpus. Historical trained-model datasets and cohort counts
    # stay explicit; do not sum derived views or source-related revisions as sources.
    release=root/'arabic_book_v4/release_verification.json'
    if release.exists():
        verified=json.loads(release.read_text());assert verified['passed']
        ready=root/'arabic_book_v4/paired_dataset/manifest.json';m=json.loads(ready.read_text());assert verified['manifest_sha256']==sha(ready)
        registry_path=root/'dataset_registry.json';registry=json.loads(registry_path.read_text())
        registry['historical_active_dataset']=registry['active_dataset']
        for key in ['unique_synthetic_pairs','unique_synthetic_training_pairs','unique_synthetic_reserved_test_pairs']:
            registry['historical_'+key]=registry.pop(key)
        for e in registry['entries']:e['active_training_dataset']=False
        registry['entries'].append(dict(id='arabic_book_v4',path=str(ready.parent),active_training_dataset=True,role='Ready for future training; no model has been trained on this release',counts=m['counts'],statistics=m['statistics'],manifest_sha256=sha(ready),validated_candidate_pairs=8804,ready_pairs=5326,source_family_quarantined_pairs=3478,raw_files=92,staff_crops=1869,new_scan_derived_authored_candidates=8612,prior_example_revisions=192,prior_example_source_parents=188,review='Every accepted pair machine-checked; 208 stratified pairs AI-visually inspected across all 173 music-bearing regions. Not independently human-certified.',source_scope='Teacher-assisted authored synthetic exercises, not certified original-book transcriptions',split_audit='arabic_book_v4/strict_leakage_audit.json',near_overlap_audit='arabic_book_v4/near_overlap_audit.json'))
        registry.update(date='2026-11-20',active_dataset='arabic_book_v4/paired_dataset',last_trained_dataset='arabic_expansion_v3/paired_dataset',counting_note='V4 has 8804 validated pairs, of which 5326 are ready and 3478 are quarantined by source family/guard bands. 8612 are new source-derived authored pairs and 192 are regenerated revisions of 188 older examples. Variants, windows, revisions, caches and releases are not independent source pieces. Historical counts are retained separately.')
        save_json(registry_path,registry)
    print(root/'dataset_registry.json')


if __name__=='__main__':main()
