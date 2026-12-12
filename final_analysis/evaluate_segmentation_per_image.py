"""Read-only model evaluation using the existing EMGANet loader and decision rule."""
import argparse,json,math,sys
from pathlib import Path

METRICS=('pixel_accuracy','lesion_precision','lesion_recall','lesion_dice','lesion_iou')
def scores(c):
    tp,tn,fp,fn=(c[k] for k in ('tp','tn','fp','fn'))
    return dict(pixel_accuracy=(tp+tn)/(tp+tn+fp+fn) if tp+tn+fp+fn else None,
        lesion_precision=tp/(tp+fp) if tp+fp else None,
        lesion_recall=tp/(tp+fn) if tp+fn else None,
        lesion_dice=2*tp/max(2*tp+fp+fn,1),lesion_iou=tp/max(tp+fp+fn,1))
def summary(rows):
    total={k:sum(r[k] for r in rows) for k in ('tp','tn','fp','fn')}
    pooled=scores(total);bg=total['tn']/max(total['tn']+total['fp']+total['fn'],1)
    out={'image_count':len(rows),**total,**{'pooled_'+k:v for k,v in pooled.items()},
         'pooled_background_iou':bg,'pooled_class_miou':(pooled['lesion_iou']+bg)/2}
    for k in METRICS:
        v=[r[k] for r in rows if r[k] is not None]
        out['mean_image_'+k]=sum(v)/len(v) if v else None
        out['mean_image_'+k+'_count']=len(v)
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--seg-code',type=Path,required=True)
    p.add_argument('--export',type=Path,required=True);p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--classification-json',type=Path,required=True)
    p.add_argument('--tolerance',type=float,default=1e-6)
    custom,remaining=p.parse_known_args()
    if not math.isfinite(custom.tolerance) or custom.tolerance<0:raise ValueError('Invalid tolerance')
    sys.path.insert(0,str(custom.seg_code/'med_seg'))
    import busbra_experiment as e
    args=e.build_parser().parse_args(['evaluate',*remaining]);e.validate_arguments(e.build_parser(),args)
    if args.split!='test':raise ValueError('This export is restricted to the frozen test split')
    splits=e.load_splits(args.data_root,verify_hashes=True);e.check_selection(args,splits)
    rows=splits['test'];assert len(rows)==277 and len({r['ID'] for r in rows})==277
    classifier=json.loads(custom.classification_json.read_text())
    expected={r['ID']:str(r['Case']) for r in classifier['images']}
    assert expected=={r['ID']:str(r['Case']) for r in rows},'Classifier IDs/cases do not match'
    reference=json.loads(custom.reference.read_text())
    model,device,path,epoch=e.load_inference_model(args)
    assert epoch==102,'Expected training-selected epoch102; do not select using test scores'
    sha=e.sha256(path)
    assert reference['checkpoint_sha256']==sha,'Reference belongs to another checkpoint'
    assert reference['geometry']=='256x256'
    torch=e.torch;model.eval();records=[];offset=0
    with torch.inference_mode():
        for images,masks in e.loader_for(rows,args.data_root,args.val_batch_size):
            e.check_batch(images,masks)
            logits=model(images.float().to(device));assert tuple(logits.shape[1:])==(2,256,256)
            assert torch.isfinite(logits).all()
            actual=masks.long().to(device)==1;predicted=logits.argmax(1)==1
            counts=torch.stack([(actual&predicted).sum((1,2)),(~actual&~predicted).sum((1,2)),
                                (~actual&predicted).sum((1,2)),(actual&~predicted).sum((1,2))],1).cpu().tolist()
            for values in counts:
                row=rows[offset];offset+=1;c=dict(zip(('tp','tn','fp','fn'),map(int,values)))
                assert sum(c.values())==256*256
                records.append({'image_id':row['ID'],'case_id':str(row['Case']),**c,**scores(c)})
            print(f'Evaluated {offset}/277',flush=True)
    assert offset==277
    result=summary(records)
    mapping={'pooled_lesion_dice':'dice','pooled_lesion_iou':'iou','pooled_class_miou':'miou',
             'mean_image_lesion_dice':'mean_image_dice','mean_image_lesion_iou':'mean_image_iou'}
    checks={}
    assert reference['scores']['images']==277
    for key,old in mapping.items():
        v=reference['scores'][old];delta=abs(result[key]-v)
        checks[key]={'reference':v,'actual':result[key],'absolute_difference':delta,'tolerance':custom.tolerance,
                     'passed':math.isclose(result[key],v,rel_tol=0,abs_tol=custom.tolerance)}
    report={'metadata':{'checkpoint':path.name,'checkpoint_sha256':sha,'epoch':epoch,'split':'test',
        'evaluation_resolution':{'width':256,'height':256},'positive_class':'lesion (1)',
        'mask_threshold':{'rule':'argmax over background/lesion logits; ties select background',
                          'equivalent_foreground_probability':'strictly greater than 0.5'},
        'preprocessing':'existing busbra_experiment.loader_for test_transforms; prepared256x256 inputs',
        'zero_denominator_conventions':{'lesion_dice':'existing numerator/max(denominator,1): zero if empty/empty',
            'lesion_iou':'existing numerator/max(denominator,1): zero if empty/empty',
            'pooled_background_iou':'existing tn/max(tn+fp+fn,1)',
            'new_metrics':'null if denominator zero; exclude nulls from corresponding arithmetic means'},
        'score_units':'fractions [0,1]','reference_file':str(custom.reference)},
        'summary':result,'verification':checks,
        'verification_passed':all(c['passed'] for c in checks.values()),'images':records}
    if custom.export.exists():raise FileExistsError('Choose a new export path')
    e.atomic_json(custom.export,report);print(json.dumps(result,indent=2))
    print(json.dumps(checks,indent=2))
    if not report['verification_passed']:
        raise RuntimeError('Reference tolerance exceeded; diagnostic export preserved at '+str(custom.export))
if __name__=='__main__':main()
