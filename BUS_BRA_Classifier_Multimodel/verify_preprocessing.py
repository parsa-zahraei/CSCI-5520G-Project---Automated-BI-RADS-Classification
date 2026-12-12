"""CPU preprocessing audit and visual panels. Never launches classifier training."""
import argparse
import json
from pathlib import Path
import random
import traceback
from PIL import Image,ImageDraw
from dataset import validate,digest,PROFILE
from common import atomic_json,code_hash,class_weights,metrics,better,ARCHITECTURES


def panel(path,title,stages):
    thumb=144;cols=6;rows=(len(stages)+cols-1)//cols
    canvas=Image.new('RGB',(cols*thumb,rows*(thumb+28)+30),'white');draw=ImageDraw.Draw(canvas)
    draw.text((4,5),title,fill='black')
    for i,(label,array) in enumerate(stages):
        import numpy as np
        a=np.asarray(array)
        if a.dtype==bool:a=a.astype('uint8')*255
        a=np.clip(a,0,255).astype('uint8')
        im=Image.fromarray(a).convert('RGB');im.thumbnail((thumb,thumb))
        x=(i%cols)*thumb;y=30+(i//cols)*(thumb+28)
        canvas.paste(im,(x,y));draw.text((x+2,y+thumb+2),label,fill='black')
    canvas.save(path)


def check_arrays(gray,mask,mode):
    import numpy as np
    from transforms import compose,normalize,MEAN,STD
    assert gray.shape==(224,224) and gray.dtype==np.uint8
    rgb=compose(gray,mask,mode)
    assert rgb.shape==(3,224,224) and np.isfinite(rgb).all()
    if mode=='roi':
        assert mask.shape==gray.shape and mask.dtype==bool
        assert set(np.unique(rgb[2])).issubset({0,255})
        np.testing.assert_array_equal(rgb[1],rgb[0]*mask)
    else:
        np.testing.assert_array_equal(rgb[0],rgb[1]);np.testing.assert_array_equal(rgb[1],rgb[2])
    x=normalize(gray,mask,mode)
    assert x.dtype==np.float32 and np.isfinite(x).all()
    assert np.all(x>=-MEAN/STD-1e-6) and np.all(x<=(1-MEAN)/STD+1e-6)
    return rgb


def synthetic_checks(output,augmentation):
    import numpy as np
    from transforms import preprocess,stretch,matlab_round,bicubic,augment
    np.testing.assert_array_equal(matlab_round(np.array([-2.5,-.5,.5,2.5])),[-3,-1,1,3])
    np.testing.assert_allclose(bicubic(np.full((9,14),123)),123,atol=1e-10)
    image=np.tile(np.arange(40,dtype=np.uint8),(30,1))
    ip=output/'synthetic.png';mp=output/'synthetic_mask.png';Image.fromarray(image).save(ip)
    for name,mask in [('empty',np.zeros((30,40),bool)),('full',np.ones((30,40),bool)),
                      ('single',np.eye(30,40,dtype=bool)),('border',np.pad(np.ones((5,5),bool),((0,25),(0,35))))]:
        Image.fromarray(mask).save(mp)
        gray,bm,meta=preprocess(ip,mp,'roi',intermediates=True);check_arrays(gray,bm,'roi')
        assert meta['empty_mask_fallback']==(name=='empty')
        if name=='empty':
            try:preprocess(ip,mp,'roi',empty_policy='error')
            except ValueError:pass
            else:raise AssertionError('Fail-fast empty mask did not fail')
        stages=meta['stages'];x0,y0,x1,y1=meta['crop_xyxy']
        if mask.any():
            yy,xx=np.nonzero(mask)
            assert x0==max(int(xx.min())-10,0) and x1==min(int(xx.max())+11,40)
            assert y0==max(int(yy.min())-10,0) and y1==min(int(yy.max())+11,30)
        if augmentation:
            g1,m1,params=augment(gray,bm,random.Random(123));g2,m2,p2=augment(gray,bm,random.Random(123))
            np.testing.assert_array_equal(g1,g2);np.testing.assert_array_equal(m1,m2);assert params==p2
            check_arrays(g1,m1,'roi')
    _,flat=stretch(np.full((8,8),25,dtype=np.uint8));assert flat['flat_contrast_fallback']
    # Histogram fixture includes the deliberate one-based threshold shift.
    source=np.arange(100,dtype=np.uint8).reshape(10,10)
    _,info=stretch(source);assert info['d']==5 and info['c']==95
    matrix=[[2,0,0,0],[0,2,0,0],[0,0,2,0],[0,0,0,2]]
    assert metrics(matrix)['macro_f1']==1 and metrics([[0]*4 for _ in range(4)])['macro_f1']==0
    assert better(.5,.2,.5,.3) and not better(.49,.1,.5,.3)


def model_check(device,architecture='resnet18'):
    import torch
    from common import model_for,seed_all
    seed_all(123);model=model_for(torch.device(device),False,architecture)
    model.train();x=torch.randn(2,3,224,224,device=device);y=torch.tensor([0,3],device=device)
    logits=model(x);assert logits.shape==(2,4)
    loss=torch.nn.functional.cross_entropy(logits,y);loss.backward()
    assert torch.isfinite(model.fc.weight.grad).all()
    gradients=[p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in gradients)
    model.eval()
    with torch.inference_mode():assert torch.isfinite(model(x)).all()
    # Verify serialization restores model/optimizer and all reproducibility state.
    import tempfile
    from common import rng_state,restore_rng
    optimizer=torch.optim.SGD(model.parameters(),lr=.001,momentum=.9)
    optimizer.step()
    generator=torch.Generator().manual_seed(123)
    state={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'rng':rng_state(generator)}
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'roundtrip.pt';torch.save(state,path)
        expected=torch.load(path,map_location='cpu',weights_only=True)
        with torch.no_grad():model.fc.weight.add_(1)
        model.load_state_dict(expected['model']);optimizer.load_state_dict(expected['optimizer'])
        restore_rng(expected['rng'],generator)
        for key,tensor in model.state_dict().items():
            torch.testing.assert_close(tensor.cpu(),expected['model'][key],rtol=0,atol=0)
        torch.testing.assert_close(generator.get_state(),expected['rng']['loader'],rtol=0,atol=0)
        actual_optimizer=optimizer.state_dict()
        assert actual_optimizer['param_groups']==expected['optimizer']['param_groups']
        for key,values in expected['optimizer']['state'].items():
            for field,tensor in values.items():
                torch.testing.assert_close(actual_optimizer['state'][key][field].cpu(),tensor,rtol=0,atol=0)
    return {'architecture':architecture,'device':device,'loss':float(loss.detach()),'forward_backward_passed':True,'checkpoint_roundtrip_passed':True}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--check-augmentation',action='store_true');p.add_argument('--check-model',action='store_true')
    p.add_argument('--architecture',choices=ARCHITECTURES,default='resnet18')
    p.add_argument('--device',default='cpu');p.add_argument('--fixture-dir',type=Path)
    a=p.parse_args()
    if a.output_dir.exists() and any(a.output_dir.iterdir()):raise ValueError('Use a new empty verification output directory')
    a.output_dir.mkdir(parents=True,exist_ok=True)
    report={'schema':1,'profile':PROFILE,'source_sha256':code_hash(),
            'manifest_sha256':digest(a.data_root/'manifest.csv'),'integrity_passed':False,
            'augmentation_passed':False,'matlab_parity_status':'unverified_approved_approximation',
            'scope':'all frozen images, both input modes; approval accepts documented numerical approximation'}
    try:
        splits=validate(a.data_root,True);report['dataset_checks_passed']=True
        report['train_counts'],report['weights']=class_weights(splits['train'])
        import numpy as np
        from transforms import preprocess,compose,augment
        synthetic_checks(a.output_dir,a.check_augmentation)
        selected=set()
        for label in ('2','3','4','5'):
            selected.add(next(r['ID'] for r in splits['train'] if r['BIRADS']==label))
        selected.update(['bus_0001-r','bus_0002-r','bus_0032-l','bus_0032-r','bus_0042-r','bus_0029-s','bus_0856-l','bus_0856-r'])
        cases=[];fixture_results=[]
        for row in sum(splits.values(),[]):
            image=a.data_root/row['images'];mask=a.data_root/row['masks']
            baseline,_,_=preprocess(image,mode='image');check_arrays(baseline,None,'image')
            gray,bm,meta=preprocess(image,mask,'roi',intermediates=True);rgb=check_arrays(gray,bm,'roi')
            stages=meta.pop('stages');x0,y0,x1,y1=meta['crop_xyxy']
            # The crop is shared exactly; source annotations remain aligned.
            np.testing.assert_array_equal(stages['cropped'],stages['original'][y0:y1,x0:x1])
            np.testing.assert_array_equal(stages['cropped_mask'],stages['original_mask'][y0:y1,x0:x1])
            again,m2,_=preprocess(image,mask,'roi')
            np.testing.assert_array_equal(gray,again);np.testing.assert_array_equal(bm,m2)
            if row['ID'] in selected:
                overlay=np.repeat(stages['original'][:,:,None],3,axis=2)
                fg=stages['original_mask'];overlay[fg]=(.5*overlay[fg]+.5*np.array([255,0,0])).astype('uint8')
                annotated=Image.fromarray(overlay);draw=ImageDraw.Draw(annotated);draw.rectangle((x0,y0,x1-1,y1-1),outline='yellow',width=2)
                views=[('Original',stages['original']),('GT mask',stages['original_mask']),('Box and overlay',np.asarray(annotated)),
                    ('Cropped',stages['cropped']),('Cropped mask',stages['cropped_mask']),('Contrast',stages['contrast']),
                    ('Padded',stages['padded']),('Padded mask',stages['padded_mask']),('Resized',gray),('Resized mask',bm),
                    ('R',rgb[0]),('G',rgb[1]),('B',rgb[2]),('Composite',rgb.transpose(1,2,0)),('Full-image baseline',baseline)]
                panel(a.output_dir/f"{row['ID']}.png",f"{row['ID']} split={row['split']} label={row['BIRADS']}",views)
                np.savez_compressed(a.output_dir/f"{row['ID']}.npz",**stages,composite=rgb.transpose(1,2,0))
                if a.check_augmentation:
                    g,m,params=augment(gray,bm,random.Random(123));aug=check_arrays(g,m,'roi')
                    panel(a.output_dir/f"{row['ID']}_augmentation.png",str(params),
                        [('R',aug[0]),('G',aug[1]),('B',aug[2]),('RGB',aug.transpose(1,2,0))])
                if a.fixture_dir:
                    reference=a.fixture_dir/f"{row['ID']}.npz"
                    if reference.is_file():
                        truth=np.load(reference);diffs={}
                        for key,expected in truth.items():
                            actual=rgb.transpose(1,2,0) if key=='composite' else stages[key]
                            if actual.shape!=expected.shape:raise AssertionError('Fixture shape mismatch: '+key)
                            difference=np.abs(actual.astype(float)-expected.astype(float))
                            diffs[key]={'maximum_absolute_error':float(difference.max()),
                                'mean_absolute_error':float(difference.mean()),'different_fraction':float(np.mean(difference!=0))}
                        fixture_results.append({'ID':row['ID'],'stages':diffs})
            cases.append({'ID':row['ID'],'split':row['split'],**meta})
            if len(cases)%100==0:print(f'Verified {len(cases)}/1875 pairs in both modes',flush=True)
        report.update({'integrity_passed':True,'augmentation_passed':a.check_augmentation,
                       'audited_images':len(cases),'cases':cases,'fixture_comparisons':fixture_results})
        if a.fixture_dir:
            # Expose measurements without overstating partial fixtures as full parity.
            report['matlab_parity_status']='partial_fixture_comparison_requires_review'
        if a.check_model:report['model_smoke']=model_check(a.device,a.architecture)
    except Exception as error:
        report['integrity_passed']=False;report['error']=str(error);report['traceback']=traceback.format_exc()
        atomic_json(a.output_dir/'verification.json',report)
        print(report['traceback']);raise
    atomic_json(a.output_dir/'verification.json',report)
    print('Report:',a.output_dir/'verification.json')
    print('Integrity:',report['integrity_passed'],'augmentation:',report['augmentation_passed'],
          'MATLAB parity:',report['matlab_parity_status'])


if __name__=='__main__':main()
