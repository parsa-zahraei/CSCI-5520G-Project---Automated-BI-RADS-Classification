"""Shared classification, verification gates, and verified Drive recovery.

Drive transport adapted from EMGANet_BUS_BRA's verified-publication workflow.
No automatic remote deletion; immutable index journals survive mount-cache loss.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import tempfile
import time
from dataset import CLASS_MAP, PROFILE, digest, validate

ROOT=Path(__file__).resolve().parent


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    os.replace(tmp,path)


def code_hash():
    h=hashlib.sha256()
    for p in sorted(ROOT.glob('*.py')):
        h.update(p.name.encode());h.update(p.read_bytes())
    return h.hexdigest()


def class_weights(rows):
    counts=Counter(r['BIRADS'] for r in rows)
    if set(counts)!=set(CLASS_MAP):raise ValueError('Training requires all four categories')
    inverse=[1/counts[k] for k in CLASS_MAP];mean=sum(inverse)/4
    return [counts[k] for k in CLASS_MAP],[x/mean for x in inverse]


def metrics(matrix):
    n=sum(map(sum,matrix));per=[]
    for k,label in enumerate(CLASS_MAP):
        tp=matrix[k][k];support=sum(matrix[k]);pred=sum(row[k] for row in matrix)
        precision=tp/pred if pred else 0.;recall=tp/support if support else 0.
        f1=2*precision*recall/(precision+recall) if precision+recall else 0.
        per.append({'BIRADS':int(label),'precision':precision,'recall':recall,'f1':f1,'support':support})
    return {'accuracy':sum(matrix[k][k] for k in range(4))/n if n else 0.,
            'macro_f1':sum(x['f1'] for x in per)/4,'per_class':per,
            'confusion_matrix':matrix,'class_order':[2,3,4,5],'images':n}


def better(score,loss,best_score,best_loss):
    return score>best_score+1e-12 or (abs(score-best_score)<=1e-12 and loss<best_loss)


def drive_service():
    import google.auth
    import google_auth_httplib2
    import httplib2
    from googleapiclient.discovery import build
    creds,_=google.auth.default()
    # Configure the underlying transport timeout, not a per-request timeout.
    transport=httplib2.Http(timeout=120)
    # Drive 308 means Resume Incomplete. Pass it to googleapiclient, not httplib2's redirect handler.
    transport.redirect_codes=transport.redirect_codes-{308}
    http=google_auth_httplib2.AuthorizedHttp(creds,http=transport)
    return build('drive','v3',http=http,cache_discovery=False)


def remote_metadata(api,file_id):
    return api.files().get(fileId=file_id,supportsAllDrives=True,
        fields='id,name,size,sha256Checksum,trashed,parents,appProperties').execute()


def check_receipt(meta,size,sha):
    if meta.get('trashed') or int(meta.get('size',-1))!=size or meta.get('sha256Checksum')!=sha:
        raise IOError('Drive did not confirm expected size/SHA256. Prior checkpoint retained.')


def upload(path,folder,run_id,kind):
    from googleapiclient.http import MediaFileUpload
    api=drive_service()
    dest=api.files().get(fileId=folder,fields='id,mimeType,trashed',supportsAllDrives=True).execute()
    if dest.get('trashed') or dest['mimeType']!='application/vnd.google-apps.folder':
        raise ValueError('Invalid Drive object folder')
    quota=api.about().get(fields='storageQuota').execute()['storageQuota']
    if 'limit' in quota and int(quota['limit'])-int(quota['usage'])<Path(path).stat().st_size+1024**3:
        raise RuntimeError('Drive quota too low for upload plus 1 GiB reserve. No files deleted.')
    request=api.files().create(body={'name':Path(path).name,'parents':[folder],
        'appProperties':{'classifier_run':run_id,'kind':kind}},
        media_body=MediaFileUpload(str(path),resumable=True,chunksize=8*1024*1024),
        supportsAllDrives=True,fields='id')
    response=None;last=0
    while response is None:
        progress,response=request.next_chunk(num_retries=3)
        now=time.monotonic()
        if progress and now-last>10:
            print(f'Uploading {Path(path).name}: {100*progress.progress():.0f}%',flush=True);last=now
    meta=remote_metadata(api,response['id'])
    check_receipt(meta,Path(path).stat().st_size,digest(path))
    return meta


def download(receipt,path):
    from googleapiclient.http import MediaIoBaseDownload
    api=drive_service();remote=remote_metadata(api,receipt['id'])
    check_receipt(remote,int(receipt['size']),receipt['sha256Checksum'])
    path=Path(path)
    if path.is_file() and digest(path)==receipt['sha256Checksum']:return path
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.download')
    with tmp.open('wb') as output:
        request=MediaIoBaseDownload(output,api.files().get_media(fileId=receipt['id'],supportsAllDrives=True),chunksize=8*1024*1024)
        done=False;last=0
        while not done:
            progress,done=request.next_chunk(num_retries=3)
            now=time.monotonic()
            if progress and now-last>10:
                print(f'Downloading {path.name}: {100*progress.progress():.0f}%',flush=True);last=now
    if digest(tmp)!=receipt['sha256Checksum']:raise IOError('Downloaded checkpoint/journal checksum mismatch')
    os.replace(tmp,path);return path


def ensure_run(path,folder=None):
    path=Path(path).expanduser().resolve()
    if path.is_relative_to('/content/drive'):
        if not os.path.ismount('/content/drive'):raise RuntimeError('Mount Drive first')
        if not folder:raise ValueError('Mounted Drive runs require --drive-folder-id')
    path.mkdir(parents=True,exist_ok=True)
    return path


def save_checkpoint(local,run,index,epoch,mode,f1,is_best,folder):
    token=str(time.time_ns())
    name=f"{index['architecture']}_busbra_{mode}_epoch_{epoch:04d}_valmacrof1_{f1:.6f}_{token}.pt"
    run_id=index['run_id']
    with tempfile.TemporaryDirectory(prefix='classifier_publish_') as tmp:
        named=Path(tmp)/name;os.link(local,named)
        record={'file':name,'epoch':epoch,'macro_f1':f1,'sha256':digest(local),
                'bytes':Path(local).stat().st_size}
        if folder:
            record['drive_receipt']=upload(named,folder,run_id,'checkpoint')
        else:
            target=run/'checkpoints'/name;target.parent.mkdir(exist_ok=True)
            shutil.copyfile(named,target)
            if digest(target)!=record['sha256']:raise IOError('Local publication mismatch')
        new=json.loads(json.dumps(index));new['saved'].append(record);new['latest']=name
        if is_best:new['best']=name
        # Publish an immutable index only after the checkpoint is remotely confirmed.
        if folder:
            journal=Path(tmp)/f'index_epoch_{epoch:04d}_{token}.json'
            atomic_json(journal,new)
            receipt=upload(journal,folder,run_id,'journal')
            atomic_json(run/'last_index_receipt.json',receipt)
        atomic_json(run/'checkpoint_index.json',new)
    print('Confirmed checkpoint:',name,flush=True)
    return new


def save_or_preserve(local,run,index,epoch,mode,f1,is_best,folder):
    """Preserve the completed epoch on runtime disk if remote publication fails."""
    try:
        return save_checkpoint(local,run,index,epoch,mode,f1,is_best,folder)
    except Exception as error:
        pending=Path(tempfile.gettempdir())/'busbra_classifier_pending'
        pending.mkdir(parents=True,exist_ok=True)
        target=pending/f"{index['run_id']}_{mode}_epoch_{epoch:04d}_{time.time_ns()}.pt"
        shutil.copyfile(local,target)
        sha=digest(target)
        if sha!=digest(local):raise IOError('Emergency checkpoint copy checksum differs') from error
        atomic_json(target.with_suffix('.json'),{'checkpoint_sha256':sha,'run_dir':str(Path(run).resolve()),
            'index_before_save':index,'epoch':epoch,'mode':mode,'macro_f1':f1,'is_best':is_best,
            'drive_folder_id':folder,'error':str(error)})
        print(f'UPLOAD FAILED. Completed epoch retained LOCALLY at {target}',flush=True)
        print('Do not reset the runtime. After resolving transport, use --retry-pending with that path. '
              'This local file is NOT a confirmed Drive backup.',flush=True)
        raise


def retry_pending(path,run,config,folder):
    import torch
    path=Path(path)
    metadata=json.loads(path.with_suffix('.json').read_text())
    if (metadata['run_dir']!=str(Path(run).resolve()) or metadata['drive_folder_id']!=folder
        or digest(path)!=metadata['checkpoint_sha256']):
        raise ValueError('Pending checkpoint path, run, folder or checksum differs')
    value=torch.load(path,map_location='cpu',weights_only=True)
    if value.get('format_version')!=1 or value['config']!=config or value['epoch']!=metadata['epoch']:
        raise ValueError('Pending checkpoint code/scientific identity or epoch differs')
    index=metadata['index_before_save']
    if (Path(run)/'checkpoint_index.json').exists() and load_index(run)!=index:
        raise ValueError('Index advanced or differs; inspect confirmed journals before retrying old pending state')
    save_or_preserve(path,run,index,metadata['epoch'],metadata['mode'],metadata['macro_f1'],metadata['is_best'],folder)
    atomic_json(Path(run)/'history.json',value['history'])
    print('Pending epoch confirmed. Local copy retained. Use train --resume to continue.',flush=True)


def upload_probe(folder):
    """Exercise more than one 8-MiB chunk before spending a training epoch."""
    with tempfile.TemporaryDirectory(prefix='classifier_probe_') as tmp:
        path=Path(tmp)/f'classifier_upload_probe_{time.time_ns()}.bin'
        path.write_bytes(os.urandom(9*1024*1024))
        receipt=upload(path,folder,'upload_probe','probe')
        print('MULTI-CHUNK UPLOAD VERIFIED:',json.dumps(receipt),flush=True)
        print('The 9 MiB probe remains in the object folder; remove manually if desired.',flush=True)


def load_index(run):
    return json.loads((Path(run)/'checkpoint_index.json').read_text())


def checkpoint_path(run,which='best'):
    index=load_index(run)
    if not index.get(which):raise ValueError('No indexed '+which+' checkpoint')
    record=next(x for x in index['saved'] if x['file']==index[which])
    if Path(record['file']).name!=record['file']:raise ValueError('Unsafe checkpoint path')
    if record.get('drive_receipt'):
        return download(record['drive_receipt'],Path('/tmp/busbra_classifier_cache')/record['file'])
    path=Path(run)/'checkpoints'/record['file']
    if not path.is_file() or digest(path)!=record['sha256']:raise IOError('Indexed checkpoint missing or corrupt')
    return path


def recover_index(run,folder,run_id):
    """Explicit recovery; never silently replace a valid mounted index."""
    api=drive_service();items=[];token=None
    while True:
        response=api.files().list(q=f"'{folder}' in parents and trashed = false",
            fields='nextPageToken,files(id,name,size,sha256Checksum,trashed,appProperties)',
            pageSize=1000,pageToken=token,supportsAllDrives=True,includeItemsFromAllDrives=True).execute()
        items.extend(x for x in response.get('files',[]) if x.get('appProperties',{}).get('classifier_run')==run_id
                     and x.get('appProperties',{}).get('kind')=='journal')
        token=response.get('nextPageToken')
        if not token:break
    for entry in sorted(items,key=lambda x:x['name'],reverse=True):
        try:
            with tempfile.TemporaryDirectory() as tmp:
                p=download(entry,Path(tmp)/'index.json');index=json.loads(p.read_text())
                if index['run_id']!=run_id:continue
                for which in ('latest','best'):
                    record=next(x for x in index['saved'] if x['file']==index[which])
                    remote=remote_metadata(api,record['drive_receipt']['id'])
                    check_receipt(remote,record['bytes'],record['sha256'])
                target=Path(run)/'checkpoint_index.json'
                if target.exists():shutil.copyfile(target,target.with_name(f'index_before_recovery_{time.time_ns()}.json'))
                atomic_json(target,index);print('Recovered confirmed index:',entry['name']);return
        except Exception as error:
            # A missing remote object raises an API HttpError; try older journals too.
            print('Journal not usable:',entry['name'],str(error),flush=True)
    raise RuntimeError('No matching confirmed recovery journal; no checkpoint guessed')


def seed_all(seed):
    import numpy as np
    import torch
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True


def rng_state(generator):
    import numpy as np
    import torch
    n=np.random.get_state()
    return {'python':random.getstate(),'numpy':[n[0],n[1].tolist(),int(n[2]),int(n[3]),float(n[4])],
            'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            'loader':generator.get_state()}


def restore_rng(state,generator):
    import numpy as np
    import torch
    random.setstate(state['python']);n=state['numpy'];np.random.set_state((n[0],np.array(n[1],dtype=np.uint32),*n[2:]))
    torch.set_rng_state(state['torch']);generator.set_state(state['loader'])
    if torch.cuda.is_available() and state['cuda']:torch.cuda.set_rng_state_all(state['cuda'])


ARCHITECTURES=('resnet18','resnet50')


def model_for(device,pretrained=True,architecture='resnet18'):
    import torch
    from torchvision.models import resnet18,ResNet18_Weights,resnet50,ResNet50_Weights
    factories={'resnet18':(resnet18,ResNet18_Weights.IMAGENET1K_V1),
               'resnet50':(resnet50,ResNet50_Weights.IMAGENET1K_V1)}
    if architecture not in factories:raise ValueError('Unknown architecture: '+str(architecture))
    factory,weights=factories[architecture]
    model=factory(weights=weights if pretrained else None)
    model.fc=torch.nn.Linear(model.fc.in_features,4)
    return model.to(device)


def settings(args):
    return {'schema':1,'architecture':args.architecture,'mode':args.mode,'profile':PROFILE,'class_map':CLASS_MAP,'seed':args.seed,
        'batch_size':args.batch_size,'epochs':args.epochs,'backbone_lr':args.lr,'head_lr':10*args.lr,
        'momentum':.9,'weight_decay':.0005,'scheduler':'constant','patience':args.patience,
        'min_delta':args.min_delta,'input_size':224,'precision':'float32',
        'augmentation':{'scale':[.7,1.2],'rotation':[-10,10],'translation_pixels':[-15,15],
          'hflip_probability':.5,'vflip_probability':.5,'brightness_shift':[-.1,.1],'contrast':[.9,1.1],'blur':False},
        'initialization':f'torchvision_{args.architecture}_IMAGENET1K_V1','source_sha256':code_hash()}


def check_gate(root,report,architecture='resnet18'):
    report=json.loads(Path(report).read_text())
    if (not report.get('integrity_passed') or not report.get('augmentation_passed') or
        report.get('source_sha256')!=code_hash() or report.get('profile')!=PROFILE or
        report.get('manifest_sha256')!=digest(Path(root)/'manifest.csv')):
        raise ValueError('Missing/stale/failed verification. Run verify_preprocessing.py with --check-augmentation in this environment.')
    if report.get('model_smoke',{}).get('architecture')!=architecture:
        raise ValueError('Verification architecture differs; rerun --check-model for '+architecture)
    if not report.get('model_smoke',{}).get('checkpoint_roundtrip_passed'):
        raise ValueError('Run verification with --check-model before training')
    if report.get('matlab_parity_status')!='unverified_approved_approximation':
        raise ValueError('Unrecognized preprocessing parity policy')
    return report


def pass_epoch(model,loader,device,weights,optimizer=None):
    import torch
    import torch.nn.functional as F
    model.train(optimizer is not None)
    numerator=denominator=unweighted=0.;matrix=[[0]*4 for _ in range(4)];predictions=[]
    with torch.set_grad_enabled(optimizer is not None):
        for step,batch in enumerate(loader,1):
            x=batch['image'].to(device);y=batch['target'].long().to(device)
            if x.ndim!=4 or x.shape[1:]!=(3,224,224) or not torch.isfinite(x).all():raise ValueError('Invalid classifier input')
            if y.ndim!=1 or not ((y>=0)&(y<4)).all():raise ValueError('Invalid class targets')
            logits=model(x)
            if logits.shape!=(len(y),4) or not torch.isfinite(logits).all():raise ValueError('Invalid logits')
            losses=F.cross_entropy(logits,y,reduction='none')
            weighted=(losses*weights[y]).sum();den=weights[y].sum()
            loss=weighted/den
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True);loss.backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                    raise RuntimeError('Nonfinite gradient')
                optimizer.step()
            numerator+=float(weighted.detach());denominator+=float(den);unweighted+=float(losses.detach().sum())
            probabilities=logits.detach().softmax(1).cpu().tolist();truth=y.cpu().tolist()
            for i,(target,probs) in enumerate(zip(truth,probabilities)):
                predicted=max(range(4),key=probs.__getitem__);matrix[target][predicted]+=1
                predictions.append({'ID':batch['ID'][i],'Case':batch['Case'][i],
                    'true_BIRADS':target+2,'predicted_BIRADS':predicted+2,
                    **{f'p_BIRADS_{k+2}':v for k,v in enumerate(probs)}})
            if step==1 or step==len(loader) or step%20==0:
                print(('train' if optimizer else 'validation'),f'batch {step}/{len(loader)} loss {float(loss.detach()):.5f}',flush=True)
    result=metrics(matrix)
    if result['images']==0:raise ValueError('Empty epoch')
    result.update({'weighted_ce':numerator/denominator,'unweighted_ce':unweighted/result['images']})
    return result,predictions


def make_parser(mode):
    p=argparse.ArgumentParser(description=f'ResNet {mode} classifier')
    p.set_defaults(mode=mode)
    p.add_argument('--architecture',choices=ARCHITECTURES,default='resnet18')
    p.add_argument('--data-root',type=Path,required=True);p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--verification',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=200);p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--lr',type=float,default=1e-4);p.add_argument('--seed',type=int,default=123)
    p.add_argument('--patience',type=int,default=30);p.add_argument('--min-delta',type=float,default=.0001)
    p.add_argument('--device',default='cuda:0');p.add_argument('--resume',action='store_true')
    p.add_argument('--stop-after-epoch',type=int);p.add_argument('--drive-folder-id')
    p.add_argument('--retry-pending',type=Path,help='Publish a locally retained failed epoch without retraining')
    p.add_argument('--recover-index',action='store_true');p.add_argument('--run-id',help='Required only for explicit index recovery')
    return p


def train_main(mode):
    args=make_parser(mode).parse_args()
    if min(args.epochs,args.batch_size,args.patience)<1 or not math.isfinite(args.lr) or args.lr<=0:
        raise ValueError('Positive epochs, batch, patience and finite LR required')
    if not math.isfinite(args.min_delta) or args.min_delta<=0:raise ValueError('min_delta must be positive and finite')
    if args.stop_after_epoch is not None and not 1<=args.stop_after_epoch<=args.epochs:raise ValueError('Invalid absolute stop epoch')
    args.run_dir=ensure_run(args.run_dir,args.drive_folder_id)
    if args.recover_index:
        if not args.drive_folder_id or not args.run_id:raise ValueError('Index recovery needs folder ID and original run ID')
        recover_index(args.run_dir,args.drive_folder_id,args.run_id);return
    # Prevent two trainers in this runtime from publishing conflicting indices.
    import fcntl
    lock_name=hashlib.sha256(str(args.run_dir).encode()).hexdigest()
    run_lock=open(Path('/tmp')/f'busbra_classifier_{lock_name}.lock','a')
    try:fcntl.flock(run_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise RuntimeError('Another trainer for this run is active in this runtime')
    check_gate(args.data_root,args.verification,args.architecture)
    splits=validate(args.data_root,True)
    import torch
    import torchvision
    from torch.utils.data import DataLoader
    from dataset import ClassificationData,write_rows
    config=settings(args);config['manifest_sha256']=digest(args.data_root/'manifest.csv')
    counts,weights=class_weights(splits['train']);config['counts']=counts;config['weights']=weights
    config['drive_folder_id']=args.drive_folder_id
    index_path=args.run_dir/'checkpoint_index.json'
    if args.retry_pending:
        if args.resume:raise ValueError('Use --retry-pending separately from --resume')
        retry_pending(args.retry_pending,args.run_dir,config,args.drive_folder_id);return
    if not args.resume and any(args.run_dir.iterdir()):raise ValueError('Fresh training requires an empty new directory')
    old=None
    if args.resume:
        old=torch.load(checkpoint_path(args.run_dir,'latest'),map_location='cpu',weights_only=True)
        if old.get('format_version')!=1 or old['config']!=config:raise ValueError('Resume scientific settings/code/data/folder differ')
        index=load_index(args.run_dir)
    else:index={'schema':1,'architecture':args.architecture,'run_id':str(time.time_ns()),'latest':None,'best':None,'saved':[]}
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('Choose a Colab GPU runtime')
    seed_all(args.seed);generator=torch.Generator().manual_seed(args.seed)
    model=model_for(device,pretrained=not args.resume,architecture=args.architecture)
    groups=[]
    for name,param in model.named_parameters():
        groups.append({'params':[param],'lr':args.lr*(10 if name.startswith('fc.') else 1),
                       'weight_decay':.0005 if param.ndim>1 else 0.})
    optimizer=torch.optim.SGD(groups,momentum=.9,nesterov=False)
    history=[];start=0;best_f1=-1.;best_loss=float('inf');primary=-1.;bad=0
    if old:
        model.load_state_dict(old['model'],strict=True);optimizer.load_state_dict(old['optimizer'])
        history=old['history'];start=old['epoch'];best_f1=old['best_f1'];best_loss=old['best_loss']
        primary=old['primary_reference'];bad=old['bad_epochs'];restore_rng(old['rng'],generator)
        hp=args.run_dir/'history.json'
        if hp.exists() and json.loads(hp.read_text())!=history:
            shutil.copyfile(hp,args.run_dir/f'history_before_resume_{time.time_ns()}.json')
        atomic_json(hp,history);del old
    atomic_json(args.run_dir/'config.json',config)
    atomic_json(args.run_dir/'run_identity.json',{'run_id':index['run_id'],'drive_folder_id':args.drive_folder_id})
    atomic_json(args.run_dir/f'environment_{time.time_ns()}.json',{'torch':torch.__version__,'torchvision':torchvision.__version__,
                'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else 'CPU'})
    tr=ClassificationData(args.data_root,splits['train'],mode,True,args.seed)
    va=ClassificationData(args.data_root,splits['val'],mode,False,args.seed)
    tl=DataLoader(tr,batch_size=args.batch_size,shuffle=True,num_workers=0,drop_last=False,generator=generator)
    vl=DataLoader(va,batch_size=args.batch_size,shuffle=False,num_workers=0,drop_last=False)
    weight_tensor=torch.tensor(weights,device=device,dtype=torch.float32)
    stopping=False
    def stop(signum,frame):
        nonlocal stopping
        stopping=True;print('Stop requested: complete current epoch and verify checkpoint before exit.',flush=True)
    previous=signal.signal(signal.SIGINT,stop)
    final=min(args.epochs,args.stop_after_epoch or args.epochs)
    try:
        for epoch in range(start+1,final+1):
            if bad>=args.patience:break
            tr.epoch=epoch
            print(f'=== {mode} epoch {epoch}/{args.epochs}; run {index["run_id"]} ===',flush=True)
            begun=time.monotonic();training,_=pass_epoch(model,tl,device,weight_tensor,optimizer)
            validation,rows=pass_epoch(model,vl,device,weight_tensor)
            if training['images']!=1312 or validation['images']!=286:raise RuntimeError('Incomplete partition coverage')
            score=validation['macro_f1'];loss=validation['weighted_ce']
            is_best=better(score,loss,best_f1,best_loss)
            if is_best:best_f1,best_loss=score,loss
            if score>=primary+args.min_delta:primary=score;bad=0
            else:bad+=1
            history.append({'epoch':epoch,'train':training,'val':validation,'is_best':is_best,
                            'best_val_macro_f1':best_f1,'bad_epochs':bad,'compute_seconds':time.monotonic()-begun})
            # Every complete epoch is resumable; no automatic pruning.
            value={'format_version':1,'config':config,'epoch':epoch,'model':model.state_dict(),
                'optimizer':optimizer.state_dict(),'history':history,'best_f1':best_f1,'best_loss':best_loss,
                'primary_reference':primary,'bad_epochs':bad,'rng':rng_state(generator)}
            with tempfile.TemporaryDirectory(prefix='classifier_state_') as tmp:
                local=Path(tmp)/'state.pt';torch.save(value,local)
                index=save_or_preserve(local,args.run_dir,index,epoch,mode,score,is_best,args.drive_folder_id)
            atomic_json(args.run_dir/'history.json',history)
            out=args.run_dir/'validation';out.mkdir(exist_ok=True)
            write_rows(out/f'epoch_{epoch:04d}.csv',rows)
            atomic_json(args.run_dir/'status.json',{'phase':'early_stopped' if bad>=args.patience else 'epoch_saved',
                'epoch':epoch,'latest':index['latest'],'best':index['best'],'bad_epochs':bad})
            print(json.dumps(history[-1]),flush=True)
            if stopping or bad>=args.patience:break
    finally:signal.signal(signal.SIGINT,previous)
    print('Session ended; latest and best are in checkpoint_index.json.',flush=True)


def inference_main(mode):
    p=argparse.ArgumentParser(description=f'{mode} classifier inference/evaluation')
    p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--data-root',type=Path);p.add_argument('--split',choices=['train','val','test'])
    p.add_argument('--images',type=Path,nargs='+');p.add_argument('--masks',type=Path,nargs='+')
    p.add_argument('--mask-manifest',type=Path,help='CSV with ID,image,mask for explicit custom pairing')
    p.add_argument('--mask-source',choices=['gt','emganet'],default='gt');p.add_argument('--checkpoint',type=Path)
    p.add_argument('--empty-policy',choices=['full','error'],default='full');p.add_argument('--device',default='cuda:0')
    a=p.parse_args()
    import torch
    from transforms import preprocess,normalize
    from dataset import read_rows,write_rows,safe_path
    path=a.checkpoint or checkpoint_path(a.run_dir)
    value=torch.load(path,map_location='cpu',weights_only=True);config=value['config']
    if value.get('format_version')!=1 or config['mode']!=mode or config['source_sha256']!=code_hash():
        raise ValueError('Checkpoint mode/code differs; use matching archived source')
    if config['profile']!=PROFILE or config['class_map']!=CLASS_MAP:raise ValueError('Preprocessing/class mapping differs')
    records=[];supplied=sum(bool(x) for x in (a.split,a.images,a.mask_manifest))
    if supplied!=1:raise ValueError('Choose exactly one input: --split, --images, or --mask-manifest')
    if a.masks and not a.images:raise ValueError('--masks is only valid alongside --images; use a pairing manifest otherwise')
    if mode=='image' and (a.masks or a.mask_manifest):raise ValueError('Image-only inference does not accept masks')
    if a.split:
        if not a.data_root:raise ValueError('--split needs --data-root')
        if digest(a.data_root/'manifest.csv')!=config['manifest_sha256']:raise ValueError('Evaluation dataset differs')
        if mode=='roi' and a.mask_source!='gt':raise ValueError('For EMGANet masks provide an explicit pairing manifest')
        rows=validate(a.data_root)[a.split]
        records=[{'ID':r['ID'],'Case':r['Case'],'image':str(safe_path(a.data_root,r['images'])),
                  'mask':str(safe_path(a.data_root,r['masks'])) if mode=='roi' else None,'label':int(r['BIRADS'])} for r in rows]
    elif a.mask_manifest:
        base=a.mask_manifest.resolve().parent
        for r in read_rows(a.mask_manifest):
            records.append({'ID':r['ID'],'Case':r.get('Case',''),'image':str((base/r['image']).resolve()),
                            'mask':str((base/r['mask']).resolve()),'label':int(r['BIRADS']) if r.get('BIRADS') else None})
    else:
        if mode=='roi' and (not a.masks or len(a.masks)!=len(a.images)):raise ValueError('Supply one mask per image in the same explicit order')
        records=[{'ID':ip.stem,'Case':'','image':str(ip),'mask':str(a.masks[i]) if mode=='roi' else None,'label':None}
                 for i,ip in enumerate(a.images)]
    if not records or len({r['ID'] for r in records})!=len(records):raise ValueError('Empty/duplicate inference IDs')
    if a.output_dir.exists() and any(a.output_dir.iterdir()):raise ValueError('Use a new empty inference output directory')
    a.output_dir.mkdir(parents=True,exist_ok=True)
    device=torch.device(a.device);model=model_for(device,False,config['architecture']);model.load_state_dict(value['model'],strict=True);model.eval()
    matrix=[[0]*4 for _ in range(4)];num=den=plain=0.;export=[];labeled=0
    weights=torch.tensor(config['weights'],device=device)
    with torch.inference_mode():
        for i,r in enumerate(records,1):
            gray,binary,meta=preprocess(r['image'],r['mask'],mode,a.empty_policy)
            x=torch.from_numpy(normalize(gray,binary,mode)).unsqueeze(0).to(device)
            logits=model(x);probs=logits.softmax(1)[0].cpu().tolist()
            if not all(math.isfinite(x) for x in probs):raise ValueError('Nonfinite probabilities')
            predicted=max(range(4),key=probs.__getitem__)
            item={'ID':r['ID'],'Case':r['Case'],'image':r['image'],'mask':r['mask'] or '',
                'mask_source':a.mask_source if mode=='roi' else 'none','true_BIRADS':r['label'] or '',
                'predicted_BIRADS':predicted+2,**{f'p_BIRADS_{k+2}':v for k,v in enumerate(probs)},
                'empty_mask_fallback':meta['empty_mask_fallback'],'preprocessing':meta}
            export.append(item)
            if r['label'] is not None:
                if str(r['label']) not in CLASS_MAP:raise ValueError('Unknown evaluation label')
                y=CLASS_MAP[str(r['label'])];matrix[y][predicted]+=1;labeled+=1
                loss=torch.nn.functional.cross_entropy(logits,torch.tensor([y],device=device))
                num+=float(loss*weights[y]);den+=float(weights[y]);plain+=float(loss)
            if i==1 or i%20==0 or i==len(records):print(f'Predicted {i}/{len(records)}',flush=True)
    report={'architecture':config['architecture'],'initialization':config['initialization'],'mode':mode,'mask_source':a.mask_source if mode=='roi' else 'none','checkpoint':path.name,
            'checkpoint_sha256':digest(path),'epoch':value['epoch'],'profile':PROFILE,'images':export}
    if labeled:
        report['metrics']=metrics(matrix);report['metrics'].update({'weighted_ce':num/den,'unweighted_ce':plain/labeled})
        report['labeled_images']=labeled
    atomic_json(a.output_dir/'predictions.json',report)
    write_rows(a.output_dir/'predictions.csv',[{k:v for k,v in r.items() if k!='preprocessing'} for r in export])
    print(json.dumps(report.get('metrics',{'images':len(export)}),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Classifier Drive multi-chunk upload preflight; no training')
    parser.add_argument('--probe-upload',action='store_true',required=True)
    parser.add_argument('--drive-folder-id',required=True)
    upload_probe(parser.parse_args().drive_folder_id)
