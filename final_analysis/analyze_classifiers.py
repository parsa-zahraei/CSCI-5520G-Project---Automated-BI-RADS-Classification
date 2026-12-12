"""Analyze six saved exports; no classifier inference or training."""
import argparse,csv,json,math
from pathlib import Path
FILES={'resnet18_image':'images_only_predictions.json','resnet18_gt_roi':'roi_gt_predictions.json',
'resnet18_emganet_roi':'roi_best_emganet_predictions.json','resnet50_image':'images_only_rest50_predictions.json',
'resnet50_gt_roi':'roi_gt_res50_predictions.json','resnet50_emganet_roi':'roi_emganet_res50_predictions.json'}
def analyze(d):
    rows=d['images'];assert len(rows)==277 and len({r['ID'] for r in rows})==277
    order=[2,3,4,5];m=[[0]*4 for _ in order]
    for r in rows:m[order.index(r['true_BIRADS'])][order.index(r['predicted_BIRADS'])]+=1
    classes=[];n=len(rows)
    for i,label in enumerate(order):
        tp=m[i][i];fn=sum(m[i])-tp;fp=sum(row[i] for row in m)-tp;tn=n-tp-fp-fn
        classes.append({'BIRADS':label,'support':tp+fn,'tp':tp,'tn':tn,'fp':fp,'fn':fn,
            'one_vs_rest_accuracy':(tp+tn)/n,'precision':tp/(tp+fp) if tp+fp else 0.,
            'recall':tp/(tp+fn) if tp+fn else 0.,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.})
    out={'images':n,'class_order':order,'accuracy':sum(m[i][i] for i in range(4))/n,
         'macro_f1':sum(r['f1'] for r in classes)/4,
         'weighted_f1':sum(r['support']*r['f1'] for r in classes)/n,'per_class':classes,'confusion_matrix':m}
    for k in ('accuracy','macro_f1'):assert math.isclose(out[k],d['metrics'][k],abs_tol=1e-12)
    assert m==d['metrics']['confusion_matrix']
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError('Choose a new output directory')
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    a.output.mkdir(parents=True);results={};paired=None;flat=[]
    fig,axes=plt.subplots(2,3,figsize=(15,9),layout='constrained')
    for ax,(name,file) in zip(axes.flat,FILES.items()):
        d=json.loads((a.results/file).read_text());ids={r['ID']:(str(r['Case']),r['true_BIRADS']) for r in d['images']}
        if paired is None:paired=ids
        assert paired==ids,'IDs/cases/labels differ between exports'
        out=analyze(d);results[name]={'source_file':file,'checkpoint':d['checkpoint'],
            'checkpoint_sha256':d['checkpoint_sha256'],'epoch':d['epoch'],'mask_source':d['mask_source'],**out}
        for r in out['per_class']:flat.append({'condition':name,**r})
        m=out['confusion_matrix'];ax.imshow(m,cmap='Blues',vmin=0,vmax=100)
        for i in range(4):
            for j in range(4):ax.text(j,i,str(m[i][j]),ha='center',va='center',color='white' if m[i][j]>50 else 'black')
        ax.set(xticks=range(4),yticks=range(4),xticklabels=[2,3,4,5],yticklabels=[2,3,4,5],
               xlabel='Predicted BI-RADS',ylabel='True BI-RADS',title=f"{name}\nAccuracy {out['accuracy']:.3f} | macro-F1 {out['macro_f1']:.3f}\nWeighted F1 {out['weighted_f1']:.3f}")
        print(name, 'accuracy=',round(out['accuracy'],4),'macro_f1=',round(out['macro_f1'],4),'weighted_f1=',round(out['weighted_f1'],4))
    fig.savefig(a.output/'confusion_matrices.png',dpi=220);fig.savefig(a.output/'confusion_matrices.pdf');plt.close(fig)
    report={'metadata':{'split':'test','score_units':'fractions [0,1]',
       'weighted_f1_definition':'sum(class support * class F1) / total images',
       'per_class_accuracy_definition':'one-vs-rest (tp+tn)/N; recall is accuracy restricted to true members of a class',
       'zero_denominator':'precision/recall/F1 use zero, matching saved classifier metrics',
       'paired_ids_cases_and_labels_verified':True},'results':results}
    (a.output/'classifier_summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    with (a.output/'per_class_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    with (a.output/'overall_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['condition','epoch','accuracy','macro_f1','weighted_f1']);w.writeheader()
        w.writerows({'condition':k,**{x:v[x] for x in ('epoch','accuracy','macro_f1','weighted_f1')}} for k,v in results.items())
if __name__=='__main__':main()
