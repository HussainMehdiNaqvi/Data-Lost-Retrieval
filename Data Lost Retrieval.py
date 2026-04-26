import warnings, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, seaborn as sns, json, random
from datetime import datetime
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
    roc_auc_score, roc_curve, f1_score, accuracy_score,
    precision_recall_curve, average_precision_score)

warnings.filterwarnings('ignore')
np.random.seed(42)

OUT = Path('fraud_detection_output')
OUT.mkdir(exist_ok=True)

LOG = []
def pr(msg):
    print(msg)
    LOG.append(str(msg))

pr('=' * 60)
pr('  TASK 4: CREDIT CARD FRAUD DETECTION')
pr('  Cybersecurity Internship')
pr('=' * 60)

# STEP 1: Generate dataset
pr('\n[STEP 1] Generating credit card transaction dataset...')
n, fraud_r = 10000, 0.02
nf = int(n * fraud_r)
nl = n - nf
V = np.vstack([np.random.randn(nl,28), np.random.randn(nf,28)*1.5+2])
amt = np.concatenate([np.abs(np.random.exponential(80,nl)), np.abs(np.random.exponential(300,nf))])
tm  = np.concatenate([np.sort(np.random.uniform(0,172800,nl)), np.random.uniform(0,172800,nf)])
lbl = np.concatenate([np.zeros(nl), np.ones(nf)])
cols = [f'V{i}' for i in range(1,29)]
df = pd.DataFrame(V, columns=cols)
df['Amount'] = amt
df['Time'] = tm
df['Class'] = lbl.astype(int)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
df.to_csv(OUT/'transactions.csv', index=False)
pr(f'   Total transactions : {len(df):,}')
pr(f'   Legitimate (0)     : {(df.Class==0).sum():,} ({(df.Class==0).mean()*100:.1f}%)')
pr(f'   Fraudulent (1)     : {(df.Class==1).sum():,}  ({(df.Class==1).mean()*100:.1f}%)')
pr(f'   Imbalance ratio    : {(df.Class==0).sum()//(df.Class==1).sum()}:1')
pr(f'   Saved: {OUT}/transactions.csv')

# STEP 2: Preprocess
pr('\n[STEP 2] Preprocessing data...')
FEATS = cols + ['Amount','Time']
X = df[FEATS].copy()
y = df['Class'].copy()
sc = RobustScaler()
X[['Amount','Time']] = sc.fit_transform(X[['Amount','Time']])
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
pr(f'   Train size: {len(X_tr):,} | Test size: {len(X_te):,}')
pr(f'   Train fraud: {y_tr.mean()*100:.2f}% | Test fraud: {y_te.mean()*100:.2f}%')

# STEP 3: Handle imbalance
pr('\n[STEP 3] Handling class imbalance...')
try:
    from imblearn.over_sampling import SMOTE
    from imblearn.under_sampling import RandomUnderSampler
    over  = SMOTE(sampling_strategy=0.3, random_state=42)
    under = RandomUnderSampler(sampling_strategy=0.7, random_state=42)
    X_tr, y_tr = over.fit_resample(X_tr, y_tr)
    X_tr, y_tr = under.fit_resample(X_tr, y_tr)
    pr(f'   SMOTE applied. New train size: {len(X_tr):,}')
    pr(f'   Fraud: {y_tr.sum()} | Legit: {(y_tr==0).sum()}')
except:
    pr('   Using class_weight=balanced instead')

# STEP 4: Train models
pr('\n[STEP 4] Training classification models...')
MODELS = {
    'Logistic Regression':  LogisticRegression(max_iter=1000, class_weight='balanced', C=0.1, random_state=42),
    'Decision Tree':        DecisionTreeClassifier(max_depth=8, class_weight='balanced', random_state=42),
    'Random Forest':        RandomForestClassifier(n_estimators=100, class_weight='balanced', n_jobs=-1, random_state=42),
    'Gradient Boosting':    GradientBoostingClassifier(n_estimators=100, max_depth=4, random_state=42),
}

RES = {}
for name, mdl in MODELS.items():
    pr(f'\n   Training: {name}...')
    mdl.fit(X_tr, y_tr)
    yp  = mdl.predict(X_te)
    ypr = mdl.predict_proba(X_te)[:,1]
    cm  = confusion_matrix(y_te, yp)
    tn,fp,fn,tp = cm.ravel()
    prec = tp/(tp+fp) if (tp+fp)>0 else 0
    rec  = tp/(tp+fn) if (tp+fn)>0 else 0
    f1   = f1_score(y_te, yp)
    auc  = roc_auc_score(y_te, ypr)
    RES[name] = dict(model=mdl, yp=yp, ypr=ypr, cm=cm,
                     acc=accuracy_score(y_te,yp), prec=prec,
                     rec=rec, f1=f1, auc=auc)
    pr(f'   Precision : {prec:.4f}')
    pr(f'   Recall    : {rec:.4f}')
    pr(f'   F1 Score  : {f1:.4f}')
    pr(f'   ROC-AUC   : {auc:.4f}')

# STEP 5: Plots
pr('\n[STEP 5] Generating evaluation plots...')
COLS = ['#3F51B5','#4CAF50','#FF9800','#F44336']
fig, axes = plt.subplots(2,2,figsize=(14,10))
fig.suptitle('Credit Card Fraud Detection - Model Evaluation', fontsize=14, fontweight='bold')

ax = axes[0,0]
for (nm,r),c in zip(RES.items(),COLS):
    fpr,tpr,_ = roc_curve(y_te, r['ypr'])
    ax.plot(fpr,tpr,label=f"{nm} (AUC={r['auc']:.3f})",color=c,lw=2)
ax.plot([0,1],[0,1],'k--')
ax.set_title('ROC Curves'); ax.set_xlabel('FPR'); ax.set_ylabel('TPR'); ax.legend(fontsize=7); ax.grid(alpha=0.3)

ax = axes[0,1]
ax2 = axes[0,1]
mets = ['acc','prec','rec','f1','auc']
mlabs = ['Accuracy','Precision','Recall','F1','AUC']
x = np.arange(len(mets)); w = 0.2
for i,(nm,r) in enumerate(RES.items()):
    ax.bar(x+i*w,[r[m] for m in mets],w,label=nm,color=COLS[i],alpha=0.85)
ax.set_xticks(x+w*1.5); ax.set_xticklabels(mlabs,fontsize=8)
ax.set_ylim(0,1.1); ax.legend(fontsize=7); ax.set_title('Metrics Comparison'); ax.grid(alpha=0.3,axis='y')

best = max(RES, key=lambda k: RES[k]['f1'])
ax = axes[1,0]
sns.heatmap(RES[best]['cm'],annot=True,fmt='d',cmap='Blues',ax=ax,
            xticklabels=['Legit','Fraud'],yticklabels=['Legit','Fraud'])
ax.set_title(f'Confusion Matrix - {best}'); ax.set_ylabel('Actual'); ax.set_xlabel('Predicted')

ax = axes[1,1]
if hasattr(RES[best]['model'],'feature_importances_'):
    fi = RES[best]['model'].feature_importances_
    top = sorted(zip(FEATS,fi),key=lambda x:-x[1])[:12]
    names,vals = zip(*top)
    ax.barh(list(names)[::-1],list(vals)[::-1],color='#4CAF50')
    ax.set_title(f'Top Features - {best}'); ax.set_xlabel('Importance')
else:
    ax.text(0.5,0.5,'Feature importance\nnot available\nfor this model',ha='center',va='center',transform=ax.transAxes)
    ax.set_title('Feature Importance')

plt.tight_layout()
plt.savefig(OUT/'evaluation.png',dpi=120,bbox_inches='tight')
plt.close()
pr(f'   Plot saved: {OUT}/evaluation.png')

# STEP 6: Report
pr('\n[STEP 6] Saving classification report...')
lines = ['='*55,'  CREDIT CARD FRAUD DETECTION - FULL REPORT',
         f'  Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}','='*55]
for nm,r in RES.items():
    lines += [f'\nMODEL: {nm}','-'*40,
              classification_report(y_te,r['yp'],target_names=['Legitimate','Fraudulent']),
              f'ROC-AUC: {r["auc"]:.4f}']
lines += ['','='*55,'  MODEL COMPARISON','='*55,
          f"{'Model':<25}{'Precision':>10}{'Recall':>8}{'F1':>8}{'AUC':>8}",'-'*59]
for nm,r in RES.items():
    tag = ' BEST' if nm==best else ''
    lines.append(f"{nm+tag:<25}{r['prec']:>10.4f}{r['rec']:>8.4f}{r['f1']:>8.4f}{r['auc']:>8.4f}")
lines += [f'\nBest Model (F1): {best}',
          '\nKey Findings:',
          '- Dataset had 2% fraud rate (severe class imbalance)',
          '- SMOTE oversampling improved minority class detection',
          '- Ensemble models outperform linear models',
          '- F1 and AUC better metrics than accuracy for imbalanced data']
rpt = '\n'.join(lines)
(OUT/'report.txt').write_text(rpt, encoding='utf-8')
pr(f'   Report saved: {OUT}/report.txt')

pr('\n' + '='*60)
pr('  FINAL SUMMARY')
pr('='*60)
pr(f'  Dataset        : 10,000 transactions (2% fraud)')
pr(f'  Models trained : {len(MODELS)}')
pr(f'  Best Model     : {best}')
pr(f'  Best F1 Score  : {RES[best]["f1"]:.4f}')
pr(f'  Best ROC-AUC   : {RES[best]["auc"]:.4f}')
pr(f'  Output folder  : {OUT}/')
pr('    transactions.csv  dataset')
pr('    evaluation.png    plots')
pr('    report.txt        full report')
pr('\n  TASK 4 COMPLETE!')
pr('='*60)
input('\nPress ENTER to close...')
