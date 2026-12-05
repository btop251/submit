"""QEvasion and QNLI transfer; download public source data and quantized encoder."""
import json, os, urllib.request
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import onnxruntime as ort
from transformers import AutoTokenizer

SEED=42
root=Path(os.environ.get('NLP_DATA_DIR','data')); root.mkdir(exist_ok=True,parents=True)
model=root/'model'; model.mkdir(exist_ok=True)
urls={
'qe_train.parquet':'https://huggingface.co/datasets/ailsntua/QEvasion/resolve/main/data/train-00000-of-00001.parquet',
'qe_test.parquet':'https://huggingface.co/datasets/ailsntua/QEvasion/resolve/main/data/test-00000-of-00001.parquet',
'qn_train.parquet':'https://huggingface.co/datasets/nyu-mll/glue/resolve/main/qnli/train-00000-of-00001.parquet',
'qn_val.parquet':'https://huggingface.co/datasets/nyu-mll/glue/resolve/main/qnli/validation-00000-of-00001.parquet'}
for f,url in urls.items():
 if not (root/f).exists(): urllib.request.urlretrieve(url,root/f)
for f in ['config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','vocab.txt','onnx/model_quint8_avx2.onnx']:
 path=model/Path(f).name
 if not path.exists(): urllib.request.urlretrieve('https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/'+f,path)

def source(f):
 d=pd.read_parquet(root/f).fillna(''); d=d[d.clarity_label.isin(['Clear Reply','Clear Non-Reply','Ambivalent'])].copy()
 d['a']=d.question.astype(str); d['b']=d.interview_answer.astype(str); d['y']=d.clarity_label
 return d.reset_index(drop=True)
def target(f,n):
 d=pd.read_parquet(root/f).copy(); _,d=train_test_split(d,test_size=n,random_state=SEED,stratify=d.label)
 d=d.sort_values('idx').reset_index(drop=True); d['a']=d.question; d['b']=d.sentence; d['y']=d.label.map({0:'Clear Reply',1:'Clear Non-Reply'})
 return d
s=source('qe_train.parquet'); t=source('qe_test.parquet'); q=target('qn_train.parquet',1500); v=target('qn_val.parquet',800)
print('counts',*[len(x) for x in (s,t,q,v)],flush=True)
print('source labels',s.y.value_counts().to_dict(),t.y.value_counts().to_dict(),flush=True)
results={}; labels=['Clear Reply','Clear Non-Reply','Ambivalent']; binary=labels[:2]
def evaluate(name,y,p,classes):
 results[name]={'accuracy':accuracy_score(y,p),'macro_f1':f1_score(y,p,labels=classes,average='macro',zero_division=0),'report':classification_report(y,p,labels=classes,output_dict=True,zero_division=0),'confusion':confusion_matrix(y,p,labels=classes).tolist()}
 print(name,round(results[name]['accuracy'],4),round(results[name]['macro_f1'],4),flush=True)
def texts(d): return ('question: '+d.a+' answer: '+d.b).tolist()
def lr(): return LogisticRegression(C=1,max_iter=1000,random_state=SEED)
# Majority, source three-way and target majority
maj=DummyClassifier(strategy='most_frequent').fit(np.zeros((len(s),1)),s.y)
evaluate('source_majority',t.y,maj.predict(np.zeros((len(t),1))),labels)
majq=DummyClassifier(strategy='most_frequent').fit(np.zeros((len(q),1)),q.y)
evaluate('target_majority',v.y,majq.predict(np.zeros((len(v),1))),binary)
# TF-IDF trained only on respective train sets
vec=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=50000,sublinear_tf=True)
xs=vec.fit_transform(texts(s)); xt=vec.transform(texts(t)); xv=vec.transform(texts(v))
m=lr().fit(xs,s.y); p=m.predict(xt); evaluate('source_tfidf',t.y,p,labels)
mask=s.y.isin(binary).to_numpy(); m0=lr().fit(xs[mask],s.y[mask]); evaluate('target_direct_tfidf',v.y,m0.predict(xv),binary)
vecq=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=50000,sublinear_tf=True)
xq=vecq.fit_transform(texts(q)); xvq=vecq.transform(texts(v)); mq=lr().fit(xq,q.y); evaluate('target_adapt_tfidf',v.y,mq.predict(xvq),binary)
# Frozen quantized MiniLM: independent question/answer vectors, then concatenation, difference, product
opts=ort.SessionOptions(); opts.intra_op_num_threads=4; opts.inter_op_num_threads=1
session=ort.InferenceSession(str(model/'model_quint8_avx2.onnx'),sess_options=opts,providers=['CPUExecutionProvider'])
tok=AutoTokenizer.from_pretrained(str(model),local_files_only=True)
def encode(items):
 out=[]
 for i in range(0,len(items),32):
  z=tok(items[i:i+32],padding=True,truncation=True,max_length=128,return_tensors='np')
  z={k:v.astype(np.int64) for k,v in z.items() if k in {x.name for x in session.get_inputs()}}
  h=session.run(None,z)[0]; mask=z['attention_mask'][...,None]; pooled=(h*mask).sum(1)/np.maximum(mask.sum(1),1)
  out.append(pooled.astype('float32'))
  if i%640==0: print('encoded',i,'/',len(items),flush=True)
 return np.concatenate(out)
def pair(d):
 a=encode(d.a.tolist()); b=encode(d.b.tolist()); return np.concatenate([a,b,np.abs(a-b),a*b],axis=1)
S=pair(s); T=pair(t); Q=pair(q); V=pair(v)
m=lr().fit(S,s.y); pred=m.predict(T); evaluate('source_minilm',t.y,pred,labels)
m0=lr().fit(S[mask],s.y[mask]); evaluate('target_direct_minilm',v.y,m0.predict(V),binary)
mq=lr().fit(Q,q.y); evaluate('target_adapt_minilm',v.y,mq.predict(V),binary)
# Fine/coarse label consistency: mapping learned from source training only.
htrain, htest = train_test_split(s,test_size=0.2,random_state=SEED,stratify=s.evasion_label)
cross=pd.crosstab(htrain.evasion_label,htrain.clarity_label)
mapping=cross.idxmax(axis=1).to_dict(); fine=htest.evasion_label.map(mapping).fillna('UNKNOWN')
results['hierarchy']={'train_cross':cross.to_dict(orient='index'),'mapping':mapping,'test_accuracy':accuracy_score(htest.y,fine),'unknown':int((fine=='UNKNOWN').sum()),'test_n':len(htest),'train_n':len(htrain),'test_cross':pd.crosstab(htest.evasion_label,htest.clarity_label).to_dict(orient='index')}
results['metadata']={'seed':SEED,'source_train':len(s),'source_test':len(t),'target_train_subset':len(q),'target_validation_subset':len(v),'source_train_labels':s.y.value_counts().to_dict(),'source_test_labels':t.y.value_counts().to_dict(),'target_train_labels':q.y.value_counts().to_dict(),'target_val_labels':v.y.value_counts().to_dict(),'source_urls_overlap':len((set(s.url)-{''}) & (set(t.url)-{''})),'source_train_urls':len(set(s.url)-{''}),'source_test_urls':len(set(t.url)-{''}),'source_exact_pair_overlap':len(set(zip(s.a,s.b)) & set(zip(t.a,t.b)))}
errors=[]
for i in np.flatnonzero(pred!=t.y.to_numpy())[:5]:
 row=t.iloc[i]; errors.append({'row':int(i),'index':str(row['index']),'gold':row.y,'pred':pred[i],'question':row.a,'answer':row.b,'fine':row.evasion_label})
results['error_examples']=errors
Path('results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf8')
print('Saved results.json',flush=True)
