"""Stateless raw extraction; importable worker module avoids serializing NLP model."""
import re, math, warnings
from collections import Counter
import numpy as np
import networkx as nx
import spacy
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from nltk.stem import PorterStemmer
from joblib import Parallel, delayed, parallel_backend
STEM=PorterStemmer()
NLP=None
def semantic(s):
    s=re.sub(r'https?://\S+|www\.\S+',' urltoken ',s,flags=re.I)
    s=re.sub(r'\+?\d(?:[\s().-]*\d){6,}',' phonetoken ',s)
    s=re.sub(r'\b\d+(?:[.,]\d+)?\b',' numbertoken ',s)
    s=re.sub(r'[$£€¥₹₦]',' currencytoken ',s).replace('%',' percenttoken ').replace('!',' exclamtoken ')
    return ' '.join(s.split())
def graph_stats(tokens,window):
    G=nx.Graph(); G.add_nodes_from(tokens)
    for i,a in enumerate(tokens):
        for b in tokens[i+1:i+window+1]:
            if a!=b: G.add_edge(a,b)
    if not G: return [0.]*10
    mean=lambda x: float(np.mean(list(x))) if len(x) else 0.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore'); assort=nx.degree_assortativity_coefficient(G) if G.number_of_edges() else 0.
    values=[mean(nx.average_degree_connectivity(G).values()),mean(nx.betweenness_centrality(G).values()),mean(nx.edge_betweenness_centrality(G).values()),mean(nx.closeness_centrality(G).values()),mean(nx.pagerank(G,max_iter=1000).values()),nx.density(G),len(G),nx.local_efficiency(G),nx.global_efficiency(G),assort]
    return np.nan_to_num(values,nan=0.,posinf=0.,neginf=0.).tolist()
def raw_chunk(texts,network=False,smoke=False,pos_enabled=True):
    global NLP
    if not smoke and pos_enabled and NLP is None: NLP=spacy.load('en_core_web_sm',disable=['parser','ner'])
    cleaned=[semantic(s) for s in texts]
    lex=[' '.join(STEM.stem(t) for t in re.findall(r'[a-z]+',s.lower()) if t not in ENGLISH_STOP_WORDS) for s in cleaned]
    raw=np.asarray([[len(s),len(s.split()),sum(c.isdigit() for c in s),s.count('!'),s.count('%')] for s in texts],dtype=float)
    if smoke or not pos_enabled: pos=np.zeros((len(texts),4))
    else:
        pos=np.array([[c[k] for k in ('VERB','NOUN','ADV','ADJ')] for c in (Counter(t.pos_ for t in doc) for doc in NLP.pipe(cleaned,batch_size=128))],dtype=float)
    graph=np.array([graph_stats(s.split(),1)+graph_stats(s.split(),2) for s in lex],dtype=float) if network else np.zeros((len(texts),0))
    return lex,raw,pos,graph

def raw_compute(texts,network=False,workers=1,smoke=False,pos_enabled=True):
    texts=list(texts)
    if workers==1: return raw_chunk(texts,network,smoke,pos_enabled)
    chunks=[texts[i:i+max(1,math.ceil(len(texts)/(workers*2)))] for i in range(0,len(texts),max(1,math.ceil(len(texts)/(workers*2))))]
    with parallel_backend('loky', n_jobs=workers, inner_max_num_threads=1):
        parts=Parallel(n_jobs=workers)(delayed(raw_chunk)(p,network,smoke,pos_enabled) for p in chunks)
    return [x for p in parts for x in p[0]],*(np.concatenate([p[i] for p in parts],axis=0) for i in (1,2,3))

