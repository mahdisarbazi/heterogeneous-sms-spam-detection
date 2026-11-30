"""Recreate the manuscript's conceptual diagrams (no measured values)."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

BLUE='#24587B'; GREEN='#3A7969'; INK='#1A2D3B'; GRAY='#647783'; WHITE='#FFFFFF'; LIGHT='#F0F5F8'; PALE='#EDF6F2'

def canvas(w,h):
    fig,ax=plt.subplots(figsize=(w,h)); ax.set(xlim=(0,100),ylim=(0,100)); ax.axis('off'); fig.patch.set_facecolor('white'); return fig,ax

def box(ax,x,y,w,h,txt,fill=LIGHT,stroke=BLUE,size=10,weight='normal'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.30,rounding_size=1.2',linewidth=1.15,edgecolor=stroke,facecolor=fill))
    ax.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=size,color=INK,fontweight=weight,linespacing=1.3)

def arrow(ax,x1,y1,x2,y2,color=GRAY,head=True):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>' if head else '-',mutation_scale=10,linewidth=1.1,color=color,shrinkA=1.5,shrinkB=1.5))

def save(fig,out,name):
    for ext in ['png','pdf','svg']:
        fig.savefig(out/(name+'.'+ext),dpi=300,bbox_inches='tight',pad_inches=.12,facecolor='white')
    plt.close(fig)

def generate(out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'none'})
    fig,ax=canvas(9.1,6.4)
    box(ax,37,89,26,8,'SMS message',fill=WHITE,stroke=GRAY,size=12,weight='bold')
    arrow(ax,50,89,50,84,head=False); arrow(ax,31,84,75,84,head=False); arrow(ax,31,84,31,79); arrow(ax,75,84,75,79)
    box(ax,4,65,54,14,'Compact representation (511 features)\nWord TF-IDF · grammatical and structural features\nCRITIC-weighted TOPSIS and VIKOR scores',size=10)
    box(ax,62,65,34,14,'Specialized text representation\nWord and character TF-IDF\n(see supplementary diagram)',fill=PALE,stroke=GREEN,size=10)
    arrow(ax,31,65,31,60); arrow(ax,75,65,75,60,color=GREEN)
    box(ax,4,50,54,10,'Fold-local SMOTE during training',size=10,fill=WHITE)
    box(ax,62,50,34,10,'Logistic regression\nLinear SVM',fill=PALE,stroke=GREEN,size=11,weight='bold')
    arrow(ax,31,50,31,45); arrow(ax,75,50,75,29,color=GREEN,head=False)
    box(ax,4,32,54,13,'Five base classifiers\nRF · GB · KNN · GNB · MLP',size=11,weight='bold')
    arrow(ax,31,32,31,29,head=False); arrow(ax,31,29,75,29,head=False); arrow(ax,50,29,50,24)
    box(ax,22,15,56,9,'Seven base-model scores',size=11,fill=WHITE,stroke=GRAY)
    arrow(ax,50,15,50,12)
    box(ax,22,3,56,9,'Random forest meta-learner',size=11,weight='bold')
    arrow(ax,78,7.5,82,7.5); box(ax,83,3,15,9,'Ham / Spam',fill=WHITE,stroke=GRAY,size=9,weight='bold')
    save(fig,out,'00_proposed_framework')
    fig,ax=canvas(9.1,5.6)
    box(ax,20,87,60,10,'Example SMS: “Win a free prize”',fill=WHITE,stroke=GRAY,size=12,weight='bold')
    arrow(ax,50,87,50,83,head=False); arrow(ax,25,83,75,83,head=False); arrow(ax,25,83,25,79); arrow(ax,75,83,75,79,color=GREEN)
    box(ax,3,60,44,19,'Word n-grams (1–2)\nwin, free, prize\nwin free, free prize',size=11)
    box(ax,53,60,44,19,'Character n-grams (3–5)\nfre, ree, free, priz, prize\nincluding spaces across words',fill=PALE,stroke=GREEN,size=11)
    arrow(ax,25,60,25,55); arrow(ax,75,60,75,55,color=GREEN)
    box(ax,3,43,44,12,'Word TF-IDF\nVocabulary fitted on training messages',size=10)
    box(ax,53,43,44,12,'Character TF-IDF\nVocabulary fitted on training messages',fill=PALE,stroke=GREEN,size=10)
    arrow(ax,25,43,25,38,head=False); arrow(ax,25,38,75,38,head=False); arrow(ax,75,43,75,38,head=False); arrow(ax,50,38,50,34)
    box(ax,22,23,56,11,'Concatenated sparse feature vector\nVariable vocabulary size; no dense expansion',size=11,fill=WHITE,stroke=GRAY)
    arrow(ax,50,23,50,20)
    box(ax,17,9,66,11,'Logistic regression and linear SVM\nTwo scores for the meta-learner',fill=PALE,stroke=GREEN,size=11,weight='bold')
    save(fig,out,'S01_word_character_branch')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'docs'/'figures'); a=p.parse_args(); generate(a.output)
