import json,re
c=[]
for b in re.split(r'^# %%',open('notebook/full_bowl.py',encoding='utf8').read(),flags=re.M)[1:]:
    md=b.startswith(' [markdown]'); b=b.split('\n',1)[1].strip('\n')
    if md: b=re.sub(r'^# ?','',b,flags=re.M)
    x={'cell_type':'markdown' if md else 'code','metadata':{},'source':b.splitlines(True)}
    if not md: x.update(execution_count=None,outputs=[]); compile(b,'cell','exec')
    c.append(x)
json.dump({'cells':c,'metadata':{'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}},'nbformat':4,'nbformat_minor':4},open('notebook/full-bowl.ipynb','w',encoding='utf8'))
print(len(c),'cells')
