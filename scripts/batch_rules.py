"""Candidate selection without access to labels or file identifiers."""
import re
from collections import Counter,defaultdict


def select_mmk(score,shifts,reads,loc,threshold,n,rule):
    if score<loc:
        return ''
    ocr=Counter(num for num,s,_ in reads if num and s>=threshold)
    cnn=Counter(num for num,s in shifts if re.fullmatch('19[0-9]{3}-[0-9]{4}',num) and s>=.6)
    allowed=[]
    for num in set(ocr)|set(cnn):
        if rule=='both':
            ok=ocr[num]>=n and cnn[num]>=1
        elif rule=='line':
            ok=ocr[num]>=n and len(ocr)==1
        elif rule=='shifts':
            ok=cnn[num]>=n+1 and len(cnn)==1 and (not ocr or num in ocr)
        else:
            ok=(ocr[num]>=n and len(ocr)==1 and (num in cnn or not cnn))
        if ok:
            allowed.append(num)
    return allowed[0] if len(allowed)==1 else ''


def select_ural(grids,reads,extra,scope,threshold,n,rule):
    candidates=defaultdict(set)
    parts=defaultdict(set)
    for i,j,shear,kind,raw,c,h,s in grids:
        if scope=='basic' and i!=0 or scope=='groups' and kind!='group':
            continue
        if not re.fullmatch('[ZV][0-9]{5}.{4}[0-9]{1,2}',raw):
            continue
        if min(h,s)>=threshold:
            parts[(raw[:6],raw[10:])].add((i,shear))
        if c>=threshold and raw[6:10].isdigit():
            candidates[raw[:6]+'-'+raw[6:10]+'-'+raw[10:]].add((i,shear))
    ocr=Counter(num for _,_,score,num in reads+extra if num and score>=.8)
    good=[]
    for num in set(candidates)|set(ocr):
        heat,batch,sheet=num.split('-')
        count=len(candidates[num])
        fields=len(parts[(heat,sheet)])
        conflict=any(v!=num and v.startswith(heat+'-') and v.endswith('-'+sheet) for v in ocr)
        if conflict:
            continue
        if rule=='grid':
            ok=count>=n
        elif rule=='both':
            ok=count>=1 and ocr[num]>=n
        elif rule=='fields':
            ok=fields>=n and ocr[num]>=1
        elif rule=='line':
            ok=ocr[num]>=n and any(v[3]==num and v[2]>=threshold for v in extra)
        elif rule=='repeat':
            ok=fields>=1 and ocr[num]>=n
        else:
            ok=(count>=n or (fields>=n and ocr[num]>=1) or (fields>=1 and ocr[num]>=n))
        if ok:
            good.append(num)
    return good[0] if len(good)==1 else ''
