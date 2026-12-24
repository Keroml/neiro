"""Additional independent checks on Ural candidates. No character reconstruction."""
from collections import Counter
import re


def same_fields(number,raw):
    return number[:6]==raw[:6] and number.split('-')[-1]==raw[10:]


def decision(cnn,reads,extra=(),*,veto=False):
    raw=cnn['raw']
    main={p for _,_,s,p in reads if p and s>=.8}
    if cnn['pred']:
        if veto and len(main)==1 and cnn['pred'] not in main:
            return '', 'disagree'
        return cnn['pred'],'cnn'
    if len(main)==1:
        number=next(iter(main))
        if veto and cnn['partial_pred'] and not same_fields(number,raw):
            return '', 'disagree'
        return number,'line'
    if not re.fullmatch(r'[ZV][0-9]{5}.{4}[0-9]{1,2}',raw):
        return '', 'uncertain'
    # Require two OCR passes, or exact agreement including the batch.
    votes=Counter(p for _,_,s,p in [*reads,*extra] if p and s>=.8 and same_fields(p,raw))
    if len(votes)==1:
        number,count=next(iter(votes.items()))
        if count>=2 or (count==1 and raw==number.replace('-','')):
            return number,'supported'
    return '', 'uncertain'
