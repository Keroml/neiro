"""Paired MMK metrics from completed runs. No training or threshold tuning."""
import pandas as pd
from mmk_locator import OUT, SPLIT, split, tc


def main():
    df = split()
    paired = df[df.part=='val'].set_index('file')[['number']].copy()
    runs = {'MLP': SPLIT.parent/'aligned/replay.csv','MLP_new':OUT/'mlp_new.csv',
            'CNN_old':OUT/'cnn_old.csv','CNN':OUT/'live.csv','PaddleOCR':OUT/'paddle.csv'}
    summary = []

    def add(name,pred,seconds):
        paired[name] = pred
        correct = pred==paired.number
        missed = pred==''
        errors = sum(tc.c._lev(t,p) for t,p in zip(paired.number,pred))
        summary.append(dict(method=name,n=len(pred),exact=int(correct.sum()),wrong=int((~missed & ~correct).sum()),
                            refused=int(missed.sum()),CER=errors/paired.number.str.len().sum(),
                            mean_s=seconds.mean(),max_s=seconds.max()))

    for name,path in runs.items():
        data = pd.read_csv(path,keep_default_na=False).set_index('file')
        if not data.index.is_unique or set(data.index)!=set(paired.index):
            raise ValueError(f'File mismatch: {path}')
        data = data.loc[paired.index]
        if not data.truth.equals(paired.number):
            raise ValueError(f'Truth mismatch: {path}')
        times = data['replay_seconds' if name=='MLP' else 'seconds']
        add(name,data.pred,times)
        if name=='CNN':
            cnn_s = times
            cached = pd.read_csv(OUT/'cnn_new.csv',keep_default_na=False).set_index('file')
            print('CNN replay differences:',sum(data.pred!=cached.loc[paired.index].pred))
        if name=='PaddleOCR':
            paddle_s = times
    # Offline combinations, times are estimates for sequential processing.
    same = paired.CNN == paired.PaddleOCR
    add('agreement',paired.CNN.where(same,''),cnn_s+paddle_s)
    no_cnn = paired.CNN==''
    add('CNN_then_Paddle',paired.CNN.where(~no_cnn,paired.PaddleOCR),cnn_s+paddle_s*no_cnn)
    print(pd.crosstab(paired.CNN==paired.number,paired.PaddleOCR==paired.number))
    summary = pd.DataFrame(summary)
    print(summary.to_string(index=False))
    paired.to_csv(OUT/'paired.csv',encoding='utf-8-sig')
    summary.to_csv(OUT/'summary.csv',index=False)


if __name__ == '__main__':
    main()
