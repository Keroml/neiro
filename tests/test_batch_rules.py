import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from batch_rules import select_ural,select_mmk


def test_new_line_must_support_repeated_number():
    first=('a','',.97,'V31063-2816-19')
    other=('b','',.95,'V31063-2817-19')
    params=('basic',.90,2,'line')
    assert select_ural([], [first], [], *params)==''
    assert select_ural([], [first], [first], *params)==first[3]
    assert select_ural([], [first], [first,other], *params)==''
    assert select_ural([], [first], [first,first,('c','',.97,'Z32268-2294-14')]*2, *params)==''


def test_mmk_minimum_votes():
    reads=[('19050-2000',.99,'19050-2000')]*3
    assert select_mmk(.5,[],reads,.3,.98,3,'line')=='19050-2000'
    assert select_mmk(.5,[],reads[:2],.3,.98,3,'line')==''
    assert select_mmk(.2,[],reads,.3,.98,3,'line')==''
    assert not select_mmk(.5,[],reads+[('19060-2000',.99,'')],.3,.98,3,'line')
