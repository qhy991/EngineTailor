"""CPU-only scorer and pinned-suite checks; no model qualification implied."""
from .contract import read_suite
from .gate import score


def main():
    suite=read_suite()
    assert len(suite['cases'])==6
    cases=[{'id':'zh','language':'zh','token_ids':list(range(100))},
           {'id':'en','language':'en','token_ids':list(range(100))}]
    exact={c['id']:c['token_ids'][:] for c in cases}
    assert score(cases,exact)['passed']
    for key in exact:exact[key][:2]=[900,901]
    assert score(cases,exact)['passed']
    exact['zh'][2]=902
    assert not score(cases,exact)['passed']
    try:score(cases,{'zh':[],'en':[]})
    except ValueError:pass
    else:raise AssertionError('empty trajectories accepted')
    print('ASR CPU SMOKE PASS; real model and Metal gate remain separate')

if __name__=='__main__':main()
