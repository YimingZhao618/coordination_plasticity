"""Hold A and B fixed at evaluation, exchange C between AB and ABC snapshots."""
import argparse
from dataclasses import replace
from pathlib import Path

from .adaptation_trials import entry_from, mix, restore_joint, checked_restore
from .c_intervention import PotEvaluation, measure_pot
from .h19_transfer import source_config
from .order_kitchen import OrderKitchen
from .order_recurrent import RecurrentEngine
from .order_runner import evaluate
from .runner import key
from .storage import csv_file, dump, load, hashes


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--out',type=Path,default=Path('results/c_swap'))
    p.add_argument('--task',choices=('alpha','beta'),default='beta')
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--mark',type=int,default=114)
    p.add_argument('--episodes',type=int)
    p.add_argument('--intervention',type=Path,help='Output root of c_intervention')
    p.add_argument('--reward',choices=('hold','decay'),default='decay')
    p.add_argument('--route',choices=('AB','ABC','C'),default='AB')
    p.add_argument('--at', type=int,help='Later intervention update to test against fixed u-mark Cs')
    p.add_argument('--original-ab-at',type=int,help='Test original AB at a later saved update with the same two reference Cs')
    a=p.parse_args()
    if (a.at is None) != (a.intervention is None):
        p.error('Supply both --intervention and --at')
    c=source_config(a.root)
    old=a.task
    target='alpha' if old=='beta' else 'beta'
    env=OrderKitchen(3,recurrent=True)
    shared=RecurrentEngine(c,env,shared=c.shared_policy)
    eng=RecurrentEngine(c,env,shared=False)
    base=a.root/f'seed{a.seed}'/f'H20_L_{old}'
    entry=entry_from(a.root,'H20_L',old,a.seed,shared,eng)
    ab,stream,digest=restore_joint(base,entry,eng,a.seed,old,target,a.mark)
    folder=base/'ABC'
    if load(folder/'start.json')!=dict(task=target,incoming=hashes(entry),route='ABC',seed=a.seed):
        raise ValueError('ABC starts from different policies')
    point=folder/f'u{a.mark:05}'
    info=load(point/'summary.json')
    if (info['task'],info['update'],info['seed'])!=(target,a.mark,a.seed):
        raise ValueError('Wrong ABC source')
    abc,_=checked_restore(point/'state.msgpack',(entry,stream))
    upstream_sources=[('AB',ab),('ABC',abc)]
    if a.original_ab_at is not None:
        if a.intervention or a.original_ab_at <= a.mark:
            p.error('Choose a later original AB or an intervention snapshot')
        late,_,_=restore_joint(base,entry,eng,a.seed,old,target,a.original_ab_at)
        upstream_sources=[('AB',late)]
    if a.intervention:
        trial=a.intervention/f'seed{a.seed}'/old/f'u{a.mark:05}'/a.reward
        info=load(trial/'inputs.json')
        if info['source']!=digest or info['reward']!=a.reward or a.at<a.mark:
            raise ValueError('Wrong intervention lineage or update')
        changed=ab
        if a.at>a.mark:
            trained=trial/a.route/f'u{a.at:05}'
            check=load(trained/'summary.json')
            if (check['task'],check['update'],check['seed'])!=(target,a.at,a.seed):
                raise ValueError('Wrong intervention snapshot')
            changed,_=checked_restore(trained/'state.msgpack',(entry,stream))
        upstream_sources=[(a.route,changed)]
    if a.episodes is not None:
        if a.episodes < 1:
            p.error('Episodes must be positive')
        c=replace(c,episodes=a.episodes)
    dest=a.out/f'seed{a.seed}'/old/f'u{a.mark:05}_n{c.episodes}'
    if a.intervention:
        dest=dest/f'{a.reward}_{a.route}_u{a.at:05}'
    if a.original_ab_at is not None:
        dest=dest/f'original_AB_u{a.original_ab_at:05}'
        source_mark=a.original_ab_at
    else:
        source_mark=a.at or a.mark
    if dest.resolve().is_relative_to(a.root.resolve()):
        p.error('Choose separate output')
    source=dict(AB=hashes(ab),ABC=hashes(abc),seed=a.seed,task=target,episodes=c.episodes)
    if a.intervention:
        source['intervention_upstream']=hashes(changed)
    if a.original_ab_at is not None:
        source['later_ab']=hashes(late)
    if (dest/'inputs.json').exists() and load(dest/'inputs.json')!=source:
        raise ValueError('Different checkpoints in existing output')
    dump(dest/'inputs.json',source)
    evaluator=evaluate(PotEvaluation(3,recurrent=True),c,eng)
    rows=[]
    for ab_name,upstream in upstream_sources:
        for c_name,downstream in [('AB',ab),('ABC',abc)]:
            name=f'{ab_name}_with_C_from_{c_name}'
            team=mix(upstream,upstream,downstream)
            row=measure_pot(evaluator,c,a.seed,target,source_mark,dest/name,team)
            rows.append(dict(upstream=ab_name,c_from=c_name,**row))
            csv_file(dest/'swap.csv',rows)


if __name__=='__main__':
    main()
