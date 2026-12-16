"""
Gelände-Test: Anteil der Versuche, die das Ziel OHNE Sturz erreichen (und Ø Anteil des Wegs).

    python gelaendetest.py runs/ppo_mensch_q                         # best_model, 20 Versuche pro Prüfung
    python gelaendetest.py -n100 -s300000 runs/ppo_mensch_q:latest   # 100 Versuche, andere Startzustände
    python gelaendetest.py runs/ppo_mensch_n:6800000                 # ein bestimmter Checkpoint (PPO)

Unterschied zu allround.py: Die Plateaus von Treppe und Rampe enden bei x = 16,8 bzw. 20 m. Wer oben ankommt und
weitergeht, fällt dort hinunter und zählte als Sturz. Hier endet der Versuch am Ziel (Treppe: oben, x = 7,8 m).
Zum Auswählen und zum Melden von Ergebnissen verschiedene Seeds (-s) nehmen, sonst misst man Auswahlglück.
"""
import sys
import gymnasium as gym

from gangbild import load, np, reward_from_run
from robowalker_env import RoboWalkerEnv
from concurrent.futures import ProcessPoolExecutor
from stable_baselines3 import PPO
T=[('flach',{},20),('Stoss150',{'push_force':150},18),('Eis.25',{'friction_cycle':(.25,)},15),('Steine',{'scene':'rough'},18),('Rampe',{'scene':'slope'},11),('Treppe',{'scene':'stairs'},7.8),('Parcours',{'scene':'parcours'},26.95),('Gel.3',{'scene':'terrain','terrain_level':.3},18),('Gel.6',{'scene':'terrain','terrain_level':.6},18)]
N=20;SEED=2000
def one(a):
    run,which,x,goal,n,seed=a
    import torch;torch.set_num_threads(1)
    if which.isdigit():
        d=f'{run}/checkpoints/';m=PPO.load(f'{d}model_{which}_steps.zip',device='cpu')
        from robowalker_env import load_vecnormalize;vn=load_vecnormalize(f'{d}model_vecnormalize_{which}_steps.pkl')
    else:m,vn=load(run,which)
    e=gym.wrappers.TimeLimit(RoboWalkerEnv(**{**reward_from_run(run),'push_force':0,'friction_min':0,'level_mix':0,'drill_mix':0,'stair_mix':0,**x}),1750);ok=0;D=[]
    for k in range(n):
        o,_=e.reset(seed=seed+k);mx=0
        while True:
            o,_,t,tr,i=e.step(m.predict(vn.normalize_obs(o) if vn else o,deterministic=True)[0]);mx=max(mx,i['x_position'])
            if t or tr or mx>=goal:break
        ok+=mx>=goal;D.append(min(mx,goal)/goal)
    return 100*ok/n,100*np.mean(D)
def table(specs,n=N,seed=SEED,workers=6):
    jobs=[(*(s.split(':')+['best'])[:2],x,g,n,seed) for s in specs for _,x,g in T]
    with ProcessPoolExecutor(workers) as p:R=list(p.map(one,jobs))
    return [R[i*len(T):(i+1)*len(T)] for i in range(len(specs))]
if __name__=='__main__':
    a=sys.argv[1:];n=N;seed=SEED
    if a[0].startswith('-n'):n=int(a.pop(0)[2:])
    if a[0].startswith('-s'):seed=int(a.pop(0)[2:])
    print('%-26s'%'Ziel erreicht% / Weg%',*['%-9s'%t[0] for t in T],'Mittel')
    for s,R in zip(a,table(a,n,seed)):print('%-26s'%s.replace('runs/',''),*['%-9s'%f'{x:.0f}/{y:.0f}' for x,y in R],round(np.mean([x for x,_ in R])))
