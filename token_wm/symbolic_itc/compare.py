"""Render three held-out, action-matched ITC rollouts alongside recorded Craftax play."""
import argparse
import json
import subprocess
from pathlib import Path

import jax
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from craftax.craftax_classic.constants import Action, load_all_textures_given_size

from concept_mapping.visualize_symbolic_trajectory import decode_obs, render_local_view
from .data import read_episode
from .model import imagine
from .train import load_model

CANVAS = (976, 610)
LEFT, RIGHT, GRID_Y = 32, 512, 155
INK, MUTED = '#eef2f6', '#aab8c6'
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans'
FONTS = {s: ImageFont.truetype(FONT + ('-Bold' if s in (28, 23) else '') + '.ttf', s)
         for s in (15, 18, 23, 28)}


def segments(paths, context, horizon):
    """Use chronological real events before looking at any model outputs."""
    for i, (path, topic) in enumerate(zip(paths, ('Opening', 'Achievement', 'Health loss'))):
        ep = read_episode(path)
        if i == 0:
            start = context - 1
        else:
            events = (ep['achievements'].any(-1) if i == 1 else
                      np.diff(ep['obs'][:, 1323+12]) < -.05)
            eligible = [int(t) for t in np.flatnonzero(events)
                        if t-3 >= context-1 and t-3+horizon <= len(ep['action'])]
            if not eligible:
                raise ValueError(f'{path} contains no eligible {topic} window')
            start = eligible[0]-3
        if start+horizon > len(ep['action']):
            raise ValueError(f'{path} too short for rollout')
        yield path, topic, ep, start


def frame(actual, forecast, textures, topic, seed, start, h, action, ended):
    image = Image.new('RGB', CANVAS, '#121a22')
    draw = ImageDraw.Draw(image)
    def text(x, y, value, size=18, color=INK):
        draw.text((x, y), value, font=FONTS[size], fill=color)
    text(LEFT, 16, topic, 28)
    text(LEFT, 60, f'World {seed}    •    Game step {start+h}    •    Forecast +{h}', 18, MUTED)
    text(RIGHT + 85, 60, f'Action   {action}', 18)
    draw.line((LEFT, 99, 944, 99), fill='#374550', width=1)
    text(LEFT, 113, 'Actual environment', 23)
    text(RIGHT, 113, 'World model', 23)
    for x, obs in ((LEFT, actual), (RIGHT, forecast)):
        view = render_local_view(obs, 16, include_inventory=False, textures=textures)
        image.paste(view.resize((432,336), Image.Resampling.NEAREST), (x,GRID_Y))
        cur = decode_obs(obs)
        hp, food, drink, energy = np.rint(cur.intrinsics).astype(int)
        text(x, 505, f'Health {hp}    Food {food}    Drink {drink}    Energy {energy}', 18)
        counts = [f'{n} {int(c)}' for n,c in zip(('Zombie','Cow','Skeleton','Arrow'),cur.mobs.sum(axis=(0,1))) if c]
        text(x, 537, ', '.join(counts) if counts else 'No visible creatures or arrows', 15, MUTED)
    a, f = decode_obs(actual), decode_obs(forecast)
    if h == 0:
        message = 'Shared starting observation'
    else:
        message = f'Terrain matches on {np.sum(a.blocks==f.blocks)}/63 tiles'
        if ended:
            message += '    •    Model predicted episode end'
    text(LEFT, 576, message, 18, '#b6e7dc')
    return image


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--episodes', type=Path, nargs=3, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--horizon', type=int, default=24)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    model, params, context = load_model(args.model)
    selected = list(segments(args.episodes, context, args.horizon))
    histories = np.stack([ep['obs'][s-context+1:s+1] for _,_,ep,s in selected])
    past = np.stack([ep['action'][s-context+1:s] for _,_,ep,s in selected])
    actions = np.stack([ep['action'][s:s+args.horizon] for _,_,ep,s in selected])
    simulate = jax.jit(lambda weights, hist, prev, act, key:
                       imagine(model, weights, hist, prev, act, key, itc=True, sample=True))
    prediction = jax.device_get(simulate(params, histories, past, actions, jax.random.PRNGKey(args.seed)))
    textures = load_all_textures_given_size(16)
    # Transfer once. The existing CPU renderer can consume the same numpy arrays.
    textures = jax.device_get(textures)
    args.out.mkdir(parents=True, exist_ok=True)
    video = args.out/'actual_vs_world_model.mp4'
    cmd = ['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-n','-f','rawvideo',
           '-pix_fmt','rgb24','-s','976x610','-r','4','-i','pipe:0','-an','-c:v','libx264',
           '-threads','2','-pix_fmt','yuv420p','-crf','17','-movflags','+faststart',str(video)]
    records = []
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as writer:
        try:
            for i, (path, topic, ep, start) in enumerate(selected):
                with np.load(path) as data:
                    seed = int(data['seed'])
                records.append(dict(world_seed=seed, topic=topic, start=start, horizon=args.horizon,
                                    actions=actions[i].tolist()))
                for h in range(args.horizon+1):
                    a = ep['obs'][start+h]
                    b = prediction['obs'][i,h-1] if h else a
                    action = Action(int(actions[i,h-1])).name.replace('_',' ').lower() if h else 'start'
                    screen = frame(a, b, textures, topic, seed, start, h, action,
                                   bool(h and prediction['done'][i,h-1]))
                    if i==2 and h==5:
                        screen.save(args.out/'side_by_side.png')
                    repeats = 5 if h==0 else 4 if h==args.horizon else 1
                    writer.stdin.write(screen.tobytes()*repeats)
        finally:
            writer.stdin.close()
        if writer.wait():
            raise RuntimeError('ffmpeg did not finish encoding')
    np.savez_compressed(args.out/'paired_rollouts.npz',predicted_obs=prediction['obs'],
                        actual_obs=np.stack([ep['obs'][s+1:s+args.horizon+1] for _,_,ep,s in selected]),
                        actions=actions, predicted_done=prediction['done'], initial_context=histories)
    (args.out/'clips.json').write_text(json.dumps(dict(model=str(args.model),sampled=True,
                           rng_seed=args.seed,observed_context=context,clips=records),indent=2)+'\n')


if __name__ == '__main__':
    main()
