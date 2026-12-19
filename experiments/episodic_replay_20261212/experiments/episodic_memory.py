"""Bounded replay of intact episodes. Absolute times always denote pre-action frames."""
from collections import Counter, defaultdict
import numpy as np

H = (16, 64, 256, 1024)
ARMS = ('raw','protected','window','chain','shuffle','contrast','random','disagreement')
LAGS = (0, 4, 16, 64)
FRAMES = ('root_terrain','root_mob','root_player')
SIZE = 2048


def lanes(block, lo, hi=None):
    return {k:v[:,lo:hi] for k,v in block.items()}


def native(frames):
    t, m, p = (frames[k] for k in FRAMES)
    grid = np.concatenate((np.eye(17,dtype=np.float32)[t], (m[...,None] >> np.arange(4,dtype='uint8')) & 1),-1)
    return np.concatenate((grid.reshape(*p.shape[:-1],-1), p),-1)


def pack(examples, shuffle=False, seed=0):
    stack = {k:np.stack([e[k] for e in examples]) for k in examples[0]}
    changes = 0
    if shuffle:
        # Keep pre-action context and censoring pattern fixed. Singleton strata stay intact.
        groups = defaultdict(list)
        for i,e in enumerate(examples):
            if e['mask'].any():
                groups[(int(e['context']),tuple(e['mask']))].append(i)
        rng = np.random.default_rng(seed)
        for group in groups.values():
            if len(group)<2:
                continue
            rng.shuffle(group)
            other = stack['labels'][np.roll(group,1)]
            changes += int(np.any(stack['labels'][group]!=other,axis=(1,2)).sum())
            stack['labels'][group] = other
    return dict(obs=native(stack), **{k:stack[k] for k in ('reset','mask','labels')}), changes


class Ring:
    def __init__(self, encoder, offset=8):
        self.encoder, self.offset, self.t = encoder, offset, 0
        self.data = {}

    def push(self, block):
        T, B = block['action'].shape
        if not self.data:
            self.B = B
            self.keys = tuple(block)
            self.start = np.zeros(B,dtype=np.int64)
            self.last = np.zeros(B,dtype=np.float32)
        if B != self.B or T>SIZE or set(block)!=set(self.keys):
            raise ValueError("stream geometry changed")
        tick = np.broadcast_to(np.arange(self.t,self.t+T)[:,None], (T,B))
        lane = np.broadcast_to(np.arange(B)[None,:]+self.offset, (T,B))
        done = block['done']
        rewards = np.where(done,0.,block['reward'])
        prev = np.vstack([self.last,rewards[:-1]])
        self.last = rewards[-1].copy()
        tags = self.encoder.transform(dict(block,prev_reward=prev,tick=tick,lane=lane))
        starts = np.maximum.accumulate(np.vstack([self.start,np.where(done,tick+1,0)]),axis=0)
        self.start = starts[-1].copy()
        slots = tick[:,0]%SIZE
        for k,v in dict(block,**tags,start=starts[:-1]).items():
            if k not in self.data:
                self.data[k] = np.empty((SIZE,*v.shape[1:]),dtype=v.dtype)
            self.data[k][slots] = v
        self.t += T
        return tags

    def get(self,key,t,b):
        return self.data[key][np.asarray(t)%SIZE,b]

    def first(self,t,b):
        if t < max(0,self.t-SIZE) or t>=self.t:
            raise IndexError("expired or future tick")
        return max(int(self.get('start',t,b)),self.t-SIZE)

    def prefix(self,t,b,sparse=True,length=32):
        start = self.first(t,b)
        tail = np.arange(max(start,t-length+1),t+1)
        if sparse and length>8 and len(tail)==length:
            # Retrieve earlier changes using only observations before the anchor.
            prev = np.arange(start,tail[8]-1)
            e = self.get('event',prev,b)
            candidates = prev[e>=0]+1  # first observation showing the effect
            if len(candidates):
                # Spread attention across time, retaining the most recent observation.
                candidates = candidates[np.linspace(0,len(candidates)-1,min(8,len(candidates)),dtype=int)]
                tail = np.unique(np.r_[candidates,tail[8:]])
                if len(tail)<length:
                    extra = np.setdiff1d(prev,tail)[-(length-len(tail)):]
                    tail = np.sort(np.r_[extra,tail])
        reset = np.zeros(length,bool)
        reset[-len(tail)] = True
        times = np.pad(tail,(length-len(tail),0),mode='edge')
        return {k:self.get(k,times,b)[:,-1] for k in FRAMES},reset

    def example(self,t,b,end,sparse=True):
        if self.first(end,b)>t or t>end:
            raise ValueError("forecast crosses reset or overwrite")
        frames,reset = self.prefix(t,b,sparse)
        events = self.get('event',np.arange(t,end+1),b)
        labels = np.zeros((4,64),np.float32)
        mask = np.zeros(4,bool)
        for i,h in enumerate(H):
            if len(events)>=h or self.get('done',end,b):
                mask[i]=True
                e=events[:h]
                labels[i,e[e>=0]]=1
        return dict(**frames,reset=reset,labels=labels,mask=mask,context=self.get('context',t,b))

    def near_miss(self,t,b,end,family):
        # Same time at risk and context at the decision, different episode, complete follow-up.
        choices = np.flatnonzero((self.get('context',t,slice(None))==self.get('context',t,b)) &
                                 (self.get('start',end,slice(None))<=t))
        for other in choices:
            if other!=b and not np.any(self.get('event',np.arange(t,end+1),other)==family):
                return self.example(t,other,end)
        return None


class Practice:
    """Four admissions per rollout and four reservations per admission, with no growing queue."""
    def __init__(self,encoder,arm,seed):
        if arm not in ARMS or arm=='raw':
            raise ValueError(arm)
        self.arm, self.seed = arm,seed
        self.ring = Ring(encoder)
        self.aux = arm!='protected'
        self.schedule = defaultdict(list)
        self.seen = np.zeros(64,np.int64)
        self.first_seen = np.full(64,-1,np.int64)
        self.admitted = np.zeros(64,np.int64)
        self.practice = np.zeros(64,np.int64)
        self.pairs = Counter()
        self.u = 0
        self.last = None

    def select(self,t,b,y):
        r = self.ring
        start = r.first(t,b)
        if self.arm=='protected':
            return np.array([t])
        if self.arm=='window':
            return np.arange(max(start,t-7),t+1)
        prior = np.arange(start,t)
        codes = r.get('event',prior,b)
        events = prior[codes>=0]
        # One proposal per earlier family. Retain the last occurrence of each.
        recent = {int(c):int(s) for c,s in zip(codes[codes>=0],events)}
        ranked = sorted(recent,key=lambda c:(self.pairs[c,y],recent[c]),reverse=True)
        chosen = [t]
        for c in ranked[:4]:
            if self.pairs[c,y]>0 or c==ranked[0]:
                chosen.append(recent[c])
        for c in recent:
            self.pairs[c,y]+=1
        for gap in (1,4,16,64,256,1024,2,3,5,6,7):
            if len(chosen)>=8:
                break
            if t-gap>=start and t-gap not in chosen:
                chosen.append(t-gap)
        return np.array(sorted(chosen))

    def capture(self,t,b,y):
        r = self.ring
        ts = self.select(t,b,y)
        facts = {k:r.get(k,ts,b) for k in r.keys}
        examples = []
        misses = 0
        if self.aux:
            for i,h in enumerate(H):
                anchor = t-h+1
                if anchor<r.first(t,b):
                    continue
                ex = None
                if self.arm=='contrast' and (i+self.u+len(self.schedule[self.u]))%2==0:
                    ex = r.near_miss(anchor,b,t,y)
                    misses += int(ex is not None)
                if ex is None:
                    ex = r.example(anchor,b,t,self.arm!='window')
                examples.append(ex)
        return (y,b,ts,facts,examples,misses)

    def advance(self, facts):
        self.u += 1
        r = self.ring
        tags = r.push(lanes(facts,8))
        T, B = tags['event'].shape
        if self.last is None:
            self.last = np.full((B,64),-1,dtype=np.int64)
        i,b = np.where(tags['event']>=0)
        y = tags['event'][i,b]
        t = r.t-T+i
        starts = r.get('start',t,b)
        _, ids = np.unique((starts*B+b)*64+y,return_index=True)
        ids = np.sort(ids[self.last[b[ids],y[ids]]!=starts[ids]])
        np.maximum.at(self.last,(b[ids],y[ids]),starts[ids])
        np.add.at(self.seen,y[ids],1)
        for j in ids:
            if self.first_seen[y[j]]<0:
                self.first_seen[y[j]]=t[j]
        score = np.minimum(4.,tags['salience'][i,b]) / np.sqrt(1+self.seen[y])
        # Prefer families without any reservations, then favor novel, salient events.
        order = ids[np.lexsort((-score[ids], self.admitted[y[ids]]>0))]
        families = set()
        for j in order:
            family = int(y[j])
            if family in families:
                continue
            item = self.capture(int(t[j]),int(b[j]),family)
            for lag in LAGS:
                self.schedule[self.u+lag].append(item)
            self.admitted[family]+=1
            families.add(family)
            if len(families)==4:
                break
        due = self.schedule.pop(self.u,[])
        assert len(due)<=16
        mask = np.zeros((4,32),bool)
        overrides = {k:np.zeros((4,32,*v.shape[2:]),dtype=v.dtype) for k,v in facts.items()}
        examples, matches, spans, origins = [],0,[],[]
        for n,(code,lane,ts,rows,aux,misses) in enumerate(due):
            fit, col = n%4, 32-8*(n//4)
            region = slice(col-len(ts),col)
            mask[fit,region]=True
            for k in overrides:
                overrides[k][fit,region]=rows[k]
            self.practice[code]+=1
            matches+=misses
            examples.extend(aux)
            spans.append(int(ts[-1]-ts[0]))
            origins.extend((fit,int(a),lane) for a in ts)
        aux_batch,swaps=None,0
        if examples:
            aux_batch,swaps=pack(examples,self.arm=='shuffle',self.seed+self.u)
            for k,v in aux_batch.items():
                padded = np.zeros((64,*v.shape[1:]),dtype=v.dtype)
                padded[:len(v)] = v
                aux_batch[k]=padded
        stats = dict(proposals=len(y),new_episode_events=len(ids),admissions=len(families),
            unreserved=len(ids)-len(families),clips=len(due),reserved_rows=int(mask.sum()),
            raw_slots=128-int(mask.sum()),pending=sum(map(len,self.schedule.values())),
            longest_span=max(spans,default=0),aux_prefixes=len(examples),near_misses=matches,
            changed_links=swaps)
        return (overrides,mask),aux_batch,stats,origins

    def summary(self):
        return dict(first_tick=self.first_seen.tolist(),unique_episodes=self.seen.tolist(),
            admitted=self.admitted.tolist(),scheduled_uses=self.practice.tolist(),
            outstanding=sum(map(len,self.schedule.values())),
            pairs=[[int(a),int(b),int(n)] for (a,b),n in self.pairs.most_common()])
