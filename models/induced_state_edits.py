"""Fit and execute conditional edits of a flat dictionary of typed state arrays."""
from dataclasses import dataclass
import numpy as np


def scalar(state, name, index):
    return state[name].reshape(len(state[name]), -1)[:, index]


def address(state, spec, shape):
    name, index, dy, dx = spec
    coord = state[name].reshape(len(state[name]), -1, 2)[:, index]
    y, x = coord[:, 0] + dy, coord[:, 1] + dx
    valid = (y >= 0) & (y < shape[0]) & (x >= 0) & (x < shape[1])
    return np.clip(y, 0, shape[0]-1), np.clip(x, 0, shape[1]-1), valid


def inputs(state, action):
    """Sensor vocabulary: small numeric registers and grids around the actor."""
    cols = {('action',): action}
    for name, arr in state.items():
        flat = arr.reshape(len(action), -1)
        if flat.shape[1] <= 4 and arr.dtype != np.uint32:
            for i in range(flat.shape[1]):
                cols[('field', name, i)] = flat[:,i]
        if arr.ndim == 3 and arr.shape[1:] == (64,64):
            for dy in (-1,0,1):
                for dx in (-1,0,1):
                    y,x,valid = address(state, ['player_position',0,dy,dx], arr.shape[1:])
                    cols[('cell', name, dy, dx)] = np.where(valid,arr[np.arange(len(action)),y,x],-1)
    return cols


def make_guards(cols):
    guards=[]
    for source, values in cols.items():
        unique=np.unique(values)
        if len(unique)<2:
            continue
        categorical = source[0] in ('action','cell')
        thresholds = unique if len(unique)<=18 else np.unique(np.quantile(values, np.linspace(0,1,11)))
        for k in thresholds if categorical else thresholds[1:]:
            guards.append([list(source), 'eq' if categorical else 'ge', float(k)])
    return guards


def evaluate_guards(guards, cols):
    return np.column_stack([(cols[tuple(key)] == k if op=='eq' else cols[tuple(key)] >= k)
                            for key,op,k in guards])


def apply_op(op, base):
    if op[0]=='keep':
        return base
    if op[0]=='set':
        return np.full_like(base, op[1])
    value=base.astype(np.float64)+op[1]
    if np.issubdtype(base.dtype,np.integer):
        bounds=np.iinfo(base.dtype)
        value=np.where((value>=bounds.min)&(value<=bounds.max), value, base)
    return value.astype(base.dtype)


def common(values, limit=9):
    u,c=np.unique(values,return_counts=True)
    return u[np.argsort(-c,kind="stable")[:limit]].tolist()


def fit_register(flags, base, target):
    changed=base!=target
    if not changed.any():
        return None
    options=[['keep']]
    if base.dtype != bool:
        options.extend(['add',d] for d in common(target[changed].astype('d')-base[changed].astype('d')))
    options.extend(['set',v] for v in common(target[changed]))
    matches=np.column_stack([apply_op(op, base)==target for op in options]).astype('f')
    def subtree(rows, depth):
        labels=matches[rows]
        totals=labels.sum(axis=0)
        best=int(totals.argmax())
        if totals[best]<3:
            best=0
        if depth>=6 or len(rows)-totals[best]<3:
            return options[best]
        f=flags[rows].astype('f')
        right=f.T @ labels
        left=totals-right
        sizes=f.sum(axis=0)
        gain=left.max(axis=1)+right.max(axis=1)-totals[best]
        gain[(sizes<3)|(len(rows)-sizes<3)]=-1
        g=int(gain.argmax())
        if gain[g]<2:
            return options[best]
        pick=flags[rows,g]
        return ['if',g,subtree(rows[pick],depth+1),subtree(rows[~pick],depth+1)]
    tree=subtree(np.arange(len(base)),0)
    return None if tree==['keep'] else tree


def apply_tree(tree, flags, base):
    result=base.copy()
    def visit(t, rows):
        if not len(rows) or t[0]=='keep':
            return
        if t[0]=='if':
            mask=flags[rows,t[1]]
            visit(t[2],rows[mask])
            visit(t[3],rows[~mask])
        else:
            result[rows]=apply_op(t,base[rows])
    visit(tree,np.arange(len(base)))
    return result


def choose_addresses(state, before, after, limit=24):
    """Greedily cover observed grid edits with short indexed address expressions."""
    rows, ys, xs=np.nonzero(before!=after)
    if not len(rows):
        return []
    candidates=[]
    for name,arr in state.items():
        if not np.issubdtype(arr.dtype,np.signedinteger) or arr.shape[-1:]!=(2,) or arr.ndim not in (2,3):
            continue
        coords=arr.reshape(len(arr),-1,2)[rows]
        for i in range(coords.shape[1]):
            for dy,dx in ((0,0),(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)):
                hit=(coords[:,i,0]+dy==ys)&(coords[:,i,1]+dx==xs)
                if hit.sum()>=4:
                    candidates.append(([name,i,dy,dx],hit))
    remaining=np.ones(len(rows),bool)
    result=[]
    while candidates and len(result)<limit:
        counts=[np.count_nonzero(remaining & hit) for _,hit in candidates]
        best=int(np.argmax(counts))
        if counts[best]<4:
            break
        spec,hit=candidates.pop(best)
        result.append(spec)
        remaining &= ~hit
    return result


def learn_clock_lookup(before, after):
    """Consider an indexed assignment when a repeated integer input predicts a float output."""
    order=np.argsort(before,kind='stable')
    keys,indices,counts=np.unique(before[order],return_index=True,return_counts=True)
    values=after[order]
    low=np.minimum.reduceat(values,indices)
    high=np.maximum.reduceat(values,indices)
    use=(counts>=3)&(low==high)
    if counts[use].sum()<.95*len(before):
        return None
    return {str(int(k)):float(v) for k,v in zip(keys[use],low[use])}


@dataclass
class StateEditProgram:
    code: dict

    @classmethod
    def fit(cls,state,action,successor):
        cols=inputs(state,action)
        guards=make_guards(cols)
        flags=evaluate_guards(guards,cols)
        instructions=[]
        for name,arr in state.items():
            nxt=successor[name]
            if arr.ndim==3 and arr.shape[1:]==(64,64):
                for spec in choose_addresses(state,arr,nxt):
                    y,x,valid=address(state,spec,arr.shape[1:])
                    ii=np.flatnonzero(valid)
                    tree=fit_register(flags[valid],arr[ii,y[ii],x[ii]],nxt[ii,y[ii],x[ii]])
                    if tree: instructions.append(dict(field=name,at=spec,tree=tree))
            else:
                for i in range(arr[0].size):
                    base=scalar(state,name,i)
                    truth=scalar(successor,name,i)
                    tree=fit_register(flags,base,truth)
                    inst=dict(field=name,index=i,tree=tree or ['keep'])
                    # A small table is useful for deterministic waveforms. Charge
                    # each entry against the extra training elements it explains.
                    if np.issubdtype(base.dtype,np.floating) and len(np.unique(truth))>32:
                        lookup=learn_clock_lookup(state['timestep'],truth)
                        if lookup:
                            pred=apply_tree(inst['tree'],flags,base)
                            eligible=np.isin(state['timestep'],list(map(int,lookup)))
                            if np.sum(eligible & (pred!=truth))>len(lookup):
                                inst['lookup']={'key':'timestep','values':lookup}
                    if tree or 'lookup' in inst:
                        instructions.append(inst)
        schema={k:[list(v.shape[1:]),v.dtype.name] for k,v in state.items()}
        return cls(dict(schema=schema,guards=guards,instructions=instructions))

    def predict_batch(self,state,actions):
        actions=np.asarray(actions)
        if actions.ndim!=1 or actions.dtype.kind not in 'iu' or np.any((actions<0)|(actions>=17)):
            raise ValueError('Expected a batch of integer action IDs from 0 through 16')
        if set(state)!=set(self.code['schema']):
            raise ValueError('State fields differ from the fitted schema')
        for name,(shape,dtype) in self.code['schema'].items():
            if state[name].shape!=(len(actions),*shape) or state[name].dtype.name!=dtype:
                raise ValueError(f'Unexpected shape or dtype for {name}')
        flags=evaluate_guards(self.code['guards'],inputs(state,actions))
        result={k:v.copy() for k,v in state.items()}
        for inst in self.code['instructions']:
            name=inst['field']
            if 'at' in inst:
                y,x,valid=address(state,inst['at'],state[name].shape[1:])
                rows=np.arange(len(actions))
                base=state[name][rows,y,x]
            else:
                base=scalar(state,name,inst['index'])
            new=apply_tree(inst['tree'],flags,base)
            if 'lookup' in inst:
                table=inst['lookup']
                new=np.array([table['values'].get(str(int(t)),v) for t,v in
                              zip(state[table['key']],new)],dtype=base.dtype)
            if 'at' in inst:
                write=valid & (new!=base)
                result[name][rows[write],y[write],x[write]]=new[write]
            else:
                scalar(result,name,inst['index'])[:]=new
        return result

    def step(self,state,action):
        """Execute the learned program on one state and one action, returning a fresh state."""
        batched={key:np.asarray(val)[None] for key,val in state.items()}
        return {key:val[0] for key,val in self.predict_batch(batched,np.asarray([action])).items()}
