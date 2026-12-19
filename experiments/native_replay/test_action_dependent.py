"""CPU tests for factual surprise weighted by learned action dependence."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from experiments.action_dependent import FLOOR, dependent_scores, select_dependent
from models.clean_search import ACTIONS, prediction_surprise


def examples(n):
    # Use a valid native target, independent of the queried action.
    batch = dict(action=jnp.arange(n) % ACTIONS, terrain=jnp.zeros((n, 63), jnp.uint8),
                 mob=jnp.zeros((n, 63), jnp.uint8),
                 player=jnp.zeros((n, 22)).at[:, 16].set(1.),
                 reward=jnp.zeros(n), done=jnp.zeros(n, bool))
    def static(*shape):
        return jnp.zeros((n, ACTIONS, *shape))
    preds = dict(terrain=static(63, 17), mob=static(63, 16), counts=static(16, 10),
                 facing=static(4), sleep=static(), done=static(),
                 reward=static(), light=static())
    return preds, batch


def global_error(out, batch):
    return prediction_surprise({k:v[jnp.arange(len(v)), batch['action']] for k,v in out.items()}, batch)


class ActionDependentTest(unittest.TestCase):
    def test_insensitive_is_scaled_global(self):
        out, batch = examples(5)
        out['reward'] = out['reward'] + jnp.arange(5)[:, None]
        np.testing.assert_allclose(dependent_scores(out,batch), FLOOR*global_error(out,batch), rtol=1e-5)
        np.testing.assert_array_equal(select_dependent(out,batch,2), [4,3])

    def test_unexpected_nonchange_beats_random_background(self):
        out, batch = examples(2)
        # Both predict a change at cell 0 for the factual action, but the
        # observation stays unchanged. The first has even more raw error,
        # yet all queries predict exactly the same effect for that row.
        out['mob'] = (out['mob'].at[0,:,0,1].set(8.)
                      .at[1,:8,0,1].set(6.).at[1,8:,0,0].set(6.))
        raw = global_error(out, batch)
        self.assertGreater(float(raw[0]), float(raw[1]))
        np.testing.assert_array_equal(select_dependent(out,batch,1), [1])
        # Branch relabeling, including the recorded action, cannot change scores.
        rev = {k:v[:,::-1] for k,v in out.items()}
        relabeled = dict(batch, action=ACTIONS-1-batch['action'])
        np.testing.assert_allclose(dependent_scores(out,batch),dependent_scores(rev,relabeled),rtol=1e-5)

    def test_scalar_binary_and_categorical_sensitivity(self):
        out,batch = examples(2)
        for k in out:
            with self.subTest(k=k):
                x=out[k]
                # All executed-action predictions match. Change only the
                # unchosen predictions for row 1, using a large finite logit.
                if k in ('light','reward'):
                    x=x+0.25
                if k in ('light','reward','sleep','done'):
                    x=x.at[1,8:].set(1. if k=='light' else 100.)
                else:
                    x=x.at[1,8:,...,0].set(100.)
                candidate=dict(out,**{k:x})
                raw=global_error(candidate,batch)
                self.assertEqual(float(raw[0]),float(raw[1]))
                score=dependent_scores(candidate,batch)
                self.assertGreater(float(score[1]),float(score[0]))
                self.assertTrue(np.all(score <= raw+1e-5))
                self.assertTrue(np.all(np.isfinite(score)))

    def test_jit_and_input_guards(self):
        out,batch=examples(256)
        choose=jax.jit(lambda o,b:select_dependent(o,b,32))
        ranks=choose(out,batch)
        self.assertEqual(ranks.dtype, jnp.int32)
        self.assertEqual(len(np.unique(ranks)),32)
        self.assertTrue(np.all((ranks>=0)&(ranks<256)))
        with self.assertRaises(ValueError):
            select_dependent(out,batch,257)
        with self.assertRaises(ValueError):
            select_dependent(out,dict(batch,delta=jnp.zeros((256,2))),32)
        with self.assertRaises(ValueError):
            select_dependent(dict(out,terrain=out['terrain'][:,0]),batch,32)


if __name__ == '__main__':
    unittest.main()
