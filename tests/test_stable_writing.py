import unittest
import numpy as np
from writing_stable import simulate_stable,gate_candidates


class StableWritingTests(unittest.TestCase):
    def test_candidates_do_not_rearrange_letter_path(self):
        p=np.eye(4);labels=np.arange(4)
        a=simulate_stable(p,labels,'the fox',return_trace=True)
        b=simulate_stable(p,labels,'the fox',{'':['bad ']},return_trace=True)
        self.assertEqual([r['intent'] for r in a['trace']],[r['intent'] for r in b['trace']])
        self.assertEqual(a['attempts'],b['attempts'])

    def test_helpful_candidate_reduces_actions(self):
        p=np.eye(4);labels=np.arange(4)
        a=simulate_stable(p,labels,'the fox')
        b=simulate_stable(p,labels,'the fox',{'':['the '],'the ':['fox']})
        self.assertTrue(a['completed'] and b['completed'])
        self.assertLess(b['attempts'],a['attempts'])
        self.assertEqual(b['attempts'],4)

    def test_count_at_attempt_limit_is_exact(self):
        p=np.eye(4);labels=np.arange(4)
        r=simulate_stable(p,labels,'a')
        at=simulate_stable(p,labels,'a',max_attempts=r['attempts'])
        self.assertTrue(at['completed']);self.assertEqual(at['attempts'],r['attempts'])

    def test_gate_uses_scores_and_suffix_length(self):
        bank={'suggestions':{'th':['e ','ere ']},'relative_scores':{'th':[.8,.7]}}
        self.assertEqual(gate_candidates(bank,.5,3),{'th':['ere ']})


if __name__=='__main__':unittest.main()
