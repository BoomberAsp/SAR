"""Tests for leakage, ties, and the unit of resampling in the long-answer study."""
import unittest

import numpy as np

from evaluate import auc
from longform import auc_reps, local_auc
from longform_labels import first_paragraph_loss, recurrence, representation


def item(text, label="True"):
    return representation({"text": text, "class": label})


class LongAnswerTests(unittest.TestCase):
    def test_weighted_pairs_match_explicit_group_resampling(self):
        y = np.array([1, 0, 1, 1, 0, 0])
        p = np.array([.4, .2, .4, .5, .6, .4])
        ids = np.array([0, 0, 0, 1, 1, 2])
        freq = np.array([[1, 1, 1], [2, 1, 0], [0, 2, 1], [0, 0, 3]])
        r = auc_reps(y, p, freq, ids)
        for i, counts in enumerate(freq[:-1]):
            take = np.repeat(np.arange(len(p)), counts[ids])
            self.assertAlmostEqual(r[i], auc(y[take], p[take]))
        self.assertTrue(np.isnan(r[-1]))

    def test_repetition_excludes_different_numbers(self):
        a = item("Born in 1970 in the city of Buenos Aires.")
        b = item("Born in 1972 in the city of Buenos Aires.")
        c = item("born in 1970 in the city of Buenos Aires", "False")
        # Repetitions inside one answer only count once. Selection is label blind.
        self.assertEqual(recurrence(a, [[b], [c, c], [a]]), [0, 2, 2, 2, 1, 1])
        self.assertEqual(recurrence(c, [[b], [c, c], [a]])[1:4], [2, 2, 2])

    def test_unaligned_first_paragraph_is_not_silently_truncated(self):
        a = dict(response="A. B.\n\nC.", statements=[
            {"text": "A.", "class": "True"}, {"text": "B.", "class": "False"},
            {"text": "C.", "class": "True"}])
        self.assertEqual(first_paragraph_loss(a), .5)
        del a["statements"][1]
        self.assertTrue(np.isnan(first_paragraph_loss(a)))

    def test_within_document_excludes_pure_labels(self):
        y = np.array([1, 0, 1, 1, 0, 1])
        docs = np.repeat(np.arange(3), 2)
        r = local_auc(docs, docs, y, {"LNPE": 1-y, "TokenSAR": y})
        self.assertEqual(r["documents"], 2)
        self.assertEqual(r["delta"]["value"], 1.0)


if __name__ == "__main__":
    unittest.main()
