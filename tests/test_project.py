import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from src.preprocess import clean,openings,load,split
from src.predict import predict,artifacts
from src.transcribe_audio import transcribe

class Project(unittest.TestCase):
    def test_clean(self):
        self.assertEqual(clean(" A\n café!  "), "A café!")
        self.assertEqual(clean("  "), "")
        self.assertEqual(openings("There are several options.")[:3],['there','there are','there are several'])
    def test_groups(self):
        d=load('dataset/hc3_dataset.csv')
        f=split(d)
        self.assertTrue(np.array_equal(f,split(d)))
        self.assertEqual(d.assign(f=f).groupby('question').f.nunique().max(),1)
    def test_oral(self):
        # Synthetic group identifiers test partition logic only.
        d=pd.DataFrame([(str(i),str(j),str(j),k) for i in range(20) for j in range(20) for k in (0,1)],
                       columns=['speaker_id','question_id','question','label'])
        d['f']=split(d,oral=True)
        for col in ['question_id','speaker_id']:
            self.assertEqual(d[d.f!='excluded'].groupby(col).f.nunique().max(),1)
    def test_reject(self):
        with self.assertRaises(ValueError):
            predict(' ')
        with self.assertRaises(ValueError):
            transcribe(Path('missing.wav'),Path('unused.txt'))
    def test_export(self):
        data=load('dataset/hc3_dataset.csv')
        for row in pd.read_csv('results/scores.csv').iloc[::100].itertuples():
            self.assertAlmostEqual(predict(data.transcript[row.row])['score'],row.ANN,places=5)

if __name__=='__main__':
    unittest.main()
