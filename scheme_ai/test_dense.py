"""Test dense ranking and attention pooling without downloading a model."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .catalog import Record, make_chunks
from .retrieve import retrieve_records
from .vector_store import DIMENSION,DenseStore,pooled_vectors,open_index,IndexNotReady

def unit(index):
    a=np.zeros(DIMENSION,dtype=np.float32);a[index]=1.0;return a

class DenseTests(unittest.TestCase):
    def test_mean_pool_ignores_padding_and_normalizes(self):
        hidden=np.zeros((1,3,DIMENSION),dtype=np.float32)
        hidden[0,0,0]=2
        hidden[0,1,1]=2
        hidden[0,2,2]=999 # padding must not influence the vector
        v=pooled_vectors(hidden,np.array([[1,1,0]]))
        np.testing.assert_allclose(v[0,:3],[2**(-.5),2**(-.5),0],atol=1e-6)
        self.assertAlmostEqual(float(np.linalg.norm(v[0])),1.0,places=6)
    def test_invalid_vectors_rejected(self):
        with self.assertRaises(RuntimeError):pooled_vectors(np.zeros((1,1,DIMENSION)),np.ones((1,1)))
    def test_dense_rank_and_filter(self):
        rows=[Record("SCH001","scheme","Skill grant",{"name":"Skill grant","benefits":["training"]}),
              Record("VAC001","vacancy","Computer scientist",{"title":"Computer scientist","qualification":["CSE"]}),
              Record("VAC002","vacancy","Nurse",{"title":"Nurse","qualification":["Nursing"]})]
        chunks=list(make_chunks(rows))
        matrix=np.array([unit({"SCH001":0,"VAC001":0,"VAC002":1}[c[2]["record_id"]]) for c in chunks])
        class FakeEncoder:
            def encode(self,texts):return np.array([unit(0) for _ in texts])
        store=DenseStore(chunks,matrix,FakeEncoder())
        hits=retrieve_records("CSE jobs",rows,store,kind="vacancy")
        self.assertEqual([r.id for r in hits],["VAC001","VAC002"])
        self.assertEqual(retrieve_records("VAC002",rows,store,kind="vacancy")[0].id,"VAC002")
    def test_missing_index_is_not_silently_rebuilt(self):
        from . import vector_store
        with tempfile.TemporaryDirectory() as tmp, patch.object(vector_store,"VECTOR_DIR",Path(tmp)):
            with self.assertRaises(IndexNotReady):open_index([])
if __name__=="__main__":unittest.main()
