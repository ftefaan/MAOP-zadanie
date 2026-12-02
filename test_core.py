import unittest, tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import core
from rdflib import Graph
from rdflib.namespace import RDF, OWL
from pypdf import PdfWriter

class BackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g=Graph().parse(core.OWL_PATH)
    def test_graph(self):
        self.assertEqual(core.stats(self.g)['Triedy'],91)
        self.assertEqual(len(core.catalog(self.g)),18)
        self.assertEqual(len(core.ontology_docs(self.g)),145)
        self.assertIn('digraph',core.graph_dot(self.g,next(self.g.subjects(RDF.type,OWL.NamedIndividual))))
    def test_modes(self):
        found=[{'source':'OWL:test','text':'OWL evidence','score':0.8},{'source':'PDF:manual.pdf, str. 1','text':'PDF evidence','score':0.9}]
        for mode,expected in [('OWL + PDF',3),('Iba OWL',2),('Iba PDF',1),('Bez RAG',0)]:
            prompt,s=core.build_prompt('otázka',mode,found,[{'Produkt':'test'}])
            self.assertEqual(len(s),expected)
            if mode=='Iba PDF': self.assertNotIn('OWL evidence',prompt); self.assertNotIn('katalóg',prompt)
            if mode=='Iba OWL': self.assertNotIn('PDF evidence',prompt)
            if mode=='Bez RAG': self.assertNotIn('evidence',prompt)
    def test_retrieval(self):
        sources=[([('OWL:a','a'),('OWL:b','b')],np.array([[1.,0.],[0.,1.]])),([('PDF:a','a')],np.array([[.7,.7]]))]
        with patch.object(core,'embed',return_value=np.array([[1.,0.]])):
            self.assertEqual([r['source'] for r in core.retrieve('q','test',sources,1)],['OWL:a','PDF:a'])
    def test_cache(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'data.txt'; p.write_text('a')
            with patch.object(core,'CACHE',Path(d)/'cache'),patch.object(core,'embed',return_value=np.array([[1.,0.]],dtype=np.float32)) as embed:
                args=(p,lambda:([('OWL:a','a')],0),'test','digest')
                self.assertFalse(core.cached_source(*args)[3]); self.assertTrue(core.cached_source(*args)[3]); self.assertEqual(embed.call_count,1)
                p.write_text('b'); self.assertFalse(core.cached_source(*args)[3]); self.assertEqual(embed.call_count,2)
    def test_blank_pdf(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'blank.pdf'; w=PdfWriter(); w.add_blank_page(100,100); w.write(p)
            self.assertEqual(core.pdf_docs(p),([],1))
if __name__=='__main__': unittest.main()
