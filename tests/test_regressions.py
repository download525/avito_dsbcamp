"""Проверки математики метрики и инвариантов sampler без загрузки модели/данных."""
import ast
import math
import random
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import Sampler

ROOT=Path(__file__).resolve().parents[1]

def definitions(*names):
    # Исходник также является последовательностью ячеек с обучением на верхнем
    # уровне. Для unit-проверок выполняем только нужные чистые определения.
    tree=ast.parse((ROOT/'improved_source.py').read_text(encoding='utf-8'))
    selected=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
    namespace=dict(math=math,random=random,Sampler=Sampler,np=np,pd=pd,
                   VERTICALS=['Goods','Transport','Realty','Services'])
    exec(compile(ast.Module(body=selected,type_ignores=[]),'tested_definitions','exec'),namespace)
    return namespace

class Regressions(unittest.TestCase):
    def test_sampler_covers_every_example_and_reports_exact_batch_count(self):
        bucket_sampler=definitions('BucketSampler')['BucketSampler']
        for n in [1,511,512,513,21453]:
            features=[{'input_ids':[0]*((i%19)+1)} for i in range(n)]
            for batch_size in [8,12,16]:
                with self.subTest(n=n,batch_size=batch_size):
                    sampler=bucket_sampler(features,batch_size,42)
                    batches=list(sampler)
                    self.assertEqual(len(batches),len(sampler))
                    self.assertEqual(sorted(i for b in batches for i in b),list(range(n)))
                    for accumulation in [2,3,4]:
                        divisors=[min(accumulation,len(batches)-(step//accumulation)*accumulation)
                                  for step in range(len(batches))]
                        self.assertTrue(all(d>0 for d in divisors))

    def test_reference_metric_counts_wrong_non_null_as_both_p_and_t(self):
        metric=definitions('metrics')['metrics']
        frame=pd.DataFrame({'vertical':['Goods']*5,
                            'target':['13 тысяч','NONE','8.5к','шесть сотен','NONE']})
        _,table=metric(frame,['13 тысяч','1 лям','8к','NONE','NONE'])
        self.assertEqual(table.loc['Goods','P'],3)
        self.assertEqual(table.loc['Goods','T'],3)
        self.assertEqual(table.loc['Goods','C'],1)
        self.assertAlmostEqual(table.loc['Goods','f1'],1/3)

if __name__=='__main__':unittest.main()
