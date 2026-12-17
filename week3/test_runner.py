import csv,json,tempfile,unittest,sys
from pathlib import Path
from unittest.mock import patch
import run
def reply(*actions):
    responses=iter(actions)
    return lambda p:(next(responses),2,3,'stop')
class TestRunner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.jobs,cls.refs,cls.grids=run.inputs()
    def ex(self,key):
        return next(j for j in self.jobs if j['item_id']==key),self.refs[key],self.grids[key]
    def test_invalid(self):
        for s in ['{}{}','[]','{"op":"lt","op":"gt"}','{"value":NaN}','bad']:
            self.assertEqual(run.probe(*self.ex('L2-0015'),reply(s))['status'],'bad_json')
    def test_boundary(self):
        r=run.probe(*self.ex('L2-0015'),reply('{"column":7,"op":"gt","value":500000}'))
        self.assertEqual(r['answer'],'2')
        self.assertFalse(r['args_ok'] or r['answer_ok'] or r['evidence_ok'])
    def test_bad_column(self):
        self.assertEqual(run.probe(*self.ex('L1-0087'),reply('{"column":0,"row":19}'))['status'],'bad_arguments')
    def test_wrong_evidence(self):
        j,g,grid=self.ex('L1-0087')
        r=run.probe(j,g,[['13']*5]*19,reply('{"column":4,"row":19}'))
        self.assertTrue(r['answer_ok'])
        self.assertFalse(r['args_ok'] or r['evidence_ok'])
    def test_repeat(self):
        s='{"tool":"lookup","args":{"row":1,"column":1}}'
        r=run.agent(*self.ex('L1-0087'),reply(s,s),True)
        self.assertEqual(r['status'],'repeat')
    def test_cap(self):
        actions=[run.dump(dict(tool='lookup',args=dict(row=i,column=1))) for i in range(1,5)]
        r=run.agent(*self.ex('L1-0087'),reply(*actions),True)
        self.assertEqual((r['attempts'],r['status']),(3,'limit'))
    def test_no_hint(self):
        prompts=[]
        def capture(p):
            prompts.append(p)
            return '{"final":"abc"}',0,0,'stop'
        for flag in [True,False]:run.agent(*self.ex('L1-0087'),capture,flag)
        self.assertFalse(any('Locate the answer cell.' in s or 'Filter matching records.' in s for s in prompts))
        self.assertEqual(prompts[0].split('\nTable:\n')[1],prompts[1].split('\nTable:\n')[1])
    def test_offline_summaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            for stage in ['w3','w4']:
                folder=Path(tmp)/stage;folder.mkdir()
                records=[]
                for j,m in run.tasks(self.jobs,stage):
                    k=j['item_id'];g=self.refs[k];grid=self.grids[k];model=run.stub(g,m)
                    r=run.probe(j,g,grid,model) if m=='probe' else run.agent(j,g,grid,model,m=='agent')
                    r.update(mode='test',method=m,item_id=k,fmt=j['fmt'],task=g['tool'],total_ms=0)
                    records.append(r)
                run.report(folder,records,stage)
                with (folder/'pairs.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
                self.assertEqual(len(rows),3 if stage=='w3' else 4)
                self.assertTrue(all(int(x['both'])==(24 if stage=='w3' else 12) for x in rows))
if __name__=='__main__':unittest.main()
