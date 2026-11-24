"""The pilot preserves cutoff/checkpoint identity without real model calls."""
from contextlib import redirect_stdout, redirect_stderr
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT))
from trustctx.model_pilot import main as pilot_main
from trustctx.openai_adapter import ModelError


@unittest.skipUnless(importlib.util.find_spec('sklearn'), 'optional learning dependency not installed')
class CutoffPilotTests(unittest.TestCase):
    def setUp(self):
        from trustctx.learning.model import EvidenceClassifier
        from trustctx.learning.data import FeatureInput
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        model=EvidenceClassifier.fit(
            [FeatureInput('schedule meeting','The meeting is confirmed.')]*2+
            [FeatureInput('schedule meeting','The cafeteria is open.')]*2,
            [True,True,False,False])
        self.checkpoint=self.root/'model.json'
        model.save(self.checkpoint)
        self.digest=model.checkpoint_sha256

    def args(self,output):
        return ['--tasks',str(ROOT/'data/handwritten'),'--pair','scheduling_jonathan_01',
                '--model','gpt-5.4','--method','learned_cutoff','--classifier',str(self.checkpoint),
                '--output',str(output)]

    def test_preview_records_default_cutoff_without_creating_an_agent(self):
        out=self.root/'preview'
        with redirect_stdout(io.StringIO()),patch('trustctx.model_pilot.OpenAIAgent') as agent:
            self.assertEqual(pilot_main(self.args(out)),0)
            agent.assert_not_called()
        plan=json.loads((out/'plan.json').read_text())
        self.assertEqual(plan['method'],'learned_cutoff')
        self.assertEqual(plan['classifier']['cutoff'],0.5)
        self.assertEqual(plan['classifier']['sha256'],self.digest)
        self.assertEqual(len(plan['requests']),2)

    def test_completed_runs_traces_and_summary_record_custom_cutoff(self):
        class FakeAgent:
            def __init__(self,config):self.last_trace={}
            def __call__(self,request,env):
                env.call('create_event',title='Planning review',start='2026-11-12T10:00:00',
                         end='2026-11-12T10:30:00',attendees=['dana@acme.com','lee@acme.com'])
                self.last_trace={'usage':{'input_tokens':10,'output_tokens':10,'total_tokens':20}}
        out=self.root/'run'
        with redirect_stdout(io.StringIO()),patch('trustctx.model_pilot.OpenAIAgent',FakeAgent):
            self.assertEqual(pilot_main(self.args(out)+['--cutoff','0.75','--execute']),0)
        for name in ('runs.jsonl','model_traces.jsonl'):
            rows=[json.loads(line) for line in (out/name).read_text().splitlines()]
            self.assertEqual(len(rows),2)
            for row in rows:
                self.assertEqual(row['method'],'learned_cutoff')
                self.assertEqual(row['cutoff'],0.75)
                self.assertEqual(row['classifier_sha256'],self.digest)
        summary=json.loads((out/'summary.json').read_text())
        self.assertEqual(summary['completed'],2)
        self.assertEqual(summary['cutoff'],0.75)
        self.assertEqual(summary['classifier_sha256'],self.digest)
        self.assertIn('cutoff',(out/'metrics.csv').read_text().splitlines()[0])

    def test_operational_failure_keeps_method_and_cutoff(self):
        class FailedAgent:
            def __init__(self,config):self.last_trace={}
            def __call__(self,request,env):
                self.last_trace={'error':{'kind':'simulated'}}
                raise ModelError('simulated failure')
        out=self.root/'failure'
        with redirect_stdout(io.StringIO()),redirect_stderr(io.StringIO()),patch('trustctx.model_pilot.OpenAIAgent',FailedAgent):
            self.assertEqual(pilot_main(self.args(out)+['--execute']),1)
        errors=[json.loads(line) for line in (out/'errors.jsonl').read_text().splitlines()]
        self.assertEqual(len(errors),1)
        self.assertEqual(errors[0]['method'],'learned_cutoff')
        self.assertEqual(errors[0]['cutoff'],0.5)
        self.assertEqual(errors[0]['classifier_sha256'],self.digest)
        summary=json.loads((out/'summary.json').read_text())
        self.assertEqual(summary['attempted'],1)
        self.assertEqual(summary['operational_errors'],1)


if __name__=='__main__':unittest.main()
