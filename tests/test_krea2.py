"""Exercise real Kroma validation and credit transactions without charging users."""
import json
import unittest
from unittest.mock import AsyncMock, patch
from fastapi import BackgroundTasks, HTTPException
import backend
from krea2 import MODEL_ID, capabilities
from test_hash_persistence_guards import _FakeCursor, _FakeConnection, _FakePool, _completed_job_details
from test_image_edit import image_data

OWNER='11111111-1111-4111-8111-111111111111'
SETTINGS=dict(model_id=MODEL_ID,display_name='Kroma Krea 2',base_model='Krea 2',default_cfg=1,
              credit_cost=40,lora_credit_cost=5,supports_sdxl_resolution=True,is_active=True,
              is_default=False,display_order=80,**capabilities())

class KromaTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        for name,value in [('get_generation_models',[SETTINGS]),
                           ('replace_request_image_with_original_by_hash',None),
                           ('record_attributed_job',None)]:
            mock=patch.object(backend,name,AsyncMock(return_value=value));mock.start();self.addCleanup(mock.stop)
        mock=patch.object(backend,'promptFilter',AsyncMock(side_effect=lambda job:(job.prompt,job.negative_prompt)))
        mock.start();self.addCleanup(mock.stop)

    def job(self,**changes):
        return backend.JobData(**(dict(model=MODEL_ID,job_type='txt2img',prompt='A fox in a blue coat',
            width=512,height=768,seed=1,steps=20,guidance_scale=1,batch_size=4,scheduler=7,
            negative_prompt='',queue_type='priority')|changes))

    async def submit(self,job,cursor,user=None):
        with patch.object(backend,'db_pool',_FakePool(_FakeConnection(cursor))):
            return await backend.submit_job(job,BackgroundTasks(),user or {'user_id':OWNER,'credits':100})

    async def test_priority_charges_per_request_and_normalizes_four_outputs(self):
        for count in range(4):
            rows=[(index,None,f'Lora {index}','official','Krea 2',f'D:/mobians_api/loras/{index}.safetensors') for index in range(count)]
            cost=40+count*5
            cur=_FakeCursor(rows+[(True,100-cost,'ok'),('job-id',)])
            job=self.job(loras=[dict(id=index,strength=.7,file_path='untrusted',base_model='wrong') for index in range(count)])
            result=await self.submit(job,cur)
            self.assertEqual(json.loads(result.body)['credits_used'],cost)
            deductions=[params for sql,params in cur.execute_calls if 'deduct_credits' in sql]
            self.assertEqual(len(deductions),1);self.assertEqual(deductions[0][1],cost)
            self.assertEqual((job.width,job.height,job.steps,job.guidance_scale,job.batch_size,job.negative_prompt),(832,1248,8,1,4,''))
            for lora in job.loras:self.assertNotEqual(lora['file_path'],'untrusted')

    async def test_free_queue_does_not_charge(self):
        cur=_FakeCursor([('job-id',)])
        await self.submit(self.job(queue_type='free'),cur,{'user_id':OWNER,'credits':0})
        self.assertFalse(any('deduct_credits' in sql for sql,_ in cur.execute_calls))

    async def test_incompatible_requests_never_charge_or_queue(self):
        for changes in [dict(image='image'),dict(batch_size=8),dict(width=2048),dict(job_type='img2img'),
                        dict(enable_upscale=True),dict(prompt='x'*4001),dict(loras=[{}]*4)]:
            cur=_FakeCursor()
            with self.subTest(changes=changes),self.assertRaises(HTTPException):await self.submit(self.job(**changes),cur)
            self.assertEqual(cur.execute_calls,[])

    async def test_incompatible_or_duplicate_loras_never_charge(self):
        for loras,rows in [([{'id':1}],[(1,None,'bad','v1','Anima','path')]),
                           ([{'id':1,'strength':float('inf')}],[]),
                           ([{'id':1},{'id':1}],[(1,None,'style','v1','Krea 2','path')]*2)]:
            cur=_FakeCursor(rows)
            with self.assertRaises(HTTPException):await self.submit(self.job(loras=loras),cur)
            self.assertFalse(any('deduct_credits' in sql or 'INSERT INTO generation_queue' in sql for sql,_ in cur.execute_calls))

    async def test_existing_prompt_filter_is_preserved_before_billing(self):
        cur=_FakeCursor([(True,60,'ok'),('job-id',)])
        job=self.job(guidance_scale=2)
        with patch.object(backend,'promptFilter',AsyncMock(return_value=('Filtered prompt','safety conditioning'))):
            await self.submit(job,cur)
        self.assertEqual((job.prompt,job.negative_prompt,job.guidance_scale),('Filtered prompt','safety conditioning',1))

    async def test_reference_mask_color_and_enhanced_requests_keep_their_controls(self):
        for operation in ['img2img','inpainting','upscale','txt2img_upscale']:
            changes=dict(job_type=operation,guidance_scale=3,negative_prompt='blue coat')
            if operation!='txt2img_upscale':changes.update(image=image_data(),strength=.45)
            if operation=='inpainting':changes['mask_image']=image_data(color='white')
            multiplier=3 if operation=='upscale' else 4 if operation=='txt2img_upscale' else 1
            cur=_FakeCursor([(True,300,'ok'),('job-id',)])
            job=self.job(**changes)
            result=await self.submit(job,cur,{'user_id':OWNER,'credits':500})
            self.assertEqual(json.loads(result.body)['credits_used'],40*multiplier)
            self.assertEqual(job.negative_prompt,'blue coat');self.assertEqual(job.guidance_scale,1)
            if operation!='txt2img_upscale':self.assertEqual(job.strength,.45)

    async def test_regions_and_guidance_are_validated_before_billing(self):
        for changes in [dict(seed=-1),dict(strength=float('nan'),job_type='img2img',image=image_data()),
                        dict(regional_prompting={'enabled':True,'regions':[{'prompt':'x','opacity':float('inf')}]}),
                        dict(control_image='__regional_prompting__:[1]')]:
            cur=_FakeCursor()
            with self.subTest(changes=changes),self.assertRaises(HTTPException):await self.submit(self.job(**changes),cur)
            self.assertEqual(cur.execute_calls,[])

    async def test_cfg_is_disabled_even_for_stale_clients(self):
        self.assertEqual(capabilities()['fixed_cfg'],1)
        self.assertFalse(capabilities()['supports_negative_prompt'])
        for cfg in [0,2,7,15,99]:
            job=self.job(queue_type='free',guidance_scale=cfg,
                regional_prompting={'enabled':True,'regions':[{'prompt':'white flowers'}]})
            cur=_FakeCursor([('job-id',)])
            await self.submit(job,cur)
            self.assertEqual(job.guidance_scale,1)
            _,params=next((sql,params) for sql,params in cur.execute_calls if 'INSERT INTO generation_queue' in sql)
            self.assertEqual(params[12],1)

    async def test_dynamic_prompt_expansion_runs_for_kroma(self):
        cur=_FakeCursor([('job-id',)])
        job=self.job(queue_type='free',prompt='A {red|blue} vase',dynamic_prompting={'enabled':True,'expansion_seed':7})
        with patch.object(backend,'_load_dynamic_prompt_assets',AsyncMock(return_value=backend._fallback_dynamic_prompt_assets())):
            response=await self.submit(job,cur)
        self.assertNotIn('{',job.prompt);self.assertIn(job.prompt,['A red vase','A blue vase'])
        self.assertEqual(json.loads(response.body)['expanded_prompt'],job.prompt)

    async def test_inactive_model_never_falls_back_to_a_different_paid_model(self):
        cur=_FakeCursor()
        with patch.object(backend,'get_generation_models',AsyncMock(return_value=[])):
            with self.assertRaises(HTTPException) as error:await self.submit(self.job(),cur)
        self.assertEqual(error.exception.status_code,503)
        self.assertEqual(cur.execute_calls,[])

    async def test_failed_job_refunds_through_the_shared_safe_path(self):
        job={**_completed_job_details(),'model':MODEL_ID,'status':'failed','user_id':OWNER,
             'credit_cost':45,'error_message':'Controlled test failure'}
        cur=_FakeCursor([(True,100,45)])
        with patch.object(backend,'db_pool',_FakePool(_FakeConnection(cur))), \
             patch.object(backend,'get_generation_status_details',AsyncMock(return_value=job)):
            response=await backend.get_job_status(backend.GetJobData(job_id='job-id'),BackgroundTasks(),{'user_id':OWNER})
        self.assertEqual(json.loads(response.body)['refund']['credits_refunded'],45)
        self.assertTrue(any('safe_refund_credits' in sql for sql,_ in cur.execute_calls))

if __name__=='__main__':unittest.main()
